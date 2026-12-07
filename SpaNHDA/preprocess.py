import json
import os
import torch
import random
import itertools
import numpy as np
import scanpy as sc
import pandas as pd
from tqdm import tqdm
import tifffile as tiff
import scipy.sparse as sp
from PIL import Image, ImageFile
import xml.etree.ElementTree as ET
from utils.utils import create_ImageEncoder
from sklearn.neighbors import BallTree
import torchvision.transforms as transforms
from transformers import AutoImageProcessor
from sklearn.preprocessing import normalize
from scipy.sparse import csr_matrix

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def Read_Xenium(h5_path, obs_path):
    adata = sc.read_10x_h5(h5_path)
    adata.obs = pd.read_csv(obs_path, index_col=0)
    adata.var_names = adata.var_names.astype(str)
    adata.obs_names = adata.obs_names.astype(str)
    adata.obsm['spatial'] = adata.obs[['x_centroid', 'y_centroid']].values
    return adata


def Preprocess_adata(adata, cell_mRNA_cutoff=10, selected_genes=None, scale=False):
    adata.var_names_make_unique()
    if selected_genes is not None:
        adata = adata[:, selected_genes]
    sc.pp.filter_cells(adata, min_counts=cell_mRNA_cutoff)

    if scale:
        if isinstance(adata.X, sp.csr_matrix):
            adata.X = adata.X.todense().A
        gene_min = adata.X.min(0)
        gene_max = adata.X.max(0)
        adata.var['min'] = gene_min
        adata.var['max'] = gene_max
        adata.X = adata.X - gene_min
        adata.X = adata.X / (gene_max - gene_min + 1e-12)
        adata.layers['X_arr'] = adata.X.copy()
        adata.X = csr_matrix(adata.X)
    else:
        adata.layers['X_arr'] = adata.X.copy().todense().A
        sc.pp.normalize_total(adata)
        sc.pp.log1p(adata)

        sc.pp.normalize_total(adata, layer="X_arr")
        sc.pp.log1p(adata, layer="X_arr")

    return adata


def Preprocess_adata_cell(adata, cell_mRNA_cutoff=10, selected_genes=None, scale=False):
    adata.var_names_make_unique()
    if selected_genes is not None:
        adata = adata[:, selected_genes]
    sc.pp.filter_cells(adata, min_counts=cell_mRNA_cutoff)
    adata.layers['raw'] = adata.X.copy()

    if isinstance(adata.X, sp.csr_matrix):
        adata.X = adata.X.todense().A

    if scale:
        gene_min = adata.X.min(0)
        gene_max = adata.X.max(0)
        adata.var['min'] = gene_min
        adata.var['max'] = gene_max
        adata.X = adata.X - gene_min
        adata.X = adata.X / (gene_max - gene_min + 1e-12)
    else:
        sc.pp.normalize_total(adata)
        sc.pp.log1p(adata)

    return adata


def Read_HE_image(img_path, suffix='.ome.tif'):
    scale = -1
    if suffix == '.ome.tif':
        ome_tif = tiff.TiffFile(img_path)
        image_data = ome_tif.asarray()
        metadata = ome_tif.ome_metadata
        ome_tif.close()

        root = ET.fromstring(metadata)
        namespace = {'ome': 'http://www.openmicroscopy.org/Schemas/OME/2016-06'}

        pixels_element = root.find('.//ome:Pixels', namespace)
        if pixels_element is not None:
            pixels_attributes = pixels_element.attrib
            for attr, value in pixels_attributes.items():
                if attr == 'PhysicalSizeX' or attr == 'PhysicalSizeX':
                    scale = float(value)
                    break
    elif suffix == '.png' or suffix == '.jpg':
        image = Image.open(img_path)
        image_data = np.array(image)
    elif suffix == '.tif':
        ome_tif = tiff.TiffFile(img_path)
        image_data = ome_tif.asarray()
        ome_tif.close()
    else:
        print("Only support '.ome.tif', '.png' or '.jpg' file currently.")
    return image_data, scale


def Register_physical_to_pixel(adata, transform_matrix, scale=1,
                               raw_key=['x_centroid', 'y_centroid'],
                               matrix_type='pixel2phsical',
                               prefix='image'):
    scale_old = np.sqrt(transform_matrix[0, 0] ** 2 + transform_matrix[0, 1] ** 2)
    scale = scale / scale_old
    transform_matrix = transform_matrix * scale
    transform_matrix[-1, -1] = 1

    if matrix_type == 'pixel2phsical':
        transform_matrix = np.linalg.inv(transform_matrix)

    x = adata.obs[raw_key[0]].values
    y = adata.obs[raw_key[1]].values
    ones = np.ones_like(x)
    coor_raw = np.vstack([x, y, ones])

    coor_new = (transform_matrix @ coor_raw)[:2, :]
    image_coor = np.round(coor_new).astype(int)
    adata.obsm[prefix + '_coor'] = image_coor.T
    adata.obs[prefix + '_col'] = image_coor[0]
    adata.obs[prefix + '_row'] = image_coor[1]
    return adata


def Tiling_HE_patches(resolution, adata, img, key='image_coor'):  # iStar中说，单细胞大小约为8um*8um
    print('======================== Tiling HE patches for each single cells ===========================')
    patch_radius = int(resolution / 2.0)
    print("patch radius is ", patch_radius)

    outlier_cells = np.unique(np.where(adata.obsm[key] < patch_radius)[0])
    if len(outlier_cells) != 0:
        print('Remove the outlier cells, and Anndata file was reduced!')
        inlier_cells = set(np.arange(adata.n_obs)) - set(outlier_cells)
        adata = adata[list(inlier_cells)]
    he_patches = [0] * adata.n_obs
    adata.obsm[key] = adata.obsm[key].astype(int)
    for i in tqdm(range(adata.n_obs)):
        x, y = adata.obsm[key][i]
        he_patches[i] = torch.tensor(img[y - patch_radius: y + patch_radius, x - patch_radius:x + patch_radius])
    return torch.stack(he_patches, dim=0) / 255.0, adata


def Extract_HE_patches_representaion(he_patches, store_key=None, adata=None, skip_embedding=False, img_batch_size=64,
                                     image_encoder='uni', device='cuda'):
    if he_patches.dim() == 3:
        he_patches = he_patches.unsqueeze(0)  # 如果不是batch，则补充batch维度
    if he_patches.size(1) != 3:
        he_patches = he_patches.permute(0, 3, 1, 2)  # 通道维度放前面, (batch, channel, x, y)

    print('====================== Extracting HE representations for each cell =========================')
    if image_encoder == 'uni':
        print("The image encoder is uni")
        preprocess = transforms.Compose([transforms.Resize(224),
                                         transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), )])
    elif image_encoder == 'conch':
        print("The image encoder is conch")
        preprocess = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                                         transforms.CenterCrop(224),
                                         transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]), ])
    elif image_encoder == 'gigapath':
        print("The image encoder is gigapath")
        preprocess = transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
    elif image_encoder == 'phikon':
        print("The image encoder is phikon")
        preprocess = AutoImageProcessor.from_pretrained("owkin/phikon", do_rescale=False)
    elif image_encoder in ['resnet50', 'resnet101', 'resnet152']:
        print(f"The image encoder is {image_encoder}")
        preprocess = transforms.Compose([transforms.Resize(224),
                                         transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), )])
    else:
        print("The image encoder is not implemented")
        raise NotImplementedError

    representaions = []
    batch_num = int(np.ceil(he_patches.size(0) / img_batch_size))
    if not skip_embedding:
        model = create_ImageEncoder(image_encoder)
        model.to(device)
        model.eval()

        for i in tqdm(range(batch_num)):
            if image_encoder == 'phikon':
                img_tensor = preprocess(
                    he_patches[i * img_batch_size:min((i + 1) * img_batch_size, he_patches.size(0))],
                    return_tensors="pt")
            else:
                img_tensor = preprocess(
                    he_patches[i * img_batch_size:min((i + 1) * img_batch_size, he_patches.size(0))].to(device))
            with torch.no_grad():
                if image_encoder == 'conch':
                    features = model.encode_image(img_tensor, proj_contrast=False,
                                                  normalize=False).squeeze().detach().cpu().numpy()
                elif image_encoder == 'phikon':
                    img_tensor = img_tensor['pixel_values'].to(device)
                    features = model(img_tensor).last_hidden_state[:, 0, :].detach().cpu().numpy()
                else:
                    features = model(img_tensor).squeeze().detach().cpu().numpy()
                representaions.append(features)
    else:
        for i in tqdm(range(batch_num)):
            img_tensor = preprocess(
                he_patches[i * img_batch_size:min((i + 1) * img_batch_size, he_patches.size(0))])
            representaions.append(img_tensor)

    representaions = np.vstack(representaions)
    if isinstance(store_key, str):
        adata.obsm[store_key] = representaions
    return adata


def Build_graph(x, weighted=False, symmetric=False, graph_type='knn', metric='euclidean', self_loop=True,
                radius=100, num_neighbors=50, apply_normalize='none', sigma=0.01, return_type='coo'):
    '''
    graph_type: str,    'radius' will connect the nodes within the radius(50 by default),
                        'knn' will connect the num_neighbors(50 by default) nearest neighbors

    weighted:   str,    'reciprocal' will lead to calculate the reciprocal of the distance as a weight
                        'gaussian' will lead to calculate the gaussian kernel as a weight, sigma is 1.5 by default
                        'none' will generate a binary adj

    symmetric:  bool    False will directly return the adj
                        True will makes adj[i, j] = adj[j, i]
    '''
    print(graph_type)
    metric = metric.lower()
    apply_normalize = apply_normalize.lower()
    graph_type = graph_type.lower()

    if metric == 'cosine':
        x = normalize(x, norm='l2')

    tree = BallTree(x)  # 仅支持欧氏距离
    if graph_type == 'radius':
        tail_list, distances = tree.query_radius(x, r=radius, return_distance=True)
    elif graph_type == 'knn':
        distances, tail_list = tree.query(x, k=num_neighbors)
    elif graph_type == 'delaunay':
        from scipy.spatial import Delaunay
        tri = Delaunay(x)
        edge_set = set()
        for simplex in tri.simplices:
            edge_set.add((simplex[0], simplex[1]))
            edge_set.add((simplex[1], simplex[0]))

            edge_set.add((simplex[0], simplex[2]))
            edge_set.add((simplex[2], simplex[0]))

            edge_set.add((simplex[1], simplex[2]))
            edge_set.add((simplex[2], simplex[1]))
        neighbors = [[] for _ in range(x.shape[0])]
        for i, j in edge_set:
            neighbors[i].append(j)
        tail_list = neighbors
        distances = []
        for i in range(x.shape[0]):
            neigh = np.array(neighbors[i])
            if len(neigh) == 0:
                neigh = np.array([i])
            dist = np.linalg.norm(x[neigh] - x[i], axis=1)
            distances.append(dist)
            tail_list[i] = neigh

    head_list = []
    head_list = [head_list + [i] * len(tail_list[i]) for i in range(len(tail_list))]
    head_list = list(itertools.chain.from_iterable(head_list))
    tail_list = list(itertools.chain.from_iterable(tail_list))

    if not weighted:
        distances = np.ones_like(head_list)
    elif isinstance(weighted, str):
        distances = np.array(list(itertools.chain.from_iterable(distances)))
        if metric == 'cosine':
            distances = (distances * distances) / 2
        if weighted == 'reciprocal':
            distances = 1 / distances
        elif weighted == 'gaussian':
            distances = np.exp(-(distances ** 2) / 2 * sigma * sigma) / (2 * np.pi * sigma * sigma)

    adj = sp.coo_matrix((distances, (head_list, tail_list)), shape=(x.shape[0], x.shape[0]))

    if not self_loop:
        adj = adj.tocsr()
        adj.setdiag(0)

    if symmetric:
        adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)

    if apply_normalize == 'row':
        normalization_factors = sp.csr_matrix(1.0 / adj.sum(1))  # 行归一化
        adj = adj.multiply(normalization_factors)
    elif apply_normalize == 'col':
        normalization_factors = sp.csr_matrix(1.0 / adj.sum(0))  # 列归一化
        adj = adj.multiply(normalization_factors)
    elif apply_normalize == 'both':
        normalization_factors1 = sp.csr_matrix(1.0 / adj.sum(0))  # 列归一化
        normalization_factors2 = sp.csr_matrix(1.0 / adj.sum(1))  # 行归一化
        adj = adj.multiply(normalization_factors1)
        adj = adj.multiply(normalization_factors2)
    elif apply_normalize == 'gcn':
        D = np.squeeze(adj.sum(1).A)
        D = sp.diags(np.power(D.astype(float), -0.5), offsets=0, format='coo')
        adj = D @ adj @ D

    if return_type == 'coo':
        if not isinstance(adj, sp.coo_matrix):
            adj = adj.tocoo()
    elif return_type == 'csr':
        if not isinstance(adj, sp.csr_matrix):
            adj = adj.tocsr()
    return adj


def sparse_mx_to_torch_sparse_tensor(sparse_mx, return_mtx=True):  ##
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    if return_mtx:
        return torch.sparse.FloatTensor(indices, values, shape)
    else:
        return indices, values, shape


def custom_collate_fn(batch):
    return batch


def Read_Spatial_Data(input_dir, section_id=None, data_type='MSA'):
    print(f'loading {data_type} dataset...')
    if data_type == 'DLPFC_raw':
        adata = sc.read_visium(path=input_dir, count_file=f"{section_id}_filtered_feature_bc_matrix.h5")
    elif data_type == 'SCC':
        adata = sc.read_visium(path=input_dir, count_file=f"filtered_feature_bc_matrix.h5")
    elif data_type == 'MSA':
        adata = sc.read_h5ad(input_dir + 'rna_V11L12-109_C1.h5ad')
    elif data_type == 'DLPFC_raw_processed':
        adata = sc.read_h5ad(os.path.join(input_dir, section_id + '_preprocessed_full_gene.h5'))
    elif data_type == 'HBC_visium':
        adata = sc.read_visium(path=input_dir, count_file='filtered_feature_bc_matrix.h5')
    else:
        adata = None
        print('Need to select data_type')

    adata.var_names_make_unique()
    adata.var_names = adata.var_names.astype(str)
    adata.obs_names = adata.obs_names.astype(str)

    adata.obs['x_centroid'] = adata.obsm['spatial'][:, 0]
    adata.obs['y_centroid'] = adata.obsm['spatial'][:, 1]

    return adata


def Register_visium_physical_to_pixel(adata, scalefactors_path, img_type='hires', prefix='image'):
    with open(scalefactors_path, 'r') as f:
        scales = json.load(f)

    if img_type == 'hires':
        scale_factor = scales['tissue_hires_scalef']
    elif img_type == 'lowres':
        scale_factor = scales['tissue_lowres_scalef']
    else:
        scale_factor = 1.0

    image_coor = np.round(adata.obsm['spatial'] * scale_factor).astype(int)

    adata.obsm[prefix + '_coor'] = image_coor
    adata.obs[prefix + '_col'] = image_coor[:, 0]
    adata.obs[prefix + '_row'] = image_coor[:, 1]

    return adata
