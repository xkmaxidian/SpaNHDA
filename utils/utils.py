import os
import scipy
import timm
import torch
import random
import numpy as np
import pandas as pd
import torchvision.models as models
import seaborn as sns
from huggingface_hub import hf_hub_download
from matplotlib import pyplot as plt
from scipy.stats import pearsonr
import anndata as ad
from tqdm import tqdm
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors
from torch import optim as optim
from transformers import ViTModel
import torch.nn.functional as F


DEFAULT_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def structural_similarity_on_graph_data(x, y, adj, K1=0.01, K2=0.03, alpha=1, beta=1, gamma=1, sigma=1.5,
                                        use_sample_covariance=True):
    assert x.shape == y.shape

    K3 = K2 / np.sqrt(2)
    if K1 < 0:
        raise ValueError("K1 must be positive")
    if K2 < 0:
        raise ValueError("K2 must be positive")
    if K3 < 0:
        raise ValueError("K3 must be positive")
    if sigma < 0:
        raise ValueError("sigma must be positive")

    R = x.max() - x.min()
    C1 = (K1 * R) ** 2
    C2 = (K2 * R) ** 2
    C3 = (K3 * R) ** 2

    num_neighbor_list = adj.getnnz(axis=1)
    if use_sample_covariance:
        cov_norm = num_neighbor_list / (num_neighbor_list - 1 + 1e-6)  # 计算方差的norm
    else:
        cov_norm = 1 / (num_neighbor_list + 1e-6)
    cov_norm = cov_norm[:, np.newaxis]

    ux = adj @ x
    uy = adj @ y
    uxx = adj @ (x * x)
    uyy = adj @ (y * y)
    uxy = adj @ (x * y)
    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)

    A1 = 2 * ux * uy + C1
    A2 = 2 * np.sqrt(np.clip(vx * vy, 0, None)) + C2
    A3 = vxy + C3
    B1 = ux * ux + uy * uy + C1
    B2 = vx + vy + C2
    B3 = np.sqrt(np.clip(vx * vy, 0, None)) + C3
    S = (A1 / B1) ** alpha * (A2 / B2) ** beta * (A3 / B3) ** gamma
    return S.mean(0)


def Compute_metrics(x, x_prime, metric='cosine_similarity', reduce='mean', graph=None):
    metric = metric.lower()
    if metric == 'cosine_similarity':
        dot_product = np.sum(x_prime * x, axis=0)
        norm1 = np.linalg.norm(x_prime, axis=0)
        norm2 = np.linalg.norm(x, axis=0)
        metric = dot_product / (norm1 * norm2 + 1e-6)
    elif metric == 'rmse':
        mse = np.mean((x_prime - x) ** 2, axis=0)
        metric = np.sqrt(mse)
    elif metric == 'pcc':
        x_center = x - np.mean(x, axis=0)
        y_center = x_prime - np.mean(x_prime, axis=0)
        denominator = np.sqrt(np.sum(x_center * x_center, axis=0) * np.sum(y_center * y_center, axis=0))
        metric = np.sum(x_center * y_center, axis=0) / (denominator + 1e-6)
    elif metric == 'ssim':
        print("x shape is ", x.shape[0])
        if x.shape[0] < 200000:
            print("cell number is less than 200000")
            metric = structural_similarity_on_graph_data(x, x_prime, graph)
        else:
            print("cell number is greater than 200000")
            idx_list = list(range(0, x.shape[0]))
            random.shuffle(idx_list)
            batch_size = 200000
            batch_num = int(np.ceil(x.shape[0] / batch_size))
            batch_size = int(np.ceil(x.shape[0] / batch_num))
            ssim_sum = np.zeros(x.shape[-1])
            print('To avoid memory overflow, the data is splited into ' + str(batch_size) + ' cells batches.')
            for i in tqdm(range(batch_num)):
                tgt_cells = idx_list[i * batch_size: min((i + 1) * batch_size, x.shape[0])]
                tgt_cells_potential = graph[tgt_cells].tocoo().col
                tgt_cells = list(set(tgt_cells).union(set(tgt_cells_potential)))
                metric = structural_similarity_on_graph_data(x[tgt_cells], x_prime[tgt_cells],
                                                             graph[tgt_cells][:, tgt_cells])
                ssim_sum = ssim_sum + metric
            metric = ssim_sum / batch_num
    elif metric == 'cmd':
        x = x + np.random.normal(0, 1e-8, x.shape)
        x_prime = x_prime + np.random.normal(0, 1e-8, x_prime.shape)
        if x.shape[1] < 10000:
            corr_pred = np.corrcoef(x_prime, dtype=np.float32, rowvar=0)
            corr_true = np.corrcoef(x, dtype=np.float32, rowvar=0)
            x = np.trace(corr_pred.dot(corr_true))
            y = np.linalg.norm(corr_pred, 'fro') * np.linalg.norm(corr_true, 'fro')
            metric = 1 - x / (y + 1e-8)
        else:
            idx_list = list(range(0, x.shape[1]))
            random.shuffle(idx_list)
            batch_size = 10000
            batch_num = int(np.ceil(x.shape[1] / batch_size))
            batch_size = int(np.ceil(x.shape[1] / batch_num))
            cmd_list = []
            print('To avoid memory overflow, the data is splited into ' + str(batch_size) + ' cells batches.')
            for i in tqdm(range(batch_num)):
                tgt_cells = idx_list[i * batch_size: min((i + 1) * batch_size, x.shape[1])]
                corr_pred = np.corrcoef(x_prime[:, tgt_cells], dtype=np.float32, rowvar=0)
                corr_true = np.corrcoef(x[:, tgt_cells], dtype=np.float32, rowvar=0)
                numerator = np.trace(corr_pred.dot(corr_true))
                denominator = np.linalg.norm(corr_pred, 'fro') * np.linalg.norm(corr_true, 'fro')
                metric = 1 - numerator / (denominator + 1e-8)
                cmd_list.append(metric)
            metric = np.array(cmd_list)
    else:
        print('Not implemented!')
        return np.nan, np.nan

    if reduce == 'mean':
        metric_reduce = metric.mean()
    elif reduce == 'sum':
        metric_reduce = metric.sum()
    elif reduce == 'median':
        metric_reduce = np.median(metric)
    return metric, metric_reduce

def Compute_MoransI(adata, adj, store_key=None):
    n = adata.n_obs
    x_bar = np.mean(adata.layers['X_arr'], axis=0)  # 这里把adata.X改成了这个
    x = adata.layers['X_arr'] - x_bar

    numerator = np.sum((adj @ x) * x, axis=0)
    denominator = np.sum(x ** 2, axis=0)
    MoransI = (n / np.sum(adj)) * (numerator / (denominator + 1e-6))

    if isinstance(store_key, str):
        adata.var[store_key] = MoransI
    return MoransI

def create_optimizer(opt, model, lr, weight_decay, get_num_layer=None, get_layer_scale=None):
    opt_lower = opt.lower()

    if isinstance(model, list):
        parameters = []
        for each in model:
            parameters.append({'params': each.parameters()})
    else:
        parameters = model.parameters()
    opt_args = dict(lr=lr, weight_decay=weight_decay)

    opt_split = opt_lower.split("_")
    opt_lower = opt_split[-1]
    if opt_lower == "adam":
        optimizer = optim.Adam(parameters, **opt_args)
    elif opt_lower == "adamw":
        optimizer = optim.AdamW(parameters, **opt_args)
    elif opt_lower == "adadelta":
        optimizer = optim.Adadelta(parameters, **opt_args)
    elif opt_lower == "radam":
        optimizer = optim.RAdam(parameters, **opt_args)
    elif opt_lower == "sgd":
        opt_args["momentum"] = 0.9
        return optim.SGD(parameters, **opt_args)
    else:
        assert False and "Invalid optimizer"

    return optimizer


def create_ImageEncoder(model_name='resnet50', pretrained=True, frozen=True):
    """
    支持的 model_name:
      - resnet50 / resnet101 / resnet152
      - vit_b_16 / vit_b_32 / vit_l_16 / vit_l_32 / vit_h_14
      - uni
      - conch
      - prov-gigapath 或 gigapath
    """
    model_name = model_name.lower()
    if model_name == 'resnet50':
        base = models.resnet50(pretrained=pretrained)
        model = torch.nn.Sequential(*(list(base.children())[:-1]))
    elif model_name == 'resnet101':
        base = models.resnet101(pretrained=pretrained)
        model = torch.nn.Sequential(*(list(base.children())[:-1]))
    elif model_name == 'resnet152':
        base = models.resnet152(pretrained=pretrained)
        model = torch.nn.Sequential(*(list(base.children())[:-1]))
    elif model_name in ['vit_b_16', 'vit_b_32', 'vit_l_16', 'vit_l_32', 'vit_h_14']:
        # torchvision.models 的 ViT
        model = getattr(models, model_name)(pretrained=pretrained)
    elif model_name == 'uni':
        print("Loading UNI model...")
        # local_dir = "/home/sjq/code/resources/UNI_weights/vit_large_patch16_224.dinov2.uni_mass100k/"  # "../assets/ckpts/vit_large_patch16_224.dinov2.uni_mass100k/"
        local_dir = "/srv/storage/hdd/zqc/lrh/my_project/Spatial_omics/alignse/HE_encoder/UNI_weights/vit_large_patch16_224.dinov2.uni_mass100k/"  # "../assets/ckpts/vit_large_patch16_224.dinov2.uni_mass100k/"
        # os.makedirs(local_dir, exist_ok=True)  # create directory if it does not exist
        # hf_hub_download("MahmoodLab/UNI", filename="pytorch_model.bin", local_dir=local_dir, force_download=True)
        model = timm.create_model(
            "vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5, num_classes=0, dynamic_img_size=True
        )
        model.load_state_dict(torch.load(os.path.join(local_dir, "pytorch_model.bin"), map_location="cpu"), strict=True)
    elif model_name in ['prov-gigapath', 'gigapath']:
        local_dir = "/srv/storage/hdd/zqc/lrh/my_project/Spatial_omics/alignse/HE_encoder/gigapath_weights/"
        model = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)
        # model = timm.create_model("vit_giant_patch14_dinov2", pretrained=False, num_classes=0)
        # model.load_state_dict(torch.load(os.path.join(local_dir, "pytorch_model.bin"), map_location="cpu"), strict=True)
    elif model_name == 'phikon':
        model = ViTModel.from_pretrained("owkin/phikon", add_pooling_layer=False)

    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    if frozen:
        model.eval()
        for param in model.parameters():
            param.requires_grad = False

    return model


def create_activation(name):
    name = name.lower()
    if name == 'relu':
        return nn.ReLU()
    elif name == 'elu':
        return nn.ELU()
    elif name == 'leaky_relu':
        return nn.LeakyReLU()
    elif name == 'prelu':
        return nn.PReLU()
    else:
        return None


def float_tensor(matrix, device):
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return torch.as_tensor(np.asarray(matrix), dtype=torch.float32, device=device)


# Read graph edges and convert (E, 2) or (2, E) indices to a (2, E) long tensor.
def edge_index_tensor(adata, device):
    edge_index = np.asarray(adata.uns["edge_index"])
    if edge_index.shape[0] != 2 and edge_index.shape[1] == 2:
        edge_index = edge_index.T
    return torch.as_tensor(edge_index, dtype=torch.long, device=device)


def neighbor_mean(z, edge_index):
    source, target = edge_index
    result = torch.zeros_like(z)
    degree = torch.zeros((z.shape[0], 1), dtype=z.dtype, device=z.device)
    result.index_add_(0, target, z[source])
    degree.index_add_(0, target, torch.ones((target.numel(), 1), dtype=z.dtype, device=z.device))
    return result / degree.clamp_min(1.0)


def multiscale_latent(z, edge_index, weights=(1.0, 0.3, 0.1)):
    scales = []
    current = F.normalize(z, dim=1)
    for level, weight in enumerate(weights):
        if level > 0:
            current = F.normalize(neighbor_mean(current, edge_index), dim=1)
        if weight > 0:
            scales.append(np.sqrt(weight) * current)
    return F.normalize(torch.cat(scales, dim=1), dim=1)


# Convert refiner inputs and normalize graph edge orientation.
def refiner_tensors(expression, edge_index, device):
    if hasattr(expression, "toarray"):
        expression = expression.toarray()
    x = torch.as_tensor(expression, dtype=torch.float32, device=device)
    edges = torch.as_tensor(edge_index, dtype=torch.long, device=device)

    if edges.shape[0] != 2 and edges.shape[1] == 2:
        edges = edges.T
    return x, edges


# Construct data for ot
def transport_data(source, first_label, second_label, batch_key):
    first = ad.AnnData(
        X=source.obsm["he"], obs=source.obs.copy(), obsm=source.obsm.copy()
    )
    second = ad.AnnData(
        X=source.X, obs=source.obs.copy(), obsm=source.obsm.copy()
    )
    first.obs_names = [f"{name}_he" for name in source.obs_names]
    second.obs_names = [f"{name}_omic" for name in source.obs_names]
    first.var_names = [f"{name}_he" for name in first.var_names]
    second.var_names = [f"{name}_omic" for name in second.var_names]
    return ad.concat(
        [first, second], join="outer", label=batch_key, keys=[first_label, second_label]
    )


def edge_length_scale(coords, edge_index, multiplier=2.0):
    source, target = edge_index
    lengths = torch.linalg.vector_norm(coords[source] - coords[target], dim=1)
    lengths = lengths[lengths > 0]
    if lengths.numel() == 0:
        return torch.as_tensor(1.0, dtype=coords.dtype, device=coords.device)
    return multiplier * torch.median(lengths)


# Candidates generally include the query node itself; keep the returned tensors on the CPU.
def spatial_knn_candidates(coords, spatial_sigma, k=64):
    coords = np.asarray(coords, dtype=np.float32)
    neighbor_count = min(max(int(k), 1), coords.shape[0])
    distances, indices = NearestNeighbors(
        n_neighbors=neighbor_count, metric="euclidean", n_jobs=-1
    ).fit(coords).kneighbors(coords, return_distance=True)
    sigma = max(float(spatial_sigma.detach().cpu()), 1e-12)
    # The spatial log-kernel is -distance**2 / (2 * sigma**2), penalizing distant candidates.
    log_kernel = -(distances ** 2) / (2.0 * sigma ** 2)
    return (
        torch.from_numpy(indices.astype(np.int64, copy=False)),
        torch.from_numpy(log_kernel.astype(np.float32, copy=False)),
    )


# Read (2, E) or (E, 2) graph edges with explicit shape checks.
def edge_index_tensor_checked(adata, device):
    edge_index = np.asarray(adata.uns['edge_index'])
    if edge_index.ndim != 2:
        raise ValueError(f'Expected a 2D edge_index, got {edge_index.shape}.')
    if edge_index.shape[0] != 2 and edge_index.shape[1] == 2:
        edge_index = edge_index.T
    if edge_index.shape[0] != 2:
        raise ValueError(f'Expected edge_index shape (2, E), got {edge_index.shape}.')
    return torch.as_tensor(edge_index, dtype=torch.long, device=device)


# Concatenate all node, one-hop, and two-hop scales, including zero-weight blocks.
def multiscale_latent_all_scales(z, edge_index, weights=(1.0, 0.3, 0.1)):
    z0 = F.normalize(z, dim=1)
    z1 = F.normalize(neighbor_mean(z0, edge_index), dim=1)
    z2 = F.normalize(neighbor_mean(z1, edge_index), dim=1)
    scales = (z0, z1, z2)
    result = torch.cat([np.sqrt(weight) * scale for (weight, scale) in zip(weights, scales)], dim=1)
    return F.normalize(result, dim=1)


def multiscale_latent_checked(z, edge_index, weights=(1.0, 0.3, 0.1)):
    if len(weights) != 3 or any(weight < 0 for weight in weights):
        raise ValueError("context_weights must contain three non-negative values.")
    if not any(weight > 0 for weight in weights):
        raise ValueError("At least one context weight must be positive.")
    return multiscale_latent(z, edge_index, weights)


def spatial_knn_candidates_checked(coords, spatial_sigma, k=64):
    coords = np.asarray(coords, dtype=np.float32)
    if coords.shape[0] == 0:
        raise ValueError("Cannot build KNN candidates for an empty slice.")
    return spatial_knn_candidates(coords, spatial_sigma, k)
