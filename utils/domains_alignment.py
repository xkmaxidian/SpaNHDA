import os
import anndata as ad
import cellcharter as cc
import matplotlib
# matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
import scvi
import squidpy as sq
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


def to_dense(expression):
    if sparse.issparse(expression):
        return expression.toarray().astype(np.float32)
    return np.asarray(expression, dtype=np.float32)


def make_domain_data(expression, template, genes, slice_name):
    data = ad.AnnData(
        X=to_dense(expression),
        obs=template.obs.copy(),
        var=pd.DataFrame(index=pd.Index(genes, dtype=str)),
    )
    data.obs['slice_name'] = slice_name
    data.obsm['spatial'] = np.asarray(template.obsm['spatial']).copy()
    data.obs_names_make_unique()
    data.var_names_make_unique()
    return data


def build_spatial_graph(data):
    sq.gr.spatial_neighbors(data, coord_type='generic', delaunay=True)
    cc.gr.remove_long_links(data)


def fit_representation(data, n_layers, scvi_epochs, batch_key=None, sample_key=None, build_graph=True):
    if build_graph:
        build_spatial_graph(data)
    scvi.model.SCVI.setup_anndata(data, batch_key=batch_key)
    model = scvi.model.SCVI(data)
    model.train(
        max_epochs=scvi_epochs,
        early_stopping=True,
        batch_size=8192,
        accelerator="gpu",
        devices=1,
        enable_progress_bar=True,
        enable_model_summary=False,
        logger=False,
    )
    data.obsm['X_scVI'] = model.get_latent_representation()
    cc.gr.aggregate_neighbors(
        data,
        n_layers=n_layers,
        use_rep='X_scVI',
        sample_key=sample_key,
        out_key='X_cellcharter',
    )
    return data


def cluster_domains(data, n_clusters):
    cluster = cc.tl.Cluster(n_clusters=n_clusters, covariance_type='full', random_state=42)
    cluster.fit(data, use_rep='X_cellcharter')
    return np.asarray(cluster.predict(data, use_rep='X_cellcharter'), dtype=int)


def match_domain_labels(
    reference_labels,
    target_labels,
    n_clusters,
    return_mapping=False,
):
    overlap = np.zeros((n_clusters, n_clusters), dtype=np.int64)
    np.add.at(overlap, (reference_labels, target_labels), 1)
    reference_size = np.bincount(reference_labels, minlength=n_clusters)[:, None]
    target_size = np.bincount(target_labels, minlength=n_clusters)[None, :]
    score = overlap / np.sqrt(reference_size * target_size + 1e-12)
    reference_ids, target_ids = linear_sum_assignment(-score)
    mapping = dict(zip(target_ids, reference_ids))
    matched_labels = np.asarray(
        [mapping[label] for label in target_labels], dtype=int
    )
    if return_mapping:
        return matched_labels, mapping
    return matched_labels


def evaluate_single_predicted_panel_domains(
    spatial_adata,
    ground_truth_adata,
    predicted_expression,
    save_path,
    slice_name,
    panel_name,
    n_clusters=13,
    n_layers=3,
    scvi_epochs=20,
    point_size=0.05,
    train_ground_truth=True,
    ground_truth_reference_path=None,
):
    """Compare a predicted panel with a saved or newly trained reference.

    The prediction labels are matched one-to-one to the ground-truth labels
    before plotting, so a matched domain always uses the same integer ID and
    therefore the same colour in both panels. Set ``train_ground_truth=True``
    once to train and save the reference, then use ``False`` with the same
    ``ground_truth_reference_path`` for every method being compared.
    """
    ground_truth_expression = to_dense(ground_truth_adata.X)
    predicted_expression = to_dense(predicted_expression)
    gene_names = ground_truth_adata.var_names.astype(str).to_numpy()

    predicted_domains = make_domain_data(
        predicted_expression,
        spatial_adata,
        gene_names,
        f'{slice_name}_predicted_{panel_name}',
    )

    if ground_truth_reference_path is None:
        ground_truth_reference_path = save_path + '_ground_truth_reference.npz'
    elif not str(ground_truth_reference_path).lower().endswith('.npz'):
        ground_truth_reference_path = str(ground_truth_reference_path) + '.npz'

    if train_ground_truth:
        ground_truth_domains = make_domain_data(
            ground_truth_expression,
            spatial_adata,
            gene_names,
            f'{slice_name}_ground_truth_{panel_name}',
        )
        print(
            f'\n[CellCharter] Training {slice_name} ground-truth {panel_name} '
            'reference ...'
        )
        scvi.settings.seed = 42
        fit_representation(ground_truth_domains, n_layers, scvi_epochs)
        ground_truth_labels = cluster_domains(ground_truth_domains, n_clusters)
        reference_dir = os.path.dirname(ground_truth_reference_path)
        if reference_dir:
            os.makedirs(reference_dir, exist_ok=True)
        np.savez_compressed(
            ground_truth_reference_path,
            ground_truth_labels=np.asarray(ground_truth_labels, dtype=np.int64),
            obs_names=spatial_adata.obs_names.astype(str).to_numpy(),
            n_clusters=np.asarray(n_clusters, dtype=np.int64),
            slice_name=np.asarray(str(slice_name)),
            panel_name=np.asarray(str(panel_name)),
        )
        print(
            '[CellCharter] Saved fixed ground-truth reference to: '
            f'{ground_truth_reference_path}'
        )
    else:
        if not os.path.exists(ground_truth_reference_path):
            raise FileNotFoundError(
                'Saved ground-truth reference does not exist: '
                f'{ground_truth_reference_path}. Run once with '
                'train_ground_truth=True first.'
            )
        with np.load(ground_truth_reference_path, allow_pickle=True) as reference:
            required_keys = {'ground_truth_labels', 'obs_names', 'n_clusters'}
            missing_keys = required_keys.difference(reference.files)
            if missing_keys:
                raise ValueError(
                    f'Ground-truth reference is missing keys: {sorted(missing_keys)}.'
                )
            ground_truth_labels = np.asarray(
                reference['ground_truth_labels'], dtype=np.int64
            )
            reference_obs_names = np.asarray(reference['obs_names']).astype(str)
            reference_n_clusters = int(np.asarray(reference['n_clusters']).item())
        current_obs_names = spatial_adata.obs_names.astype(str).to_numpy()
        if not np.array_equal(reference_obs_names, current_obs_names):
            raise ValueError(
                'Saved ground-truth reference cell order differs from the '
                'current spatial_adata.'
            )
        if reference_n_clusters != int(n_clusters):
            raise ValueError(
                f'Saved reference uses {reference_n_clusters} domains, but '
                f'n_clusters={n_clusters} was requested.'
            )
        if len(ground_truth_labels) != spatial_adata.n_obs:
            raise ValueError(
                'Saved ground-truth label count does not match the current '
                'number of cells.'
            )
        print(
            '[CellCharter] Loaded fixed ground-truth reference from: '
            f'{ground_truth_reference_path}'
        )

    print(
        f'[CellCharter] Training {slice_name} SpaNDHA-predicted {panel_name} '
        'independently ...'
    )
    scvi.settings.seed = 42
    fit_representation(predicted_domains, n_layers, scvi_epochs)
    predicted_labels_raw = cluster_domains(predicted_domains, n_clusters)

    nmi = normalized_mutual_info_score(
        ground_truth_labels, predicted_labels_raw
    )
    ari = adjusted_rand_score(ground_truth_labels, predicted_labels_raw)
    predicted_labels, label_mapping = match_domain_labels(
        ground_truth_labels,
        predicted_labels_raw,
        n_clusters,
        return_mapping=True,
    )

    print(f'{slice_name} {panel_name} domain agreement: NMI={nmi:.4f}, ARI={ari:.4f}')
    print(
        'Prediction-to-ground-truth domain mapping: '
        + ', '.join(
            f'{predicted_id}->{ground_truth_id}'
            for predicted_id, ground_truth_id in sorted(label_mapping.items())
        )
    )

    coordinates = np.asarray(spatial_adata.obsm['spatial'])
    palette = plt.get_cmap('tab20', n_clusters)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = [
        (axes[0], ground_truth_labels,
         f'{slice_name}: ground-truth {panel_name}'),
        (axes[1], predicted_labels,
         f'{slice_name}: SpaNDHA-predicted {panel_name}'),
    ]
    for axis, labels, title in panels:
        axis.scatter(
            coordinates[:, 0], coordinates[:, 1],
            c=labels, cmap=palette,
            vmin=-0.5, vmax=n_clusters - 0.5,
            s=point_size, linewidths=0, rasterized=True,
        )
        axis.set_title(title)
        axis.set_aspect('equal')
        axis.invert_yaxis()
        axis.axis('off')

    handles = [
        Line2D(
            [0], [0], marker='o', linestyle='', markersize=6,
            markerfacecolor=palette(i), markeredgecolor='none',
            label=str(i),
        )
        for i in range(n_clusters)
    ]
    fig.legend(
        handles=handles, title='Domain',
        loc='center right', frameon=False,
    )
    fig.suptitle(f'NMI={nmi:.4f}, ARI={ari:.4f}', fontsize=12)
    fig.tight_layout(rect=(0, 0, 0.92, 0.95))

    output_dir = os.path.dirname(save_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fig.savefig(save_path + '.pdf', bbox_inches='tight', dpi=300)
    # plt.close(fig)
    plt.show()
    predicted_ids = np.asarray(sorted(label_mapping), dtype=int)
    ground_truth_ids = np.asarray(
        [label_mapping[label] for label in predicted_ids], dtype=int
    )
    np.savez_compressed(
        save_path + '_result.npz',
        ground_truth_labels=ground_truth_labels,
        predicted_labels_raw=predicted_labels_raw,
        predicted_labels=predicted_labels,
        mapping_predicted_ids=predicted_ids,
        mapping_ground_truth_ids=ground_truth_ids,
        nmi=np.asarray(nmi),
        ari=np.asarray(ari),
    )
    pd.DataFrame([{
        'Slice': slice_name,
        'Panel': panel_name,
        'Number_of_domains': n_clusters,
        'NMI': nmi,
        'ARI': ari,
        'Ground_truth_reference': ground_truth_reference_path,
    }]).to_csv(save_path + '_NMI_ARI.csv', index=False)

    return {
        'ground_truth_labels': ground_truth_labels,
        'predicted_labels_raw': predicted_labels_raw,
        'predicted_labels': predicted_labels,
        'label_mapping': label_mapping,
        'NMI': nmi,
        'ARI': ari,
        'ground_truth_reference_path': ground_truth_reference_path,
    }


def match_domains_by_space(coords1, labels1, coords2, labels2, n_clusters):
    def normalize_coordinates(coords):
        coords = np.asarray(coords, dtype=np.float64)
        return (coords - coords.min(axis=0)) / (np.ptp(coords, axis=0) + 1e-12)

    normalized1 = normalize_coordinates(coords1)
    normalized2 = normalize_coordinates(coords2)
    nearest1 = cKDTree(normalized1).query(normalized2, k=1)[1]
    return match_domain_labels(labels1[nearest1], labels2, n_clusters)


def spatial_domain_metrics(
    adata1,
    adata2,
    panelB1,
    panelA2,
    save_path,
    n_layers=3,
    scvi_epochs=50,
    full_adata1=None,
    full_adata2=None,
    nmi_domain_numbers=None,
):
    scvi.settings.seed = 42

    panel_a_genes = adata1.var_names.astype(str).to_numpy()
    panel_b_genes = adata2.var_names.astype(str).to_numpy()
    full_genes = np.concatenate([panel_a_genes, panel_b_genes])
    panel_b1 = to_dense(panelB1)
    panel_a2 = to_dense(panelA2)

    # Quantitative NMI uses only the predicted held-out panel.
    predicted1 = make_domain_data(panel_b1, adata1, panel_b_genes, 'Slice1')
    predicted2 = make_domain_data(panel_a2, adata2, panel_a_genes, 'Slice2')

    reference1 = make_domain_data(
        full_adata1[:, full_genes].X, adata1, full_genes, 'Slice1'
    )
    reference2 = make_domain_data(
        full_adata2[:, full_genes].X, adata2, full_genes, 'Slice2'
    )
    analyses = [
        ('Slice 1 measured full panel', reference1),
        ('Slice 1 predicted Panel B', predicted1),
        ('Slice 2 measured full panel', reference2),
        ('Slice 2 predicted Panel A', predicted2),
    ]
    for name, data in analyses:
        print(f'\n[CellCharter] Training {name} ...')
        fit_representation(data, n_layers, scvi_epochs)
        print(f'[CellCharter] Finished {name}.')

    if nmi_domain_numbers is None:
        nmi_domain_numbers = range(10, 13)
    domain_numbers = sorted(set(int(k) for k in nmi_domain_numbers))
    nmi_rows = []
    for k in domain_numbers:
        print(f'[CellCharter] Fitting GMM with {k} domains ...')
        reference_labels1 = cluster_domains(reference1, k)
        reference_labels2 = cluster_domains(reference2, k)
        predicted_labels1 = cluster_domains(predicted1, k)
        predicted_labels2 = cluster_domains(predicted2, k)

        comparisons = [
            ('Slice 1', 'Panel B', reference_labels1, predicted_labels1),
            ('Slice 2', 'Panel A', reference_labels2, predicted_labels2),
        ]
        for slice_name, panel_name, reference_values, predicted_values in comparisons:
            nmi = normalized_mutual_info_score(reference_values, predicted_values)
            ari = adjusted_rand_score(reference_values, predicted_values)
            nmi_rows.append({
                'Slice': slice_name,
                'Method': 'SpaNHDA',
                'Predicted_panel': panel_name,
                'Number_of_domains': k,
                'NMI': nmi,
                'ARI': ari,
            })
            print(
                f'  {slice_name}, predicted {panel_name}, '
                f'NMI={nmi:.4f}, ARI={ari:.4f}'
            )

    nmi_table = pd.DataFrame(nmi_rows)
    output_dir = os.path.dirname(save_path)

    # ==================== 计算两个切片的平均NMI和ARI ====================
    mean_table = nmi_table.groupby('Number_of_domains', as_index=False)[['NMI', 'ARI']].mean()

    print('\nMean NMI and ARI across two slices:')
    print(mean_table.to_string(index=False))

    # 计算所有Domain数量下的总体均值
    print(f"\nOverall mean NMI: {mean_table['NMI'].mean():.4f}")
    print(f"Overall mean ARI: {mean_table['ARI'].mean():.4f}")

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    nmi_table.to_csv(save_path + '_NMI_ARI.csv', index=False)

    metric_fig, metric_axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for slice_name, values in nmi_table.groupby('Slice'):
        panel_name = values['Predicted_panel'].iloc[0]
        label = f'{slice_name}: SpaNHDA predicted {panel_name}'
        for axis, metric in zip(metric_axes, ['NMI', 'ARI']):
            axis.plot(
                values['Number_of_domains'], values[metric],
                marker='o', markersize=3, label=label,
            )
    for axis, metric in zip(metric_axes, ['NMI', 'ARI']):
        axis.set_xlabel('Number of domains')
        axis.set_ylabel(metric)
        axis.set_xticks(domain_numbers)
        axis.legend(frameon=False, fontsize=8)
    metric_fig.tight_layout()
    metric_fig.savefig(save_path + '_NMI_ARI.pdf', bbox_inches='tight', dpi=300)
    plt.close(metric_fig)

    return {
        'reference1': reference1,
        'reference2': reference2,
        'predicted_panel_b1': predicted1,
        'predicted_panel_a2': predicted2,
    }, nmi_table


def plot_spatial_domains(
    adata1,
    adata2,
    panelB1,
    panelA2,
    save_path,
    n_clusters=11,
    n_layers=5,
    scvi_epochs=100,
    spots_size=15
):
    """Plot domains before and after panel expansion.

    Before expansion, Slice 1 is trained with measured Panel A and Slice 2
    with measured Panel B independently. After expansion, the two slices are
    jointly trained using measured A + predicted B and predicted A + measured
    B, while their spatial graphs remain separate.
    """
    scvi.settings.seed = 42
    panel_a_genes = adata1.var_names.astype(str).to_numpy()
    panel_b_genes = adata2.var_names.astype(str).to_numpy()
    measured_a1 = to_dense(adata1.layers['X_arr'] if 'X_arr' in adata1.layers else adata1.X)
    measured_b2 = to_dense(adata2.layers['X_arr'] if 'X_arr' in adata2.layers else adata2.X)
    predicted_b1 = to_dense(panelB1)
    predicted_a2 = to_dense(panelA2)

    measured1 = make_domain_data(measured_a1, adata1, panel_a_genes, 'Slice1')
    measured2 = make_domain_data(measured_b2, adata2, panel_b_genes, 'Slice2')
    print('\n[CellCharter] Training Slice 1 measured Panel A ...')
    fit_representation(measured1, n_layers, scvi_epochs)
    print('[CellCharter] Training Slice 2 measured Panel B ...')
    fit_representation(measured2, n_layers, scvi_epochs)
    measured_labels1 = cluster_domains(measured1, n_clusters)
    measured_labels2_raw = cluster_domains(measured2, n_clusters)
    measured_labels2 = match_domains_by_space(
        adata1.obsm['spatial'],
        measured_labels1,
        adata2.obsm['spatial'],
        measured_labels2_raw,
        n_clusters,
    )

    full_genes = np.concatenate([panel_a_genes, panel_b_genes])
    expanded1 = make_domain_data(
        np.hstack([measured_a1, predicted_b1]), adata1, full_genes, 'Slice1'
    )
    expanded2 = make_domain_data(
        np.hstack([predicted_a2, measured_b2]), adata2, full_genes, 'Slice2'
    )
    expanded1.obs_names = pd.Index([f'{name}_Slice1' for name in expanded1.obs_names])
    expanded2.obs_names = pd.Index([f'{name}_Slice2' for name in expanded2.obs_names])
    build_spatial_graph(expanded1)
    build_spatial_graph(expanded2)
    expanded = ad.concat([expanded1, expanded2], join='inner', pairwise=True)
    print('[CellCharter] Jointly training the two predicted full panels ...')
    fit_representation(
        expanded,
        n_layers,
        scvi_epochs,
        batch_key='slice_name',
        sample_key='slice_name',
        build_graph=False,
    )
    expanded_labels = cluster_domains(expanded, n_clusters)
    expanded_labels1 = expanded_labels[:adata1.n_obs]
    expanded_labels2 = expanded_labels[adata1.n_obs:]

    palette = plt.get_cmap('tab20', n_clusters)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [
        (axes[0, 0], adata1.obsm['spatial'], measured_labels1,
         'Slice 1: measured Panel A'),
        (axes[0, 1], adata2.obsm['spatial'], measured_labels2,
         'Slice 2: measured Panel B'),
        (axes[1, 0], adata1.obsm['spatial'], expanded_labels1,
         'Slice 1: measured A + predicted B'),
        (axes[1, 1], adata2.obsm['spatial'], expanded_labels2,
         'Slice 2: predicted A + measured B'),
    ]
    for axis, coordinates, labels, title in panels:
        coordinates = np.asarray(coordinates)
        axis.scatter(
            coordinates[:, 0], coordinates[:, 1],
            c=labels, cmap=palette, vmin=-0.5, vmax=n_clusters - 0.5,
            s=spots_size, linewidths=0, rasterized=True,
        )
        axis.set_title(title)
        axis.set_aspect('equal')
        axis.invert_yaxis()
        axis.axis('off')
    handles = [
        Line2D([0], [0], marker='o', linestyle='', markersize=6,
               markerfacecolor=palette(i), markeredgecolor='none', label=str(i))
        for i in range(n_clusters)
    ]
    fig.legend(handles=handles, title='Domain', loc='center right', frameon=False)
    fig.text(0.02, 0.73, 'Measured panels', rotation=90, va='center', fontsize=12)
    fig.text(0.02, 0.27, 'Predicted full panels', rotation=90, va='center', fontsize=12)
    fig.tight_layout(rect=(0.04, 0, 0.92, 1))
    output_dir = os.path.dirname(save_path)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fig.savefig(save_path + '.pdf', bbox_inches='tight', dpi=300)
    # plt.close(fig)
    plt.show()
    return {
        'measured_slice1': measured_labels1,
        'measured_slice2': measured_labels2,
        'measured_slice2_raw': measured_labels2_raw,
        'expanded_slice1': expanded_labels1,
        'expanded_slice2': expanded_labels2,
    }


def plot_cross_platform_spatial_domains(
    adata1,
    adata2,
    panelB1,
    panelA2,
    cross_ot,
    save_path,
    n_clusters=9,
    n_layers=5,
    scvi_epochs=100,
    max_gmm_observations_per_platform=10000,
    coordinate_key='image_coor',
    slice1_spot_size=0.35,
    slice2_spot_size=8.0,
):
    """Plot before/after domains for a dense-cell and spot cross-platform pair.

    Before expansion, the two measured panels are trained independently and
    their labels are matched with the learned cross-platform OT coupling.
    After expansion, both complete panels share one scVI model and one balanced
    GMM.  Spatial graphs are still constructed separately for the two samples.
    """

    def numpy_array(value):
        if hasattr(value, 'detach'):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    def ot_overlap(labels1, labels2):
        labels1 = np.asarray(labels1, dtype=int)
        labels2 = np.asarray(labels2, dtype=int)

        if isinstance(cross_ot, dict) and {'q', 'r', 'g'} <= set(cross_ot):
            q = numpy_array(cross_ot['q'])
            r = numpy_array(cross_ot['r'])
            g = numpy_array(cross_ot['g']).reshape(-1).clip(1e-12)
            if q.shape[0] == labels2.size and r.shape[0] == labels1.size:
                q, r = r, q
            if q.shape[0] != labels1.size or r.shape[0] != labels2.size:
                raise ValueError(
                    'Cross-OT dimensions do not match Slice 1 and Slice 2: '
                    f'q={q.shape}, r={r.shape}, n1={labels1.size}, n2={labels2.size}.'
                )
            grouped_q = np.zeros((n_clusters, q.shape[1]), dtype=np.float64)
            grouped_r = np.zeros((n_clusters, r.shape[1]), dtype=np.float64)
            np.add.at(grouped_q, labels1, q)
            np.add.at(grouped_r, labels2, r)
            return (grouped_q / g[None, :]) @ grouped_r.T

        coupling = cross_ot
        if sparse.issparse(coupling):
            if coupling.shape == (labels2.size, labels1.size):
                coupling = coupling.T
            if coupling.shape != (labels1.size, labels2.size):
                raise ValueError('Cross-OT matrix dimensions do not match the two slices.')
            overlap = np.zeros((n_clusters, n_clusters), dtype=np.float64)
            for left in range(n_clusters):
                rows = labels1 == left
                for right in range(n_clusters):
                    overlap[left, right] = coupling[rows][:, labels2 == right].sum()
            return overlap

        coupling = numpy_array(coupling)
        if coupling.shape == (labels2.size, labels1.size):
            coupling = coupling.T
        if coupling.shape != (labels1.size, labels2.size):
            raise ValueError('Cross-OT matrix dimensions do not match the two slices.')
        indicator1 = np.eye(n_clusters, dtype=np.float64)[labels1]
        indicator2 = np.eye(n_clusters, dtype=np.float64)[labels2]
        return indicator1.T @ coupling @ indicator2

    def hungarian_mapping(overlap):
        row_mass = overlap.sum(axis=1, keepdims=True)
        col_mass = overlap.sum(axis=0, keepdims=True)
        score = overlap / np.sqrt(row_mass * col_mass + 1e-12)
        reference_ids, target_ids = linear_sum_assignment(-score)
        mapping = dict(zip(target_ids, reference_ids))
        return mapping, score

    def relabel(labels, mapping):
        return np.asarray([mapping.get(int(value), int(value)) for value in labels], dtype=int)

    def balanced_gmm(rep1, rep2):
        # CellCharter representations have different scales for dense cells and
        # sparse spots.  Standardising within each platform removes this purely
        # technical offset while retaining spatial variation within each slice.
        rep1 = StandardScaler().fit_transform(np.asarray(rep1, dtype=np.float64))
        rep2 = StandardScaler().fit_transform(np.asarray(rep2, dtype=np.float64))
        rng = np.random.default_rng(42)
        sample_size = min(
            rep1.shape[0], rep2.shape[0], int(max_gmm_observations_per_platform)
        )
        index1 = rng.choice(rep1.shape[0], sample_size, replace=False)
        index2 = rng.choice(rep2.shape[0], sample_size, replace=False)
        fit_values = np.vstack([rep1[index1], rep2[index2]])
        model = GaussianMixture(
            n_components=n_clusters,
            covariance_type='full',
            reg_covar=1e-5,
            random_state=42,
        ).fit(fit_values)
        return model.predict(rep1), model.predict(rep2)

    scvi.settings.seed = 42
    panel_a_genes = adata1.var_names.astype(str).to_numpy()
    panel_b_genes = adata2.var_names.astype(str).to_numpy()
    measured_a1 = to_dense(adata1.layers['X_arr'] if 'X_arr' in adata1.layers else adata1.X)
    measured_b2 = to_dense(adata2.layers['X_arr'] if 'X_arr' in adata2.layers else adata2.X)
    predicted_b1 = to_dense(panelB1)
    predicted_a2 = to_dense(panelA2)

    # Before: independent models, followed by OT-based label matching.
    measured1 = make_domain_data(measured_a1, adata1, panel_a_genes, 'Slice1')
    measured2 = make_domain_data(measured_b2, adata2, panel_b_genes, 'Slice2')
    print('\n[Cross-platform CellCharter] Training measured Panel A on Slice 1 ...')
    fit_representation(measured1, n_layers, scvi_epochs)
    print('[Cross-platform CellCharter] Training measured Panel B on Slice 2 ...')
    fit_representation(measured2, n_layers, scvi_epochs)
    measured_labels1 = cluster_domains(measured1, n_clusters)
    measured_labels2_raw = cluster_domains(measured2, n_clusters)
    before_mapping, before_score = hungarian_mapping(
        ot_overlap(measured_labels1, measured_labels2_raw)
    )
    measured_labels2 = relabel(measured_labels2_raw, before_mapping)

    # After: one expression model and one balanced GMM, but no cross-slice
    # spatial edges are introduced.
    full_genes = np.concatenate([panel_a_genes, panel_b_genes])
    expanded1 = make_domain_data(
        np.hstack([measured_a1, predicted_b1]), adata1, full_genes, 'Slice1'
    )
    expanded2 = make_domain_data(
        np.hstack([predicted_a2, measured_b2]), adata2, full_genes, 'Slice2'
    )
    expanded1.obs_names = pd.Index([f'{name}_Slice1' for name in expanded1.obs_names])
    expanded2.obs_names = pd.Index([f'{name}_Slice2' for name in expanded2.obs_names])
    build_spatial_graph(expanded1)
    build_spatial_graph(expanded2)
    expanded = ad.concat([expanded1, expanded2], join='inner', pairwise=True)
    print('[Cross-platform CellCharter] Jointly training the two expanded panels ...')
    fit_representation(
        expanded,
        n_layers,
        scvi_epochs,
        batch_key='slice_name',
        sample_key='slice_name',
        build_graph=False,
    )
    representation = np.asarray(expanded.obsm['X_cellcharter'])
    expanded_labels1_raw, expanded_labels2_raw = balanced_gmm(
        representation[:adata1.n_obs], representation[adata1.n_obs:]
    )

    # Give the after-row domains the same colour semantics as the before row.
    after_overlap = np.zeros((n_clusters, n_clusters), dtype=np.float64)
    for before, after in (
        (measured_labels1, expanded_labels1_raw),
        (measured_labels2, expanded_labels2_raw),
    ):
        table = np.zeros((n_clusters, n_clusters), dtype=np.float64)
        np.add.at(table, (before, after), 1.0)
        after_overlap += table / max(len(before), 1)
    after_mapping, after_score = hungarian_mapping(after_overlap)
    expanded_labels1 = relabel(expanded_labels1_raw, after_mapping)
    expanded_labels2 = relabel(expanded_labels2_raw, after_mapping)

    coords1 = np.asarray(
        adata1.obsm[coordinate_key]
        if coordinate_key in adata1.obsm else adata1.obsm['spatial']
    )[:, :2]
    coords2 = np.asarray(
        adata2.obsm[coordinate_key]
        if coordinate_key in adata2.obsm else adata2.obsm['spatial']
    )[:, :2]
    palette = plt.get_cmap('tab20', n_clusters)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [
        (axes[0, 0], coords1, measured_labels1, slice1_spot_size,
         'Slice 1 (Xenium): measured Panel A'),
        (axes[0, 1], coords2, measured_labels2, slice2_spot_size,
         'Slice 2 (Visium): measured Panel B'),
        (axes[1, 0], coords1, expanded_labels1, slice1_spot_size,
         'Slice 1 (Xenium): measured A + predicted B'),
        (axes[1, 1], coords2, expanded_labels2, slice2_spot_size,
         'Slice 2 (Visium): predicted A + measured B'),
    ]
    for axis, coordinates, labels, point_size, title in panels:
        axis.scatter(
            coordinates[:, 0], coordinates[:, 1],
            c=labels, cmap=palette, vmin=-0.5, vmax=n_clusters - 0.5,
            s=point_size, linewidths=0, rasterized=True,
        )
        axis.set_title(title)
        axis.set_aspect('equal')
        axis.invert_yaxis()
        axis.axis('off')

    handles = [
        Line2D([0], [0], marker='o', linestyle='', markersize=6,
               markerfacecolor=palette(i), markeredgecolor='none', label=str(i))
        for i in range(n_clusters)
    ]
    fig.legend(handles=handles, title='OT-matched domain', loc='center right', frameon=False)
    fig.text(0.02, 0.73, 'Measured panels', rotation=90, va='center', fontsize=12)
    fig.text(0.02, 0.27, 'Predicted full panels', rotation=90, va='center', fontsize=12)
    fig.tight_layout(rect=(0.04, 0, 0.91, 1))

    output_dir = os.path.dirname(save_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fig.savefig(save_path + '.pdf', bbox_inches='tight', dpi=300)
    fig.savefig(save_path + '.png', bbox_inches='tight', dpi=300)
    # plt.close(fig)
    plt.show()

    assignments = pd.concat([
        pd.DataFrame({
            'observation': adata1.obs_names.astype(str), 'platform': 'Xenium',
            'before_domain': measured_labels1, 'after_domain': expanded_labels1,
        }),
        pd.DataFrame({
            'observation': adata2.obs_names.astype(str), 'platform': 'Visium',
            'before_domain': measured_labels2, 'after_domain': expanded_labels2,
        }),
    ], ignore_index=True)
    assignments.to_csv(save_path + '_assignments.csv', index=False)
    pd.DataFrame(before_score).to_csv(save_path + '_before_OT_match_scores.csv', index=False)
    pd.DataFrame(after_score).to_csv(save_path + '_after_colour_match_scores.csv', index=False)

    count_rows = []
    for stage, platform, labels in (
        ('Before', 'Xenium', measured_labels1),
        ('Before', 'Visium', measured_labels2),
        ('After', 'Xenium', expanded_labels1),
        ('After', 'Visium', expanded_labels2),
    ):
        counts = np.bincount(labels, minlength=n_clusters)
        for domain, count in enumerate(counts):
            count_rows.append({
                'stage': stage,
                'platform': platform,
                'domain': domain,
                'count': int(count),
                'fraction': float(count / max(counts.sum(), 1)),
            })
    domain_counts = pd.DataFrame(count_rows)
    domain_counts.to_csv(save_path + '_domain_counts.csv', index=False)
    print('\nCross-platform spatial-domain counts:')
    print(domain_counts.pivot_table(
        index=['stage', 'platform'], columns='domain', values='count', fill_value=0
    ).to_string())

    return {
        'measured_slice1': measured_labels1,
        'measured_slice2': measured_labels2,
        'measured_slice2_raw': measured_labels2_raw,
        'expanded_slice1': expanded_labels1,
        'expanded_slice2': expanded_labels2,
        'expanded_slice1_raw': expanded_labels1_raw,
        'expanded_slice2_raw': expanded_labels2_raw,
        'before_mapping': before_mapping,
        'after_mapping': after_mapping,
        'domain_counts': domain_counts,
    }


def plot_spatialglue_multiomics_domains(
    adata1,
    adata2,
    panelB1,
    panelA2,
    save_path,
    n_clusters=9,
    device='cuda:0',
    epochs=800,
    modality1_name='Metabolomics',
    modality2_name='Transcriptomics',
    annotation_key=None,
    point_size=8,
    n_neighbors=3,
):
    import scanpy as sc
    import torch
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture

    try:
        from SpatialGlue.preprocess import construct_neighbor_graph, fix_seed
        from SpatialGlue.SpatialGlue_pyG import Train_SpatialGlue
    except ImportError as error:
        raise ImportError('Please install SpatialGlue first: pip install SpatialGlue') from error

    paper_annotation_colors = {
        'ACB': '#9C9BE9',
        'CP_lesion': '#87CEEB',
        'CP_intact': '#1F77B4',
        'CTX': '#088C00',
        'LSX': '#ED746A',
        'MSC': '#D92B03',
        'OT': '#CD3278',
        'VL': '#808080',
        'aco': '#F4A63A',
        'cc': '#FF7F0E',
        'nan': '#DCDCDC',
    }

    panel_b1 = to_dense(panelB1)
    panel_a2 = to_dense(panelA2)

    def minmax_scale(expression):
        values = to_dense(expression)
        minimum = values.min(axis=0, keepdims=True)
        maximum = values.max(axis=0, keepdims=True)
        return (values - minimum) / (maximum - minimum + 1e-12)

    def measured_expression(data):
        # Preprocess_adata(scale=True) stores the paper-normalized matrix here.
        return data.layers['X_arr'] if 'X_arr' in data.layers else data.X

    def make_modality(expression, template, var_names):
        data = ad.AnnData(
            X=minmax_scale(expression),
            obs=template.obs.copy(),
            var=pd.DataFrame(index=pd.Index(var_names, dtype=str)),
        )
        data.obsm['spatial'] = np.asarray(template.obsm['spatial']).copy()
        data.obs_names_make_unique()
        data.var_names_make_unique()
        return data

    def add_spatialglue_pca(data, n_components):
        # Official SpatialGlue SPOTS preprocessing scales and PCA-reduces both omics.
        sc.pp.scale(data)
        data.obsm['feat'] = PCA(
            n_components=n_components, random_state=2022
        ).fit_transform(to_dense(data.X)).astype(np.float32)

    def gmm_domains(embedding):
        embedding = np.asarray(embedding, dtype=np.float32)
        # Keep at most 20 dimensions before fitting a full-covariance GMM.
        n_comps = min(20, embedding.shape[1], embedding.shape[0] - 1)
        if embedding.shape[1] > n_comps:
            embedding = PCA(n_components=n_comps, random_state=2022).fit_transform(embedding)
        model = GaussianMixture(
            n_components=n_clusters,
            covariance_type='full',
            random_state=2022,
            n_init=6,
            reg_covar=1e-6,
        )
        return model.fit_predict(embedding)

    def single_omics_domains(data):
        return gmm_domains(data.obsm['feat'])

    def spatialglue_domains(omics1, omics2):
        fix_seed(2022)
        data = construct_neighbor_graph(
            omics1, omics2, datatype='SPOTS', n_neighbors=n_neighbors
        )
        model = Train_SpatialGlue(
            data,
            datatype='SPOTS',
            device=torch.device(device),
            random_seed=2022,
        )

        model.epochs = epochs
        embedding = np.asarray(model.train()['SpatialGlue'])
        labels = gmm_domains(embedding)
        return labels, embedding

    # Slice 1 measures metabolomics; Slice 2 measures transcriptomics.
    modality1_slice1 = make_modality(measured_expression(adata1), adata1, adata1.var_names)
    modality2_slice1 = make_modality(panel_b1, adata1, adata2.var_names)
    modality2_slice2 = make_modality(measured_expression(adata2), adata2, adata2.var_names)
    modality1_slice2 = make_modality(panel_a2, adata2, adata1.var_names)

    # Official SPOTS uses (smaller modality size - 1) PCs for both modalities.
    # n_pcs = max(2, min(
    #     adata1.n_vars,
    #     adata2.n_vars,
    #     adata1.n_obs,
    #     adata2.n_obs,
    # ))
    n_pcs = 20

    for data in (
        modality2_slice1, modality1_slice1,
        modality2_slice2, modality1_slice2,
    ):
        add_spatialglue_pca(data, n_pcs)

    print(f'[SpatialGlue] both omics PCA: {n_pcs} dimensions')
    print(f'[SpatialGlue] spatial KNN: k={n_neighbors}')

    before1 = single_omics_domains(modality1_slice1)
    before2 = single_omics_domains(modality2_slice2)
    # SpatialGlue expects transcriptomics first and the smaller modality second.
    after1, embedding1 = spatialglue_domains(modality2_slice1, modality1_slice1)
    after2, embedding2 = spatialglue_domains(modality2_slice2, modality1_slice2)

    if annotation_key is None:
        annotation_key = next((
            key for key in ['Annotation', 'annotation', 'region', 'cell_type']
            if key in adata1.obs and key in adata2.obs
        ), None)
    if annotation_key is None:
        raise ValueError('Annotation is required to compute NMI/ARI and align colors.')

    annotations = pd.concat([
        adata1.obs[annotation_key].astype(str),
        adata2.obs[annotation_key].astype(str),
    ])
    paper_order = list(paper_annotation_colors)
    present = set(annotations)
    categories = [value for value in paper_order if value in present]
    categories += sorted(present.difference(paper_order))
    color_map = paper_annotation_colors.copy()
    extra_categories = [value for value in categories if value not in color_map]
    for value, color in zip(extra_categories, plt.cm.tab20(np.linspace(0, 1, len(extra_categories)))):
        color_map[value] = color

    def evaluate_and_match(data, labels):
        truth = data.obs[annotation_key].astype(str).to_numpy()
        valid = ~np.isin(truth, ['nan', 'NaN', 'None', ''])
        if valid.sum() == 0:
            raise ValueError('No annotated spots remain after excluding annotation=nan.')

        nmi = normalized_mutual_info_score(truth[valid], labels[valid])
        ari = adjusted_rand_score(truth[valid], labels[valid])

        truth_categories = [value for value in paper_order if value != 'nan' and value in set(truth[valid])]
        truth_categories += sorted(set(truth[valid]).difference(truth_categories))
        clusters = np.unique(labels)
        overlap = np.zeros((len(clusters), len(truth_categories)), dtype=int)
        for i, cluster in enumerate(clusters):
            for j, category in enumerate(truth_categories):
                overlap[i, j] = np.sum(valid & (labels == cluster) & (truth == category))

        row_ind, col_ind = linear_sum_assignment(-overlap)
        mapping = {
            int(clusters[i]): truth_categories[j]
            for i, j in zip(row_ind, col_ind)
        }
        # Only used when cluster count exceeds the number of annotation classes.
        for i, cluster in enumerate(clusters):
            if int(cluster) not in mapping:
                mapping[int(cluster)] = truth_categories[int(np.argmax(overlap[i]))]

        matched_names = np.asarray([mapping[int(label)] for label in labels])
        matched_colors = np.asarray([color_map[name] for name in matched_names])
        return nmi, ari, mapping, matched_colors

    panel_results = {
        'before_slice1': evaluate_and_match(adata1, before1),
        'before_slice2': evaluate_and_match(adata2, before2),
        'after_slice1': evaluate_and_match(adata1, after1),
        'after_slice2': evaluate_and_match(adata2, after2),
    }
    metrics = pd.DataFrame([
        ['Before SpaNHDA', 'Slice 1', panel_results['before_slice1'][0], panel_results['before_slice1'][1]],
        ['Before SpaNHDA', 'Slice 2', panel_results['before_slice2'][0], panel_results['before_slice2'][1]],
        ['After SpaNHDA', 'Slice 1', panel_results['after_slice1'][0], panel_results['after_slice1'][1]],
        ['After SpaNHDA', 'Slice 2', panel_results['after_slice2'][0], panel_results['after_slice2'][1]],
    ], columns=['Stage', 'Slice', 'NMI', 'ARI'])
    # print('\nSpatial domain metrics (annotation=nan excluded):')
    # print(metrics.to_string(index=False))
    for name, result in panel_results.items():
        print(name, 'domain -> annotation:', result[2])

    fig, axes = plt.subplots(3, 2, figsize=(9, 10.2))
    for axis, data, title in zip(axes[0], [adata1, adata2], ['Slice 1', 'Slice 2']):
        coordinates = np.asarray(data.obsm['spatial'])
        colors = [color_map[value] for value in data.obs[annotation_key].astype(str)]
        axis.scatter(coordinates[:, 0], coordinates[:, 1], c=colors,
                     s=point_size, linewidths=0, rasterized=True)
        axis.set_title(title)
    axes[0, 0].set_ylabel('Annotation')

    panels = [
        (axes[1, 0], adata1, panel_results['before_slice1'], f'Only {modality1_name.lower()}'),
        (axes[1, 1], adata2, panel_results['before_slice2'], f'Only {modality2_name.lower()}'),
        (axes[2, 0], adata1, panel_results['after_slice1'], 'Spatial multi-omics'),
        (axes[2, 1], adata2, panel_results['after_slice2'], 'Spatial multi-omics'),
    ]
    for axis, data, result, title in panels:
        nmi, ari, _, colors = result
        coordinates = np.asarray(data.obsm['spatial'])
        axis.scatter(coordinates[:, 0], coordinates[:, 1], c=colors,
                     s=point_size, linewidths=0, rasterized=True)
        axis.set_title(f'{title}\nNMI={nmi:.3f}, ARI={ari:.3f}')
    axes[1, 0].set_ylabel('Before SpaNHDA')
    axes[2, 0].set_ylabel('After SpaNHDA')

    for axis in axes.ravel():
        axis.set_aspect('equal')
        axis.invert_yaxis()
        axis.set_xticks([])
        axis.set_yticks([])
    annotation_handles = [
        Line2D([0], [0], marker='o', linestyle='', color=color_map[value], label=value)
        for value in categories
    ]
    fig.legend(handles=annotation_handles, title='Annotation / matched domain',
               loc='upper right', bbox_to_anchor=(0.99, 0.98),
               frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 0.84, 1))
    output_dir = os.path.dirname(save_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fig.savefig(save_path + '.pdf', bbox_inches='tight', dpi=300)
    # plt.close(fig)
    plt.show()
    metrics.to_csv(save_path + '_NMI_ARI.csv', index=False)

    return {
        'before_slice1': before1,
        'before_slice2': before2,
        'after_slice1': after1,
        'after_slice2': after2,
        'SpatialGlue_slice1': embedding1,
        'SpatialGlue_slice2': embedding2,
        'metrics': metrics,
        'color_mapping': {
            key: value[2] for key, value in panel_results.items()
        },
    }
