import os
import matplotlib
# matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile as tiff
import torch
from matplotlib.patches import ConnectionPatch, Rectangle

def plot_region_ot_trace(
    adata_list,
    target_gt,
    source_expression,
    target_expression,
    low_rank_cross,
    low_rank_source,
    gene_name,
    source_he_path,
    target_he_path,
    save_path,
    target_zoom_roi,
    source_zoom_roi=None,
    source_slice=0,
    target_slice=1,
    source_transport_reverse=False,
    roi_k=5,
    full_spot_size=0.1,
    zoom_spot_size=25,
    line_color=None,
    line_alpha=0.95,
    line_width=1.6,
    line_style=(0, (4, 2)),
    show_path_rings=True,
    he_max_side=None,
    device=None,
    transform_he=True,
    source_he_clockwise_flip=False,
    target_he_clockwise_flip=False,
    show_plot=False
):
    def to_numpy(x):
        if hasattr(x, "detach"):
            x = x.detach().cpu().numpy()
        elif hasattr(x, "toarray"):
            x = x.toarray()
        return np.asarray(x)

    def factors(transport):
        q = torch.as_tensor(np.asarray(transport["q"]), dtype=torch.float32, device=device)
        r = torch.as_tensor(np.asarray(transport["r"]), dtype=torch.float32, device=device)
        g = torch.as_tensor(
            np.asarray(transport["g"]), dtype=torch.float32, device=device
        ).reshape(-1).clamp_min(1e-12)
        return q, r, g

    def gene_index(var_names, name, label):
        names = pd.Index(var_names.astype(str))
        if name in names:
            return names.get_loc(name)
        matched = np.flatnonzero(names.str.strip().str.upper() == name.strip().upper())
        if matched.size == 1:
            return int(matched[0])
        similar = names[names.str.upper().str.contains(name.strip().upper(), regex=False)].tolist()[:10]
        raise ValueError(f"{name!r} is not present in {label}. Similar names: {similar}")

    def covering_box(coords, indices, minimum_size):
        points = coords[indices]
        size = max(
            minimum_size,
            float(np.ptp(points[:, 0])) * 1.25,
            float(np.ptp(points[:, 1])) * 1.25,
        )
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        return (
            center[0] - size / 2,
            center[0] + size / 2,
            center[1] - size / 2,
            center[1] + size / 2,
        )

    def crop_mask(coords, box):
        x_min, x_max, y_min, y_max = box
        return (
            (coords[:, 0] >= x_min)
            & (coords[:, 0] <= x_max)
            & (coords[:, 1] >= y_min)
            & (coords[:, 1] <= y_max)
        )

    def prepare_he_for_plot(image, max_side):
        height, width = image.shape[:2]
        extent = (0, width, height, 0)
        if max_side is None:
            return image, extent
        step = max(1, int(np.ceil(max(height, width) / float(max_side))))
        if step > 1:
            image = np.ascontiguousarray(image[::step, ::step])
        return image, extent

    def crop_he_for_plot(image, box):
        height, width = image.shape[:2]
        x_min = max(0, int(np.floor(box[0])))
        x_max = min(width, int(np.ceil(box[1])))
        y_min = max(0, int(np.floor(box[2])))
        y_max = min(height, int(np.ceil(box[3])))
        if x_min >= x_max or y_min >= y_max:
            raise ValueError(f"H&E crop {box} is outside image bounds {(width, height)}.")
        crop = np.ascontiguousarray(image[y_min:y_max, x_min:x_max])
        return crop, (x_min, x_max, y_max, y_min)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    source_adata = adata_list[source_slice]
    target_adata = adata_list[target_slice]
    source_expression = to_numpy(source_expression)
    target_expression = to_numpy(target_expression)

    source_gene_idx = gene_index(source_adata.var_names, gene_name, "source slice var_names")
    target_gene_idx = gene_index(target_gt.var_names, gene_name, "target ground-truth var_names")
    source_expression = source_expression[:, source_gene_idx].ravel()
    target_expression = target_expression[:, source_gene_idx].ravel()
    if "X_arr" in target_gt.layers:
        true_expression = target_gt.layers["X_arr"][:, target_gene_idx]
    else:
        true_expression = target_gt.X[:, target_gene_idx]
    true_expression = to_numpy(true_expression).ravel()

    source_coords = np.asarray(source_adata.obsm["image_coor"])[:, :2]
    target_coords = np.asarray(target_adata.obsm["image_coor"])[:, :2]
    target_roi_auto = target_zoom_roi is None
    if target_roi_auto:
        target_zoom_roi = (
            float(target_coords[:, 0].min()), float(target_coords[:, 0].max()),
            float(target_coords[:, 1].min()), float(target_coords[:, 1].max()),
        )
    source_he = (
        tiff.imread(source_he_path)
        if source_he_path.lower().endswith((".tif", ".tiff"))
        else plt.imread(source_he_path)
    )
    target_he = (
        tiff.imread(target_he_path)
        if target_he_path.lower().endswith((".tif", ".tiff"))
        else plt.imread(target_he_path)
    )
    if transform_he:
        source_he = np.flipud(np.rot90(source_he, k=1))
        target_he = np.flipud(np.rot90(target_he, k=1))
    if source_he_clockwise_flip:
        source_he = np.flipud(np.rot90(source_he, k=-1))
    if target_he_clockwise_flip:
        target_he = np.flipud(np.rot90(target_he, k=-1))

    target_mask = crop_mask(target_coords, target_zoom_roi)
    target_candidates = np.flatnonzero(target_mask)
    if target_candidates.size == 0:
        raise ValueError("target_zoom_roi does not contain any target cells.")
    source_roi_mask = None
    if source_zoom_roi is not None:
        source_roi_mask = crop_mask(source_coords, source_zoom_roi)
        if not np.any(source_roi_mask):
            raise ValueError("source_zoom_roi does not contain any source cells.")
    order = np.argsort(target_expression[target_candidates])[::-1]
    target_indices = target_candidates[order[: min(roi_k, target_candidates.size)]]

    q_cross, r_cross, g_cross = factors(low_rank_cross)
    q_source, r_source, g_source = factors(low_rank_source)
    if q_cross.shape[0] == target_adata.n_obs and r_cross.shape[0] == source_adata.n_obs:
        target_factor, middle_factor = q_cross, r_cross
    elif r_cross.shape[0] == target_adata.n_obs and q_cross.shape[0] == source_adata.n_obs:
        target_factor, middle_factor = r_cross, q_cross
    else:
        raise ValueError(
            "low_rank_cross shape does not match source/target cell counts: "
            f"q={tuple(q_cross.shape)}, r={tuple(r_cross.shape)}, "
            f"source={source_adata.n_obs}, target={target_adata.n_obs}."
        )
    if source_transport_reverse:
        middle_source_factor, observed_source_factor = r_source, q_source
    else:
        middle_source_factor, observed_source_factor = q_source, r_source
    if middle_source_factor.shape[0] != source_adata.n_obs or observed_source_factor.shape[0] != source_adata.n_obs:
        raise ValueError("low_rank_source must describe the source slice cells.")
    paths = []
    used_middle = set()
    used_source = set()
    with torch.no_grad():
        for target_idx in target_indices:
            target_to_middle = (target_factor[target_idx] / g_cross) @ middle_factor.T
            target_to_middle = target_to_middle.clamp_min(0)
            target_to_middle = target_to_middle / target_to_middle.sum().clamp_min(1e-12)
            middle_candidates = torch.topk(
                target_to_middle, k=min(100, target_to_middle.numel())
            ).indices.tolist()
            middle_idx = next(
                (idx for idx in middle_candidates if idx not in used_middle),
                middle_candidates[0],
            )
            if source_roi_mask is not None and not source_roi_mask[middle_idx]:
                continue
            used_middle.add(middle_idx)

            middle_to_source = (middle_source_factor[middle_idx] / g_source) @ observed_source_factor.T
            middle_to_source = middle_to_source.clamp_min(0)
            middle_to_source = middle_to_source / middle_to_source.sum().clamp_min(1e-12)
            source_candidates = torch.topk(
                middle_to_source,
                k=min(100, middle_to_source.numel()),
            ).indices.tolist()
            source_idx = next(
                (idx for idx in source_candidates if idx not in used_source),
                source_candidates[0],
            )
            used_source.add(source_idx)

            paths.append(
                {
                    "source_idx": source_idx,
                    "middle_idx": middle_idx,
                    "target_idx": int(target_idx),
                    "source_spot": str(source_adata.obs_names[source_idx]),
                    "middle_spot": str(source_adata.obs_names[middle_idx]),
                    "target_spot": str(target_adata.obs_names[target_idx]),
                    "gamma_hs": float(middle_to_source[source_idx].item()),
                    "gamma_hh": float(target_to_middle[middle_idx].item()),
                    "source_expression": float(source_expression[source_idx]),
                    "target_expression": float(target_expression[target_idx]),
                    "gene": gene_name,
                }
            )

    path_df = pd.DataFrame(paths)
    if path_df.empty:
        raise ValueError(
            "No target OT mapping falls inside source_zoom_roi. "
            "Please enlarge or move the source ROI."
        )
    source_indices = path_df["source_idx"].to_numpy(dtype=int)
    middle_indices = path_df["middle_idx"].to_numpy(dtype=int)
    target_indices = path_df["target_idx"].to_numpy(dtype=int)
    target_size = max(
        target_zoom_roi[1] - target_zoom_roi[0],
        target_zoom_roi[3] - target_zoom_roi[2],
    )
    if source_zoom_roi is None:
        if target_roi_auto:
            source_box = (
                float(source_coords[:, 0].min()), float(source_coords[:, 0].max()),
                float(source_coords[:, 1].min()), float(source_coords[:, 1].max()),
            )
            middle_box = source_box
        else:
            source_box = covering_box(source_coords, source_indices, target_size)
            middle_box = covering_box(source_coords, middle_indices, target_size)
    else:
        source_box = tuple(source_zoom_roi)
        middle_box = tuple(source_zoom_roi)
    if target_roi_auto:
        target_box = tuple(target_zoom_roi)
    else:
        target_center = np.array(
            [
                (target_zoom_roi[0] + target_zoom_roi[1]) / 2,
                (target_zoom_roi[2] + target_zoom_roi[3]) / 2,
            ]
        )
        target_box = (
            target_center[0] - target_size / 2,
            target_center[0] + target_size / 2,
            target_center[1] - target_size / 2,
            target_center[1] + target_size / 2,
        )
    boxes = [source_box, middle_box, target_box, target_box, target_box]

    # The whole-slide panels use a lightweight display copy, but enlarged
    # panels are cropped directly from the original H&E at native resolution.
    source_he_full, source_he_full_extent = prepare_he_for_plot(source_he, he_max_side)
    target_he_full, target_he_full_extent = prepare_he_for_plot(target_he, he_max_side)
    source_he_zoom, source_he_zoom_extent = crop_he_for_plot(source_he, middle_box)
    target_he_zoom, target_he_zoom_extent = crop_he_for_plot(target_he, target_box)
    del source_he, target_he

    save_base = os.path.splitext(save_path)[0]
    if os.path.dirname(save_base):
        os.makedirs(os.path.dirname(save_base), exist_ok=True)
    path_df.to_csv(save_base + ".csv", index=False)

    gt_vmin = true_expression.min()
    gt_vmax = true_expression.max()
    # gt_vmin = 0
    # gt_vmax = np.quantile(true_expression, 0.99)
    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(2, 5, figsize=(21, 8.5), gridspec_kw={"height_ratios": [0.52, 1.0]})
    fig.subplots_adjust(
        left=0.035,
        right=0.99,
        top=0.91,
        bottom=0.04,
        wspace=0.08,
        hspace=0.08,
    )
    full_axes = axes[0]
    zoom_axes = axes[1]

    full_axes[0].scatter(
        source_coords[:, 0],
        source_coords[:, 1],
        c=source_expression,
        # cmap="turbo",
        s=full_spot_size,
        vmin=source_expression.min(),
        vmax=source_expression.max(),
        edgecolors="none",
        rasterized=True,
    )
    full_axes[1].imshow(source_he_full, origin="upper", extent=source_he_full_extent, rasterized=True)
    full_axes[2].imshow(target_he_full, origin="upper", extent=target_he_full_extent, rasterized=True)
    full_axes[3].scatter(
        target_coords[:, 0],
        target_coords[:, 1],
        c=target_expression,
        # cmap="turbo",
        s=full_spot_size,
        vmin=0,
        vmax=gt_vmax,
        edgecolors="none",
        rasterized=True,
    )
    full_axes[4].scatter(
        target_coords[:, 0],
        target_coords[:, 1],
        c=true_expression,
        # cmap="turbo",
        s=full_spot_size,
        vmin=0,
        vmax=gt_vmax,
        edgecolors="none",
        rasterized=True,
    )

    titles = [
        rf"Source: observed {gene_name}",
        "Source H&E",
        "Target H&E",
        rf"Target: predicted {gene_name}",
        rf"Target: ground truth {gene_name}",
    ]
    full_coords = [source_coords, source_coords, target_coords, target_coords, target_coords]
    for ax, title, coords in zip(full_axes, titles, full_coords):
        ax.set_title(title, fontsize=11, pad=6)
        if coords is not None:
            x_pad = 0.02 * np.ptp(coords[:, 0])
            y_pad = 0.02 * np.ptp(coords[:, 1])
            ax.set_xlim(coords[:, 0].min() - x_pad, coords[:, 0].max() + x_pad)
            ax.set_ylim(coords[:, 1].max() + y_pad, coords[:, 1].min() - y_pad)
            ax.set_aspect("equal")

            # 加入坐标
            ax.set_xlabel("X coordinate", fontsize=8)
            ax.set_ylabel("Y coordinate", fontsize=8)
            ax.tick_params(labelsize=7)
        # ax.axis("off")

    for ax, box in zip(full_axes, boxes):
        ax.add_patch(
            Rectangle(
                (box[0], box[2]),
                box[1] - box[0],
                box[3] - box[2],
                facecolor="none",
                edgecolor="#E64B35",
                linewidth=1.8,
                zorder=12,
            )
        )

    source_mask = crop_mask(source_coords, source_box)
    target_mask = crop_mask(target_coords, target_box)
    scatter_style = {
        # "cmap": "turbo",
        "s": zoom_spot_size,
        "edgecolors": "white",
        "linewidths": 0.25,
        "rasterized": True,
    }
    scatter_style2 = {
        # "cmap": "turbo",
        "s": 1,
        "edgecolors": "white",
        "linewidths": 0.25,
        "rasterized": True,
    }  # 画宽大图的

    zoom_axes[0].scatter(
        source_coords[source_mask, 0],
        source_coords[source_mask, 1],
        c=source_expression[source_mask],
        vmin=source_expression.min(),
        vmax=source_expression.max(),
        **scatter_style,
    )
    zoom_axes[1].imshow(source_he_zoom, origin="upper", extent=source_he_zoom_extent, rasterized=True)
    zoom_axes[2].imshow(target_he_zoom, origin="upper", extent=target_he_zoom_extent, rasterized=True)
    zoom_axes[3].scatter(
        target_coords[target_mask, 0],
        target_coords[target_mask, 1],
        c=target_expression[target_mask],
        vmin=0,
        vmax=gt_vmax,
        **scatter_style,
    )
    zoom_axes[4].scatter(
        target_coords[target_mask, 0],
        target_coords[target_mask, 1],
        c=true_expression[target_mask],
        vmin=0,
        vmax=gt_vmax,
        **scatter_style,
    )

    for ax, box in zip(zoom_axes, boxes):
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[3], box[2])
        ax.set_aspect("equal")

        ax.set_xlabel("X coordinate", fontsize=8)
        ax.set_ylabel("Y coordinate", fontsize=8)
        ax.tick_params(labelsize=7)
        # ax.axis("off")

    fig.text(0.014, 0.72, "Full view", rotation=90, va="center", ha="center", fontsize=11)
    fig.text(0.014, 0.31, "Enlarged region", rotation=90, va="center", ha="center", fontsize=11)
    fig.suptitle(rf"Regional OT provenance for {gene_name}", fontsize=14, y=0.975)

    colors = ["#E69F00", "#00A6D6", "#009E73", "#CC79A7", "#0072B2"]
    ring_size = zoom_spot_size + 35
    for i, row in path_df.iterrows():
        source_idx = int(row["source_idx"])
        middle_idx = int(row["middle_idx"])
        target_idx = int(row["target_idx"])
        color = colors[i % len(colors)]
        points = [
            source_coords[source_idx],
            source_coords[middle_idx],
            target_coords[target_idx],
            target_coords[target_idx],
            target_coords[target_idx],
        ]
        if show_path_rings:
            for ax, point in zip(zoom_axes, points):
                ax.scatter(
                    point[0],
                    point[1],
                    s=ring_size,
                    facecolors="none",
                    edgecolors="#E64B35",
                    linewidths=1.3,
                    zorder=10,
                )
        path_color = color if line_color is None else line_color
        for ax_a, ax_b, point_a, point_b in (
            (zoom_axes[0], zoom_axes[1], points[0], points[1]),
            (zoom_axes[1], zoom_axes[2], points[1], points[2]),
            (zoom_axes[2], zoom_axes[3], points[2], points[3]),
        ):
            fig.add_artist(
                ConnectionPatch(
                    xyA=point_a,
                    xyB=point_b,
                    coordsA="data",
                    coordsB="data",
                    axesA=ax_a,
                    axesB=ax_b,
                    arrowstyle="-",
                    linestyle=line_style,
                    linewidth=line_width,
                    color=path_color,
                    alpha=line_alpha,
                    clip_on=False,
                    zorder=0.5,
                )
            )

    if show_plot:
        plt.show()
    else:
        fig.savefig(
            save_base + ".pdf",
            format="pdf",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
            transparent=False,
        )
    plt.close(fig)

    return path_df


def plot_domain_boundary_ot_trace(
    adata_list,
    domain_results,
    low_rank_cross,
    save_path,
    source_slice=1,
    target_slice=0,
    source_result_key="after_slice1",
    target_result_key="after_slice2",
    boundary_domains=None,
    coordinate_key="spatial",
    roi_k=10,
    roi_size=None,
    point_size=12,
    line_color="#D62728",
    device=None,
):
    """Trace cross-slice OT paths at a matched spatial-domain boundary.

    This function is independent from ``plot_region_ot_trace``. Spatial-domain
    labels are taken from the after-completion SpatialGlue results and converted
    to annotation names with the stored Hungarian mapping.
    """
    from matplotlib.lines import Line2D
    from scipy.spatial import cKDTree

    def factors(transport):
        q = torch.as_tensor(np.asarray(transport["q"]), dtype=torch.float32, device=device)
        r = torch.as_tensor(np.asarray(transport["r"]), dtype=torch.float32, device=device)
        g = torch.as_tensor(
            np.asarray(transport["g"]), dtype=torch.float32, device=device
        ).reshape(-1).clamp_min(1e-12)
        return q, r, g

    def matched_domains(result_key, expected_size):
        raw_labels = np.asarray(domain_results[result_key])
        if len(raw_labels) != expected_size:
            raise ValueError(
                f"{result_key} has {len(raw_labels)} labels but the slice has "
                f"{expected_size} spots."
            )
        mapping = domain_results["color_mapping"][result_key]
        return np.asarray([mapping[int(label)] for label in raw_labels], dtype=str)

    def crop_mask(coords, box):
        return (
            (coords[:, 0] >= box[0]) & (coords[:, 0] <= box[1])
            & (coords[:, 1] >= box[2]) & (coords[:, 1] <= box[3])
        )

    def square_box(coords, indices, minimum_size):
        points = coords[np.asarray(indices, dtype=int)]
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        size = max(
            float(minimum_size),
            float(np.ptp(points[:, 0])) * 1.25,
            float(np.ptp(points[:, 1])) * 1.25,
        )
        return (
            center[0] - size / 2, center[0] + size / 2,
            center[1] - size / 2, center[1] + size / 2,
        )

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if boundary_domains is not None and len(boundary_domains) != 2:
        raise ValueError("boundary_domains must contain exactly two matched domain names.")

    source_adata = adata_list[source_slice]
    target_adata = adata_list[target_slice]
    if coordinate_key not in source_adata.obsm or coordinate_key not in target_adata.obsm:
        raise KeyError(f"Both slices must contain obsm[{coordinate_key!r}].")
    source_coords = np.asarray(source_adata.obsm[coordinate_key])[:, :2]
    target_coords = np.asarray(target_adata.obsm[coordinate_key])[:, :2]
    source_domains = matched_domains(source_result_key, source_adata.n_obs)
    target_domains = matched_domains(target_result_key, target_adata.n_obs)

    all_tree = cKDTree(target_coords)
    neighbor_k = min(7, target_adata.n_obs)
    neighbor_distances, neighbor_indices = all_tree.query(target_coords, k=neighbor_k)
    nearest_distances = neighbor_distances[:, 1]
    spot_spacing = float(np.median(nearest_distances))
    boundary_edges = {}
    ignored_domains = {"nan", "NaN", "None", ""}
    for left_idx in range(target_adata.n_obs):
        for right_idx in np.atleast_1d(neighbor_indices[left_idx])[1:]:
            right_idx = int(right_idx)
            if left_idx >= right_idx:
                continue
            left_domain = str(target_domains[left_idx])
            right_domain = str(target_domains[right_idx])
            if left_domain == right_domain or left_domain in ignored_domains or right_domain in ignored_domains:
                continue
            pair = tuple(sorted((left_domain, right_domain)))
            boundary_edges.setdefault(pair, []).append((left_idx, right_idx))
    if not boundary_edges:
        raise ValueError("No adjacent matched spatial-domain boundary was found in the target slice.")
    ranked_boundaries = sorted(
        boundary_edges.items(), key=lambda item: len(item[1]), reverse=True
    )
    if boundary_domains is None:
        selected_pair, selected_edges = ranked_boundaries[0]
        domain_a, domain_b = selected_pair
        print(
            f"Automatically selected spatial-domain boundary: {domain_a} vs {domain_b} "
            f"({len(selected_edges)} KNN cross-domain edges)."
        )
    else:
        requested_pair = tuple(sorted(map(str, boundary_domains)))
        if requested_pair not in boundary_edges or len(boundary_edges[requested_pair]) < 3:
            available = ", ".join(
                f"{left}–{right}:{len(edges)}"
                for (left, right), edges in ranked_boundaries[:8]
            )
            raise ValueError(
                f"{requested_pair[0]} and {requested_pair[1]} do not form a stable direct "
                f"boundary in the target domains. Available boundaries: {available}"
            )
        domain_a, domain_b = requested_pair
        selected_edges = boundary_edges[requested_pair]

    if roi_size is None:
        tissue_span = min(float(np.ptp(target_coords[:, 0])), float(np.ptp(target_coords[:, 1])))
        roi_size = max(spot_spacing * 12, tissue_span * 0.22)
    edge_midpoints = np.asarray([
        (target_coords[left_idx] + target_coords[right_idx]) / 2
        for left_idx, right_idx in selected_edges
    ])
    midpoint_tree = cKDTree(edge_midpoints)
    local_edge_counts = np.asarray([
        len(midpoint_tree.query_ball_point(midpoint, r=roi_size / 2))
        for midpoint in edge_midpoints
    ])
    boundary_center = edge_midpoints[int(np.argmax(local_edge_counts))]
    target_box = (
        boundary_center[0] - roi_size / 2,
        boundary_center[0] + roi_size / 2,
        boundary_center[1] - roi_size / 2,
        boundary_center[1] + roi_size / 2,
    )

    edge_in_roi = crop_mask(edge_midpoints, target_box)
    roi_edges = [edge for edge, keep_edge in zip(selected_edges, edge_in_roi) if keep_edge]
    candidates_a, candidates_b = [], []
    for left_idx, right_idx in roi_edges:
        if target_domains[left_idx] == domain_a:
            candidates_a.append(left_idx)
            candidates_b.append(right_idx)
        else:
            candidates_a.append(right_idx)
            candidates_b.append(left_idx)
    candidates_a = np.asarray(sorted(set(candidates_a)), dtype=int)
    candidates_b = np.asarray(sorted(set(candidates_b)), dtype=int)
    distances_to_center_a = np.linalg.norm(target_coords[candidates_a] - boundary_center, axis=1)
    distances_to_center_b = np.linalg.norm(target_coords[candidates_b] - boundary_center, axis=1)
    per_domain = max(1, roi_k // 2)
    selected_a = candidates_a[np.argsort(distances_to_center_a)[:per_domain]]
    selected_b = candidates_b[np.argsort(distances_to_center_b)[:per_domain]]
    target_indices = np.concatenate([selected_a, selected_b])[:roi_k].astype(int)

    if isinstance(low_rank_cross, dict):
        q_cross, r_cross, g_cross = factors(low_rank_cross)
        if q_cross.shape[0] == target_adata.n_obs and r_cross.shape[0] == source_adata.n_obs:
            target_factor, source_factor = q_cross, r_cross
        elif r_cross.shape[0] == target_adata.n_obs and q_cross.shape[0] == source_adata.n_obs:
            target_factor, source_factor = r_cross, q_cross
        else:
            raise ValueError(
                "Low-rank OT does not match source/target spot counts: "
                f"q={tuple(q_cross.shape)}, r={tuple(r_cross.shape)}, "
                f"source={source_adata.n_obs}, target={target_adata.n_obs}."
            )

        def target_to_source_probabilities(target_idx):
            values = (target_factor[target_idx] / g_cross) @ source_factor.T
            values = values.clamp_min(0)
            return values / values.sum().clamp_min(1e-12)
    else:
        dense_cross = torch.as_tensor(
            np.asarray(low_rank_cross), dtype=torch.float32, device=device
        ).squeeze()
        if dense_cross.ndim != 2:
            raise ValueError(f"Dense OT must be two-dimensional, got {tuple(dense_cross.shape)}.")
        if dense_cross.shape == (target_adata.n_obs, source_adata.n_obs):
            target_source_transport = dense_cross
        elif dense_cross.shape == (source_adata.n_obs, target_adata.n_obs):
            target_source_transport = dense_cross.T
        else:
            raise ValueError(
                "Dense OT does not match source/target spot counts: "
                f"transport={tuple(dense_cross.shape)}, source={source_adata.n_obs}, "
                f"target={target_adata.n_obs}."
            )

        def target_to_source_probabilities(target_idx):
            values = target_source_transport[target_idx].clamp_min(0)
            return values / values.sum().clamp_min(1e-12)

    paths = []
    used_source = set()
    with torch.no_grad():
        for target_idx in target_indices:
            probabilities = target_to_source_probabilities(target_idx)
            top_sources = torch.topk(
                probabilities, k=min(10, probabilities.numel())
            ).indices.tolist()
            source_idx = next(
                (index for index in top_sources if index not in used_source), top_sources[0]
            )
            used_source.add(source_idx)
            paths.append({
                "source_idx": int(source_idx),
                "target_idx": int(target_idx),
                "source_spot": str(source_adata.obs_names[source_idx]),
                "target_spot": str(target_adata.obs_names[target_idx]),
                "source_domain": str(source_domains[source_idx]),
                "target_domain": str(target_domains[target_idx]),
                "ot_weight": float(probabilities[source_idx].item()),
                "source_x": float(source_coords[source_idx, 0]),
                "source_y": float(source_coords[source_idx, 1]),
                "target_x": float(target_coords[target_idx, 0]),
                "target_y": float(target_coords[target_idx, 1]),
            })
    path_df = pd.DataFrame(paths)
    source_indices = path_df["source_idx"].to_numpy(dtype=int)
    source_box = square_box(source_coords, source_indices, roi_size)

    palette = {
        "ACB": "#9C9BE9", "CP_lesion": "#87CEEB", "CP_intact": "#1F77B4",
        "CTX": "#088C00", "LSX": "#ED746A", "MSC": "#D92B03",
        "OT": "#CD3278", "VL": "#808080", "aco": "#F4A63A",
        "cc": "#FF7F0E", "nan": "#DCDCDC",
    }
    all_domains = list(dict.fromkeys(list(source_domains) + list(target_domains)))
    extra_domains = [domain for domain in all_domains if domain not in palette]
    for domain, color in zip(extra_domains, plt.cm.tab20(np.linspace(0, 1, max(1, len(extra_domains))))):
        palette[domain] = color

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    full_source, full_target = axes[0]
    zoom_source, zoom_target = axes[1]
    for axis, coords, domains, title in (
        (full_source, source_coords, source_domains, "Source: spatial domains"),
        (full_target, target_coords, target_domains, "Target: spatial domains"),
    ):
        axis.scatter(
            coords[:, 0], coords[:, 1], c=[palette[value] for value in domains],
            s=point_size, linewidths=0, rasterized=True,
        )
        axis.set_title(title)
        axis.set_aspect("equal")
        axis.invert_yaxis()
        axis.set_xticks([])
        axis.set_yticks([])
    for axis, box in ((full_source, source_box), (full_target, target_box)):
        axis.add_patch(Rectangle(
            (box[0], box[2]), box[1] - box[0], box[3] - box[2],
            facecolor="none", edgecolor="#E64B35", linewidth=2,
        ))

    source_mask = crop_mask(source_coords, source_box)
    target_mask = crop_mask(target_coords, target_box)
    zoom_source.scatter(
        source_coords[source_mask, 0], source_coords[source_mask, 1],
        c=[palette[value] for value in source_domains[source_mask]],
        s=point_size * 2, linewidths=0, rasterized=True,
    )
    zoom_target.scatter(
        target_coords[target_mask, 0], target_coords[target_mask, 1],
        c=[
            palette[value] if value in {domain_a, domain_b} else "#D9D9D9"
            for value in target_domains[target_mask]
        ],
        s=point_size * 2, linewidths=0, rasterized=True,
    )
    zoom_source.set_title("Mapped source region")
    zoom_target.set_title(f"Target boundary: {domain_a} vs {domain_b}")
    weights = path_df["ot_weight"].to_numpy(dtype=float)
    weight_min, weight_max = float(weights.min()), float(weights.max())
    for _, row in path_df.iterrows():
        source_point = source_coords[int(row["source_idx"])]
        target_point = target_coords[int(row["target_idx"])]
        scaled = (float(row["ot_weight"]) - weight_min) / (weight_max - weight_min + 1e-12)
        zoom_source.scatter(*source_point, s=100, facecolors="none", edgecolors=line_color, linewidths=1.7, zorder=6)
        zoom_target.scatter(*target_point, s=100, facecolors="none", edgecolors=line_color, linewidths=1.7, zorder=6)
        fig.add_artist(ConnectionPatch(
            xyA=source_point, xyB=target_point, coordsA="data", coordsB="data",
            axesA=zoom_source, axesB=zoom_target, arrowstyle="->",
            linewidth=0.8 + 2.2 * scaled, color=line_color, alpha=0.75,
            clip_on=False, zorder=5,
        ))
    for axis, box in ((zoom_source, source_box), (zoom_target, target_box)):
        axis.set_xlim(box[0], box[1])
        axis.set_ylim(box[3], box[2])
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])

    legend_domains = [domain for domain in palette if domain in set(all_domains)]
    handles = [
        Line2D([0], [0], marker="o", linestyle="", color=palette[domain], label=domain)
        for domain in legend_domains
    ]
    fig.legend(handles=handles, title="Matched spatial domain", loc="center right", frameon=False)
    fig.suptitle(
        f"OT trace at the {domain_a}–{domain_b} spatial-domain boundary",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 0.86, 0.96))
    save_base = os.path.splitext(save_path)[0]
    if os.path.dirname(save_base):
        os.makedirs(os.path.dirname(save_base), exist_ok=True)
    fig.savefig(save_base + ".pdf", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(save_base + ".png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    path_df.to_csv(save_base + ".csv", index=False)
    print(
        f"Domain-boundary OT trace: {len(path_df)} paths; target ROI={target_box}; "
        f"saved to {save_base}.pdf"
    )
    return path_df


def plot_spatial_domain_expression_ot_trace(
    adata_list,
    domain_results,
    source_expression,
    target_expression,
    low_rank_cross,
    low_rank_source,
    gene_name,
    source_he_path,
    target_he_path,
    save_path,
    source_slice=0,
    target_slice=1,
    source_result_key="after_slice2",
    target_result_key="after_slice1",
    target_domain=None,
    boundary_domains=None,
    target_zoom_roi=None,
    roi_size=None,
    roi_k=10,
    coordinate_key="image_coor",
    annotation_key="Annotation",
    source_transport_reverse=False,
    full_spot_size=8,
    zoom_spot_size=35,
    device=None,
    transform_he=False,
    show_coordinates=True,
):
    """Plot expression-guided OT provenance using spatial-domain panels.

    Panel order follows ``plot_region_ot_trace`` but expression maps are replaced
    by matched spatial-domain maps: source domain, source H&E, target H&E,
    target matched domain and target ground-truth annotation. Gene expression is
    still used to choose the target spots within the selected domain boundary.
    """
    from matplotlib.lines import Line2D
    from scipy.spatial import cKDTree

    def to_numpy(values):
        if hasattr(values, "detach"):
            values = values.detach().cpu().numpy()
        elif hasattr(values, "toarray"):
            values = values.toarray()
        return np.asarray(values)

    def gene_index(var_names, name):
        names = pd.Index(var_names.astype(str))
        if name in names:
            return int(names.get_loc(name))
        matched = np.flatnonzero(names.str.upper() == str(name).strip().upper())
        if matched.size == 1:
            return int(matched[0])
        raise ValueError(f"{name!r} is not present in source var_names.")

    def matched_domains(result_key, expected_size):
        raw = np.asarray(domain_results[result_key])
        if len(raw) != expected_size:
            raise ValueError(f"{result_key} label count does not match its slice.")
        mapping = domain_results["color_mapping"][result_key]
        return np.asarray([mapping[int(label)] for label in raw], dtype=str)

    def crop_mask(coords, box):
        return (
            (coords[:, 0] >= box[0]) & (coords[:, 0] <= box[1])
            & (coords[:, 1] >= box[2]) & (coords[:, 1] <= box[3])
        )

    def covering_box(coords, indices, minimum_size):
        points = coords[np.asarray(indices, dtype=int)]
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        size = max(
            float(minimum_size),
            float(np.ptp(points[:, 0])) * 1.25,
            float(np.ptp(points[:, 1])) * 1.25,
        )
        return (
            center[0] - size / 2, center[0] + size / 2,
            center[1] - size / 2, center[1] + size / 2,
        )

    def transport_row(transport, row_idx, row_count, column_count, reverse=False):
        if isinstance(transport, dict):
            q = torch.as_tensor(to_numpy(transport["q"]), dtype=torch.float32, device=device)
            r = torch.as_tensor(to_numpy(transport["r"]), dtype=torch.float32, device=device)
            g = torch.as_tensor(
                to_numpy(transport["g"]), dtype=torch.float32, device=device
            ).reshape(-1).clamp_min(1e-12)
            if reverse:
                q, r = r, q
            if q.shape[0] == row_count and r.shape[0] == column_count:
                row_factor, column_factor = q, r
            elif r.shape[0] == row_count and q.shape[0] == column_count:
                row_factor, column_factor = r, q
            else:
                raise ValueError(
                    f"Low-rank OT factors do not match ({row_count}, {column_count}): "
                    f"q={tuple(q.shape)}, r={tuple(r.shape)}."
                )
            values = (row_factor[row_idx] / g) @ column_factor.T
        else:
            matrix = torch.as_tensor(
                to_numpy(transport), dtype=torch.float32, device=device
            ).squeeze()
            if matrix.ndim != 2:
                raise ValueError(f"Dense OT must be 2D, got {tuple(matrix.shape)}.")
            if reverse:
                matrix = matrix.T
            if matrix.shape == (row_count, column_count):
                values = matrix[row_idx]
            elif matrix.shape == (column_count, row_count):
                values = matrix.T[row_idx]
            else:
                raise ValueError(
                    f"Dense OT shape {tuple(matrix.shape)} does not match "
                    f"({row_count}, {column_count})."
                )
        values = values.clamp_min(0)
        return values / values.sum().clamp_min(1e-12)

    def boundary_roi(coords, domains, requested_domains, requested_roi, requested_size):
        tree = cKDTree(coords)
        neighbor_k = min(7, len(coords))
        distances, neighbors = tree.query(coords, k=neighbor_k)
        spacing = float(np.median(distances[:, 1]))
        edges = {}
        ignored = {"nan", "NaN", "None", ""}
        for left_idx in range(len(coords)):
            for right_idx in np.atleast_1d(neighbors[left_idx])[1:]:
                right_idx = int(right_idx)
                if left_idx >= right_idx:
                    continue
                left_domain, right_domain = str(domains[left_idx]), str(domains[right_idx])
                if left_domain == right_domain or left_domain in ignored or right_domain in ignored:
                    continue
                pair = tuple(sorted((left_domain, right_domain)))
                edges.setdefault(pair, []).append((left_idx, right_idx))
        if not edges:
            raise ValueError("No adjacent domain boundary was found.")
        ranked = sorted(edges.items(), key=lambda item: len(item[1]), reverse=True)
        if requested_domains is None:
            pair, pair_edges = ranked[0]
        else:
            pair = tuple(sorted(map(str, requested_domains)))
            if pair not in edges or len(edges[pair]) < 3:
                available = ", ".join(
                    f"{a}–{b}:{len(pair_edges)}" for (a, b), pair_edges in ranked[:8]
                )
                raise ValueError(f"{pair} is not a stable boundary. Available: {available}")
            pair_edges = edges[pair]
        if requested_size is None:
            span = min(float(np.ptp(coords[:, 0])), float(np.ptp(coords[:, 1])))
            requested_size = max(spacing * 12, span * 0.22)
        midpoints = np.asarray([(coords[i] + coords[j]) / 2 for i, j in pair_edges])
        if requested_roi is None:
            midpoint_tree = cKDTree(midpoints)
            counts = np.asarray([
                len(midpoint_tree.query_ball_point(midpoint, r=requested_size / 2))
                for midpoint in midpoints
            ])
            center = midpoints[int(np.argmax(counts))]
            requested_roi = (
                center[0] - requested_size / 2, center[0] + requested_size / 2,
                center[1] - requested_size / 2, center[1] + requested_size / 2,
            )
        edge_mask = crop_mask(midpoints, requested_roi)
        roi_edges = [edge for edge, keep in zip(pair_edges, edge_mask) if keep]
        boundary_indices = np.unique(np.asarray(roi_edges, dtype=int).ravel())
        return pair, requested_roi, boundary_indices

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    source_adata, target_adata = adata_list[source_slice], adata_list[target_slice]
    source_coords = np.asarray(source_adata.obsm[coordinate_key])[:, :2]
    target_coords = np.asarray(target_adata.obsm[coordinate_key])[:, :2]
    if show_coordinates:
        print(
            f"Target coordinate range ({coordinate_key}): "
            f"x=({target_coords[:, 0].min():.2f}, {target_coords[:, 0].max():.2f}), "
            f"y=({target_coords[:, 1].min():.2f}, {target_coords[:, 1].max():.2f})"
        )

    source_domains = matched_domains(source_result_key, source_adata.n_obs)
    target_domains = matched_domains(target_result_key, target_adata.n_obs)
    source_annotation = (
        source_adata.obs[annotation_key].astype(str).to_numpy()
        if annotation_key in source_adata.obs else source_domains.copy()
    )
    target_annotation = (
        target_adata.obs[annotation_key].astype(str).to_numpy()
        if annotation_key in target_adata.obs else target_domains.copy()
    )

    source_expression = to_numpy(source_expression)
    target_expression = to_numpy(target_expression)
    feature_idx = gene_index(source_adata.var_names, gene_name)
    source_gene = source_expression[:, feature_idx].ravel()
    target_gene = target_expression[:, feature_idx].ravel()
    if len(source_gene) != source_adata.n_obs or len(target_gene) != target_adata.n_obs:
        raise ValueError("Expression rows do not match source/target spot counts.")

    if target_domain is not None:
        domain_indices = np.flatnonzero(target_domains == str(target_domain))
        if domain_indices.size == 0:
            raise ValueError(
                f"Target domain {target_domain!r} is absent. "
                f"Present={sorted(set(target_domains))}"
            )
        if roi_size is None:
            tree = cKDTree(target_coords)
            spacing = float(np.median(tree.query(target_coords, k=2)[0][:, 1]))
            tissue_span = min(
                float(np.ptp(target_coords[:, 0])), float(np.ptp(target_coords[:, 1]))
            )
            roi_size = max(spacing * 12, tissue_span * 0.22)
        if target_zoom_roi is None:
            domain_tree = cKDTree(target_coords)
            local_neighbors = domain_tree.query(
                target_coords[domain_indices], k=min(7, target_adata.n_obs)
            )[1]
            same_domain_fraction = np.mean(
                target_domains[local_neighbors] == str(target_domain), axis=1
            )
            interior_indices = domain_indices[same_domain_fraction >= 0.7]
            anchor_candidates = (
                interior_indices if interior_indices.size else domain_indices
            )
            anchor_idx = int(
                anchor_candidates[np.argmax(target_gene[anchor_candidates])]
            )
            center = target_coords[anchor_idx]
            target_box = (
                center[0] - roi_size / 2, center[0] + roi_size / 2,
                center[1] - roi_size / 2, center[1] + roi_size / 2,
            )
        else:
            target_box = target_zoom_roi
        candidate_indices = domain_indices[crop_mask(target_coords[domain_indices], target_box)]
        if candidate_indices.size == 0:
            raise ValueError(f"The selected ROI contains no {target_domain} spots.")
        selected_region_title = f"{target_domain} domain"
    else:
        selected_boundary, target_box, candidate_indices = boundary_roi(
            target_coords, target_domains, boundary_domains, target_zoom_roi, roi_size
        )
        candidate_indices = candidate_indices[
            crop_mask(target_coords[candidate_indices], target_box)
        ]
        if candidate_indices.size == 0:
            raise ValueError("The selected boundary ROI contains no boundary spots.")
        selected_region_title = (
            f"{selected_boundary[0]}–{selected_boundary[1]} boundary"
        )
    expression_order = np.argsort(target_gene[candidate_indices])[::-1]
    target_indices = candidate_indices[
        expression_order[: min(roi_k, len(candidate_indices))]
    ]

    paths, used_middle, used_source = [], set(), set()
    with torch.no_grad():
        for target_idx in target_indices:
            target_middle = transport_row(
                low_rank_cross, int(target_idx), target_adata.n_obs, source_adata.n_obs
            )
            middle_candidates = torch.topk(
                target_middle, k=min(10, target_middle.numel())
            ).indices.tolist()
            middle_idx = next(
                (index for index in middle_candidates if index not in used_middle),
                middle_candidates[0],
            )
            used_middle.add(middle_idx)
            middle_source = transport_row(
                low_rank_source, int(middle_idx), source_adata.n_obs,
                source_adata.n_obs, reverse=source_transport_reverse,
            )
            source_candidates = torch.topk(
                middle_source, k=min(10, middle_source.numel())
            ).indices.tolist()
            source_idx = next(
                (index for index in source_candidates if index not in used_source),
                source_candidates[0],
            )
            used_source.add(source_idx)
            paths.append({
                "source_idx": int(source_idx), "middle_idx": int(middle_idx),
                "target_idx": int(target_idx),
                "source_spot": str(source_adata.obs_names[source_idx]),
                "middle_spot": str(source_adata.obs_names[middle_idx]),
                "target_spot": str(target_adata.obs_names[target_idx]),
                "source_domain": str(source_domains[source_idx]),
                "source_annotation": str(source_annotation[source_idx]),
                "middle_domain": str(source_domains[middle_idx]),
                "target_domain": str(target_domains[target_idx]),
                "target_annotation": str(target_annotation[target_idx]),
                "cross_ot_weight": float(target_middle[middle_idx].item()),
                "source_ot_weight": float(middle_source[source_idx].item()),
                "path_weight": float(
                    target_middle[middle_idx].item() * middle_source[source_idx].item()
                ),
                "source_expression": float(source_gene[source_idx]),
                "target_predicted_expression": float(target_gene[target_idx]),
                "feature": str(gene_name),
            })
    path_df = pd.DataFrame(paths)
    source_indices = path_df["source_idx"].to_numpy(dtype=int)
    middle_indices = path_df["middle_idx"].to_numpy(dtype=int)
    target_indices = path_df["target_idx"].to_numpy(dtype=int)
    target_size = max(target_box[1] - target_box[0], target_box[3] - target_box[2])
    source_box = covering_box(source_coords, source_indices, target_size)
    middle_box = covering_box(source_coords, middle_indices, target_size)

    source_he = tiff.imread(source_he_path) if source_he_path.lower().endswith((".tif", ".tiff")) else plt.imread(source_he_path)
    target_he = tiff.imread(target_he_path) if target_he_path.lower().endswith((".tif", ".tiff")) else plt.imread(target_he_path)
    if transform_he:
        source_he = np.flipud(np.rot90(source_he, k=1))
        target_he = np.flipud(np.rot90(target_he, k=1))

    palette = {
        "ACB": "#9C9BE9", "CP_lesion": "#87CEEB", "CP_intact": "#1F77B4",
        "CTX": "#088C00", "LSX": "#ED746A", "MSC": "#D92B03",
        "OT": "#CD3278", "VL": "#808080", "aco": "#F4A63A",
        "cc": "#FF7F0E", "nan": "#DCDCDC",
    }
    present_domains = list(dict.fromkeys(
        list(source_annotation) + list(source_domains)
        + list(target_domains) + list(target_annotation)
    ))
    extras = [value for value in present_domains if value not in palette]
    for value, color in zip(extras, plt.cm.tab20(np.linspace(0, 1, max(1, len(extras))))):
        palette[value] = color

    boxes = [source_box, middle_box, target_box, target_box, target_box]
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    fig, axes = plt.subplots(
        2, 5, figsize=(21, 8.5), gridspec_kw={"height_ratios": [0.52, 1.0]}
    )
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.035, right=0.88, top=0.91, bottom=0.04, wspace=0.08, hspace=0.08)
    full_axes, zoom_axes = axes[0], axes[1]

    full_axes[0].scatter(source_coords[:, 0], source_coords[:, 1], c=[palette[x] for x in source_annotation], s=full_spot_size, linewidths=0, rasterized=False)
    full_axes[1].imshow(source_he, origin="upper", rasterized=True)
    full_axes[2].imshow(target_he, origin="upper", rasterized=True)
    full_axes[3].scatter(target_coords[:, 0], target_coords[:, 1], c=[palette[x] for x in target_domains], s=full_spot_size, linewidths=0, rasterized=False)
    full_axes[4].scatter(target_coords[:, 0], target_coords[:, 1], c=[palette[x] for x in target_annotation], s=full_spot_size, linewidths=0, rasterized=False)
    titles = [
        "Source: annotation (ground truth)", "Source H&E", "Target H&E",
        "Target: matched spatial domains", "Target: annotation (ground truth)",
    ]
    full_coords = [source_coords, source_coords, target_coords, target_coords, target_coords]
    for axis, title, coords, box in zip(full_axes, titles, full_coords, boxes):
        axis.set_title(title, fontsize=11)
        pad_x, pad_y = 0.02 * np.ptp(coords[:, 0]), 0.02 * np.ptp(coords[:, 1])
        axis.set_xlim(coords[:, 0].min() - pad_x, coords[:, 0].max() + pad_x)
        axis.set_ylim(coords[:, 1].max() + pad_y, coords[:, 1].min() - pad_y)
        axis.set_aspect("equal")
        if show_coordinates:
            axis.set_xlabel("Spatial1", fontsize=8)
            axis.set_ylabel("Spatial2", fontsize=8)
            axis.tick_params(labelsize=7)
        else:
            axis.axis("off")
        axis.add_patch(Rectangle(
            (box[0], box[2]), box[1] - box[0], box[3] - box[2],
            facecolor="none", edgecolor="#E64B35", linewidth=1.8, zorder=12,
        ))

    source_mask, middle_mask = crop_mask(source_coords, source_box), crop_mask(source_coords, middle_box)
    target_mask = crop_mask(target_coords, target_box)
    zoom_axes[0].scatter(source_coords[source_mask, 0], source_coords[source_mask, 1], c=[palette[x] for x in source_annotation[source_mask]], s=zoom_spot_size, linewidths=0, rasterized=False)
    zoom_axes[1].imshow(source_he, origin="upper", rasterized=True)
    zoom_axes[2].imshow(target_he, origin="upper", rasterized=True)
    zoom_axes[3].scatter(target_coords[target_mask, 0], target_coords[target_mask, 1], c=[palette[x] for x in target_domains[target_mask]], s=zoom_spot_size, linewidths=0, rasterized=False)
    zoom_axes[4].scatter(target_coords[target_mask, 0], target_coords[target_mask, 1], c=[palette[x] for x in target_annotation[target_mask]], s=zoom_spot_size, linewidths=0, rasterized=False)
    for axis, box in zip(zoom_axes, boxes):
        axis.set_xlim(box[0], box[1])
        axis.set_ylim(box[3], box[2])
        axis.set_aspect("equal")
        if show_coordinates:
            axis.set_xlabel("Spatial1", fontsize=8)
            axis.set_ylabel("Spatial2", fontsize=8)
            axis.tick_params(labelsize=7)
        else:
            axis.axis("off")

    path_colors = ["#E69F00", "#00A6D6", "#009E73", "#CC79A7", "#0072B2"]
    ring_size = zoom_spot_size + 45
    for path_number, row in path_df.iterrows():
        source_idx, middle_idx, target_idx = int(row.source_idx), int(row.middle_idx), int(row.target_idx)
        points = [
            source_coords[source_idx], source_coords[middle_idx], target_coords[target_idx],
            target_coords[target_idx], target_coords[target_idx],
        ]
        color = path_colors[path_number % len(path_colors)]
        for axis, point in zip(zoom_axes, points):
            axis.scatter(*point, s=ring_size, facecolors="none", edgecolors="#E64B35", linewidths=1.4, zorder=10)
        for axis_a, axis_b, point_a, point_b in (
            (zoom_axes[0], zoom_axes[1], points[0], points[1]),
            (zoom_axes[1], zoom_axes[2], points[1], points[2]),
            (zoom_axes[2], zoom_axes[3], points[2], points[3]),
        ):
            fig.add_artist(ConnectionPatch(
                xyA=point_a, xyB=point_b, coordsA="data", coordsB="data",
                axesA=axis_a, axesB=axis_b, arrowstyle="-", linestyle=(0, (4, 2)),
                linewidth=1.6, color=color, alpha=0.95, clip_on=False, zorder=8,
            ))

    legend_values = [value for value in palette if value in set(present_domains)]
    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="", color=palette[value], label=value)
        for value in legend_values
    ]
    fig.legend(legend_handles, legend_values, title="Spatial domain", loc="center right", frameon=False)
    fig.text(0.014, 0.72, "Full view", rotation=90, va="center", ha="center", fontsize=11)
    fig.text(0.014, 0.31, "Enlarged region", rotation=90, va="center", ha="center", fontsize=11)
    fig.suptitle(
        f"Expression-guided OT trace for {gene_name} in the {selected_region_title}",
        fontsize=14, y=0.975,
    )
    save_base = os.path.splitext(save_path)[0]
    if os.path.dirname(save_base):
        os.makedirs(os.path.dirname(save_base), exist_ok=True)
    fig.savefig(save_base + ".pdf", dpi=300, bbox_inches="tight", facecolor="white")
    # plt.close(fig)
    plt.show()
    path_df.to_csv(save_base + ".csv", index=False)
    print(
        f"Expression-guided domain OT trace: feature={gene_name}, "
        f"region={selected_region_title}, paths={len(path_df)}"
    )
    return path_df


def plot_aligned_domain_ot_trace(
    adata_list,
    domain_result,
    cross_ot,
    source_ot,
    source_he_path,
    target_he_path,
    save_path,
    source_slice=0,
    target_slice=1,
    source_domain_key="expanded_slice1",
    target_domain_key="expanded_slice2",
    target_domain=None,
    target_zoom_roi=None,
    roi_size=None,
    roi_k=12,
    top_candidates=50,
    coordinate_key="image_coor",
    cross_ot_reverse=True,
    source_ot_reverse=False,
    transform_he=False,
    show_coordinates=False,
    line_color="#6A6A6A",
    line_alpha=0.38,
    line_width=0.55,
    line_style="-",
    show_path_rings=False,
):
    """Draw a simple dense-OT trace using aligned spatial-domain labels."""
    from matplotlib.lines import Line2D

    def as_numpy(values):
        if hasattr(values, "detach"):
            values = values.detach().cpu().numpy()
        return np.asarray(values)

    def orient_ot(values, n_rows, n_columns, reverse=False):
        matrix = as_numpy(values).squeeze()
        if matrix.ndim != 2:
            raise ValueError(f"OT matrix must be 2D, got {matrix.shape}.")
        if reverse:
            matrix = matrix.T
        if matrix.shape == (n_rows, n_columns):
            return matrix
        if matrix.shape == (n_columns, n_rows):
            return matrix.T
        raise ValueError(
            f"OT shape {matrix.shape} does not match ({n_rows}, {n_columns})."
        )

    def crop_mask(coords, box):
        return (
            (coords[:, 0] >= box[0]) & (coords[:, 0] <= box[1])
            & (coords[:, 1] >= box[2]) & (coords[:, 1] <= box[3])
        )

    def covering_box(coords, indices, minimum_size):
        points = coords[np.asarray(indices, dtype=int)]
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        size = max(
            float(minimum_size),
            1.2 * float(np.ptp(points[:, 0])),
            1.2 * float(np.ptp(points[:, 1])),
        )
        return (
            center[0] - size / 2, center[0] + size / 2,
            center[1] - size / 2, center[1] + size / 2,
        )

    source_adata = adata_list[source_slice]
    target_adata = adata_list[target_slice]
    source_coords = np.asarray(source_adata.obsm[coordinate_key])[:, :2]
    target_coords = np.asarray(target_adata.obsm[coordinate_key])[:, :2]
    source_domains = np.asarray(domain_result[source_domain_key], dtype=int)
    target_domains = np.asarray(domain_result[target_domain_key], dtype=int)
    if len(source_domains) != source_adata.n_obs or len(target_domains) != target_adata.n_obs:
        raise ValueError("Domain label counts do not match source/target spot counts.")

    cross_matrix = orient_ot(
        cross_ot, target_adata.n_obs, source_adata.n_obs,
        reverse=cross_ot_reverse,
    )
    source_matrix = orient_ot(
        source_ot, source_adata.n_obs, source_adata.n_obs,
        reverse=source_ot_reverse,
    )

    use_all_domains = target_domain is None or str(target_domain).lower() == "all"
    if use_all_domains:
        selected_domain_values = np.unique(target_domains)
        domain_indices = np.arange(target_adata.n_obs)
    else:
        target_domain = int(target_domain)
        selected_domain_values = np.array([target_domain], dtype=int)
        domain_indices = np.flatnonzero(target_domains == target_domain)
        if domain_indices.size == 0:
            raise ValueError(
                f"Target domain {target_domain} is absent; present={np.unique(target_domains).tolist()}."
            )

    if target_zoom_roi is None and use_all_domains:
        target_zoom_roi = (
            float(target_coords[:, 0].min()), float(target_coords[:, 0].max()),
            float(target_coords[:, 1].min()), float(target_coords[:, 1].max()),
        )
    elif target_zoom_roi is None:
        domain_center = np.median(target_coords[domain_indices], axis=0)
        if roi_size is None:
            tissue_span = min(np.ptp(target_coords[:, 0]), np.ptp(target_coords[:, 1]))
            roi_size = 0.28 * float(tissue_span)
        target_zoom_roi = (
            domain_center[0] - roi_size / 2, domain_center[0] + roi_size / 2,
            domain_center[1] - roi_size / 2, domain_center[1] + roi_size / 2,
        )
    target_box = tuple(target_zoom_roi)
    candidates = domain_indices[crop_mask(target_coords[domain_indices], target_box)]
    if candidates.size == 0:
        raise ValueError("The target ROI contains no spots from the selected domain.")
    if use_all_domains:
        selected_parts = []
        for domain_value in selected_domain_values:
            domain_candidates = candidates[target_domains[candidates] == domain_value]
            if domain_candidates.size == 0:
                continue
            if roi_k is None:
                selected_parts.append(domain_candidates)
            else:
                domain_center = np.median(target_coords[domain_candidates], axis=0)
                order = np.argsort(
                    np.linalg.norm(target_coords[domain_candidates] - domain_center, axis=1)
                )
                selected_parts.append(domain_candidates[order[:min(int(roi_k), len(domain_candidates))]])
        selected_targets = np.concatenate(selected_parts)
    else:
        center = np.array([
            (target_box[0] + target_box[1]) / 2,
            (target_box[2] + target_box[3]) / 2,
        ])
        order = np.argsort(np.linalg.norm(target_coords[candidates] - center, axis=1))
        selected_targets = candidates if roi_k is None else candidates[order[:min(int(roi_k), len(candidates))]]

    paths, used_middle, used_source = [], set(), set()
    for target_idx in selected_targets:
        target_weights = np.clip(cross_matrix[target_idx], 0, None)
        middle_candidates = np.argsort(target_weights)[::-1][:top_candidates]
        middle_idx = next(
            (int(index) for index in middle_candidates if int(index) not in used_middle),
            int(middle_candidates[0]),
        )
        used_middle.add(middle_idx)
        source_weights = np.clip(source_matrix[middle_idx], 0, None)
        source_candidates = np.argsort(source_weights)[::-1][:top_candidates]
        source_idx = next(
            (int(index) for index in source_candidates if int(index) not in used_source),
            int(source_candidates[0]),
        )
        used_source.add(source_idx)
        paths.append({
            "source_idx": source_idx,
            "middle_idx": middle_idx,
            "target_idx": int(target_idx),
            "source_spot": str(source_adata.obs_names[source_idx]),
            "target_spot": str(target_adata.obs_names[target_idx]),
            "source_domain": int(source_domains[source_idx]),
            "target_domain": int(target_domains[target_idx]),
            "cross_ot_weight": float(target_weights[middle_idx]),
            "source_ot_weight": float(source_weights[source_idx]),
        })
    path_df = pd.DataFrame(paths)

    target_size = max(target_box[1] - target_box[0], target_box[3] - target_box[2])
    source_box = covering_box(source_coords, path_df["source_idx"], target_size)
    middle_box = covering_box(source_coords, path_df["middle_idx"], target_size)
    boxes = [source_box, middle_box, target_box, target_box]

    source_he = tiff.imread(source_he_path) if source_he_path.lower().endswith((".tif", ".tiff")) else plt.imread(source_he_path)
    target_he = tiff.imread(target_he_path) if target_he_path.lower().endswith((".tif", ".tiff")) else plt.imread(target_he_path)
    if transform_he:
        source_he = np.flipud(np.rot90(source_he))
        target_he = np.flipud(np.rot90(target_he))

    n_domains = int(max(source_domains.max(), target_domains.max()) + 1)
    cmap = plt.get_cmap("tab20", n_domains)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), gridspec_kw={"height_ratios": [0.52, 1.0]})
    fig.subplots_adjust(left=0.04, right=0.91, top=0.91, bottom=0.05, wspace=0.08, hspace=0.08)
    full_axes, zoom_axes = axes[0], axes[1]

    full_axes[0].scatter(source_coords[:, 0], source_coords[:, 1], c=source_domains, cmap=cmap, vmin=-0.5, vmax=n_domains - 0.5, s=12, linewidths=0)
    full_axes[1].imshow(source_he, origin="upper", rasterized=True)
    full_axes[2].imshow(target_he, origin="upper", rasterized=True)
    full_axes[3].scatter(target_coords[:, 0], target_coords[:, 1], c=target_domains, cmap=cmap, vmin=-0.5, vmax=n_domains - 0.5, s=12, linewidths=0)
    titles = ["Source: aligned spatial domains", "Source H&E", "Target H&E", "Target: aligned spatial domains"]
    full_coords = [source_coords, source_coords, target_coords, target_coords]
    for axis, title, coords, box in zip(full_axes, titles, full_coords, boxes):
        axis.set_title(title, fontsize=11)
        axis.set_xlim(coords[:, 0].min(), coords[:, 0].max())
        axis.set_ylim(coords[:, 1].max(), coords[:, 1].min())
        axis.set_aspect("equal")
        axis.add_patch(Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2], fill=False, edgecolor="#E64B35", linewidth=1.8))
        if show_coordinates:
            axis.set_xlabel("Spatial1", fontsize=8)
            axis.set_ylabel("Spatial2", fontsize=8)
            axis.tick_params(labelsize=7)
        else:
            axis.axis("off")

    source_mask = crop_mask(source_coords, source_box)
    target_mask = crop_mask(target_coords, target_box)
    zoom_axes[0].scatter(source_coords[source_mask, 0], source_coords[source_mask, 1], c=source_domains[source_mask], cmap=cmap, vmin=-0.5, vmax=n_domains - 0.5, s=15, linewidths=0)
    zoom_axes[1].imshow(source_he, origin="upper", rasterized=True)
    zoom_axes[2].imshow(target_he, origin="upper", rasterized=True)
    zoom_axes[3].scatter(target_coords[target_mask, 0], target_coords[target_mask, 1], c=target_domains[target_mask], cmap=cmap, vmin=-0.5, vmax=n_domains - 0.5, s=15, linewidths=0)
    for axis, box in zip(zoom_axes, boxes):
        axis.set_xlim(box[0], box[1])
        axis.set_ylim(box[3], box[2])
        axis.set_aspect("equal")
        if show_coordinates:
            axis.set_xlabel("Spatial1", fontsize=8)
            axis.set_ylabel("Spatial2", fontsize=8)
            axis.tick_params(labelsize=7)
        else:
            axis.axis("off")

    for _, row in path_df.iterrows():
        points = [
            source_coords[int(row.source_idx)],
            source_coords[int(row.middle_idx)],
            target_coords[int(row.target_idx)],
            target_coords[int(row.target_idx)],
        ]
        color = line_color
        if show_path_rings:
            for axis, point in zip(zoom_axes, points):
                axis.scatter(*point, s=70, facecolors="none", edgecolors="#E64B35", linewidths=1.2, zorder=10)
        for axis_a, axis_b, point_a, point_b in zip(zoom_axes[:-1], zoom_axes[1:], points[:-1], points[1:]):
            fig.add_artist(ConnectionPatch(
                xyA=point_a, xyB=point_b, coordsA="data", coordsB="data",
                axesA=axis_a, axesB=axis_b, arrowstyle="-", linestyle=line_style,
                linewidth=line_width, color=color, alpha=line_alpha, clip_on=False, zorder=8,
            ))

    handles = [Line2D([0], [0], marker="o", linestyle="", color=cmap(index), label=str(index)) for index in range(n_domains)]
    fig.legend(handles=handles, title="Aligned domain", loc="center right", frameon=False)
    fig.text(0.015, 0.72, "Full view", rotation=90, va="center", fontsize=11)
    fig.text(0.015, 0.30, "Enlarged region", rotation=90, va="center", fontsize=11)
    selected_title = "all aligned target domains" if use_all_domains else f"aligned target domain {target_domain}"
    fig.suptitle(f"OT trace across {selected_title}", fontsize=14)
    plt.show()

    save_base = os.path.splitext(save_path)[0]
    if os.path.dirname(save_base):
        os.makedirs(os.path.dirname(save_base), exist_ok=True)
    fig.savefig(save_base + ".pdf", dpi=300, bbox_inches="tight", facecolor="white")
    # plt.close(fig)

    path_df.to_csv(save_base + ".csv", index=False)
    return path_df


def plot_cell_type_ot_trace(
    adata_list,
    low_rank_cross,
    low_rank_source,
    target_prediction_csv,
    source_he_path,
    target_he_path,
    save_path,
    target_cell_type="DCIS #1",
    source_cell_type_key="cell_type_harmonized",
    source_annotation_path=None,
    source_annotation_sheet="Visium",
    source_annotation_barcode_column="Barcode",
    source_annotation_label_column="Annotation",
    target_label_column="predicted_cell_type",
    target_true_label_column="true_cell_type",
    target_barcode_column="barcode",
    source_slice=1,
    target_slice=0,
    source_transport_reverse=False,
    target_zoom_roi=None,
    source_zoom_roi=None,
    roi_k=50,
    palette=None,
    source_point_size=9,
    target_point_size=0.45,
    full_point_scale=0.25,
    target_zoom_point_scale=8.0,
    line_color="#353535",
    line_alpha=0.75,
    line_width=0.8,
    show_path_rings=False,
    source_he_clockwise_flip=True,
    target_he_clockwise_flip=False,
    device=None,
):
    """Trace OT paths for one predicted target cell type.

    This is intentionally separate from :func:`plot_region_ot_trace`.  The
    source and target backgrounds are cell-type maps drawn over the H&E
    images. Target cells are selected from ``target_cell_type`` in the saved
    prediction CSV and can optionally be restricted with ``target_zoom_roi``.
    ROI order is ``(xmin, xmax, ymin, ymax)`` in the original image_coor
    coordinates, before the Visium display rotation/flip.
    """
    from matplotlib.lines import Line2D

    def to_numpy(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        elif hasattr(value, "toarray"):
            value = value.toarray()
        return np.asarray(value)

    def factors(transport):
        q = torch.as_tensor(np.asarray(transport["q"]), dtype=torch.float32, device=device)
        r = torch.as_tensor(np.asarray(transport["r"]), dtype=torch.float32, device=device)
        g = torch.as_tensor(
            np.asarray(transport["g"]), dtype=torch.float32, device=device
        ).reshape(-1).clamp_min(1e-12)
        return q, r, g

    def clean_barcode(values):
        return (
            pd.Index(values).astype(str).str.strip()
            .str.replace(r"_(Rep1|Visium)$", "", regex=True)
        )

    def clean_cell_type(values):
        series = pd.Series(values, dtype="string").str.strip()
        aliases = {
            "DCIS_1": "DCIS #1", "DCIS1": "DCIS #1", "DCIS 1": "DCIS #1",
            "DCIS_2": "DCIS #2", "DCIS2": "DCIS #2", "DCIS 2": "DCIS #2",
            "Invasive_Tumor": "invasive", "Prolif_Invasive_Tumor": "invasive",
            "Invasive tumor": "invasive",
        }
        return series.replace(aliases)

    def read_image(path):
        if path.lower().endswith((".tif", ".tiff")):
            image = tiff.imread(path)
        else:
            image = plt.imread(path)
        if image.ndim > 3:
            image = np.squeeze(image)
        return image

    def image_extent(image):
        height, width = image.shape[:2]
        return (0, width, height, 0)

    def crop_mask(coords, box):
        if box is None:
            return np.ones(len(coords), dtype=bool)
        x_min, x_max, y_min, y_max = box
        return (
            (coords[:, 0] >= x_min) & (coords[:, 0] <= x_max)
            & (coords[:, 1] >= y_min) & (coords[:, 1] <= y_max)
        )

    def transform_clockwise_flip(image, coords, box=None):
        """Clockwise 90 degrees, then left-right flip, for image and coordinates."""
        transformed_image = np.fliplr(np.rot90(image, k=-1))
        transformed_coords = np.column_stack((
            coords[:, 1],
            coords[:, 0],
        ))
        transformed_box = None
        if box is not None:
            corners = np.asarray([
                [box[0], box[2]], [box[0], box[3]],
                [box[1], box[2]], [box[1], box[3]],
            ], dtype=float)
            shown_corners = np.column_stack((
                corners[:, 1],
                corners[:, 0],
            ))
            transformed_box = (
                float(shown_corners[:, 0].min()), float(shown_corners[:, 0].max()),
                float(shown_corners[:, 1].min()), float(shown_corners[:, 1].max()),
            )
        return transformed_image, transformed_coords, transformed_box

    def padded_box(coords, indices, fraction=0.12):
        points = coords[np.asarray(indices, dtype=int)]
        tissue_span = np.maximum(np.ptp(coords, axis=0), 1.0)
        point_span = np.maximum(np.ptp(points, axis=0), tissue_span * 0.08)
        padding = np.maximum(point_span * fraction, tissue_span * 0.015)
        lower = points.min(axis=0) - padding
        upper = points.max(axis=0) + padding
        return (float(lower[0]), float(upper[0]), float(lower[1]), float(upper[1]))

    def representative_indices(coords, candidates, count):
        candidates = np.asarray(candidates, dtype=int)
        if count is None or len(candidates) <= int(count):
            return candidates
        points = coords[candidates].astype(float)
        scale = np.maximum(np.ptp(points, axis=0), 1.0)
        points = (points - points.min(axis=0)) / scale
        center = np.median(points, axis=0)
        first = int(np.argmin(np.sum((points - center) ** 2, axis=1)))
        chosen = [first]
        minimum_distance = np.sum((points - points[first]) ** 2, axis=1)
        for _ in range(1, int(count)):
            next_index = int(np.argmax(minimum_distance))
            chosen.append(next_index)
            distance = np.sum((points - points[next_index]) ** 2, axis=1)
            minimum_distance = np.minimum(minimum_distance, distance)
        return candidates[np.asarray(chosen, dtype=int)]

    def scatter_cell_types(
        axis, coords, labels, image, point_size, box=None,
        show_he_background=True,
    ):
        if show_he_background:
            axis.imshow(
                image, origin="upper", extent=image_extent(image),
                alpha=0.58, rasterized=True,
            )
        else:
            axis.set_facecolor("white")
        labels = np.asarray(labels, dtype=object)
        for label in display_order:
            mask = labels == label
            if np.any(mask):
                axis.scatter(
                    coords[mask, 0], coords[mask, 1], s=point_size,
                    c=palette[label], linewidths=0, alpha=0.90,
                    rasterized=True, zorder=3,
                )
        if box is None:
            axis.set_xlim(float(coords[:, 0].min()), float(coords[:, 0].max()))
            axis.set_ylim(float(coords[:, 1].max()), float(coords[:, 1].min()))
        else:
            axis.set_xlim(box[0], box[1])
            axis.set_ylim(box[3], box[2])
        axis.set_aspect("equal")
        axis.axis("off")

    def show_he(axis, coords, image, box=None):
        axis.imshow(
            image, origin="upper", extent=image_extent(image),
            alpha=1.0, rasterized=True,
        )
        if box is None:
            axis.set_xlim(float(coords[:, 0].min()), float(coords[:, 0].max()))
            axis.set_ylim(float(coords[:, 1].max()), float(coords[:, 1].min()))
        else:
            axis.set_xlim(box[0], box[1])
            axis.set_ylim(box[3], box[2])
        axis.set_aspect("equal")
        axis.axis("off")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if palette is None:
        palette = {
            "DCIS #1": "#7B4173", "DCIS #2": "#D6616B",
            "invasive": "#F2C4A2", "other": "#6B6ECF",
            "unlabelled": "#D9D9D9",
        }
    else:
        palette = dict(palette)
        palette.setdefault("unlabelled", "#D9D9D9")

    source_adata = adata_list[source_slice]
    target_adata = adata_list[target_slice]
    source_coords = np.asarray(source_adata.obsm["image_coor"])[:, :2]
    target_coords = np.asarray(target_adata.obsm["image_coor"])[:, :2]

    if source_cell_type_key in source_adata.obs:
        source_labels = clean_cell_type(
            source_adata.obs[source_cell_type_key]
        ).fillna("unlabelled").to_numpy()
    elif source_annotation_path is not None:
        source_annotation = pd.read_excel(
            source_annotation_path,
            sheet_name=source_annotation_sheet,
            dtype={source_annotation_barcode_column: str},
        )
        required_source_columns = {
            source_annotation_barcode_column,
            source_annotation_label_column,
        }
        missing_source_columns = required_source_columns.difference(source_annotation.columns)
        if missing_source_columns:
            raise ValueError(
                "Source annotation table is missing columns: "
                f"{sorted(missing_source_columns)}"
            )
        source_annotation = source_annotation.drop_duplicates(
            source_annotation_barcode_column, keep="last"
        )
        source_annotation.index = clean_barcode(
            source_annotation[source_annotation_barcode_column]
        )
        if "raw_obs_names" in source_adata.obs:
            source_barcodes = clean_barcode(source_adata.obs["raw_obs_names"])
        else:
            source_barcodes = clean_barcode(source_adata.obs_names)
        source_labels = clean_cell_type(
            source_annotation[source_annotation_label_column]
            .reindex(source_barcodes)
            .to_numpy()
        )
        matched_source_count = int(source_labels.notna().sum())
        if matched_source_count == 0:
            raise ValueError(
                "No Visium barcodes matched the source annotation Excel file. "
                "Check raw_obs_names and the Barcode column."
            )
        print(
            f"[Cell-type OT] Matched Visium annotations: "
            f"{matched_source_count}/{source_adata.n_obs}"
        )
        # 与主程序的四类标签规则保持一致：未列出的Visium类型归入other，
        # 真正无法按barcode找到的细胞保留为unlabelled。
        known_source = source_labels.isin(["DCIS #1", "DCIS #2", "invasive", "other"])
        source_labels = source_labels.where(known_source | source_labels.isna(), "other")
        source_labels = source_labels.fillna("unlabelled").to_numpy()
    else:
        available = source_adata.obs.columns.tolist()
        raise KeyError(
            f"{source_cell_type_key!r} is absent from source_adata.obs and no "
            "source_annotation_path was supplied. "
            f"Available obs columns: {available}"
        )

    prediction = pd.read_csv(target_prediction_csv, dtype={target_barcode_column: str})
    required = {
        target_barcode_column,
        target_label_column,
        target_true_label_column,
    }
    missing = required.difference(prediction.columns)
    if missing:
        raise ValueError(f"Prediction CSV is missing columns: {sorted(missing)}")
    prediction = prediction.drop_duplicates(target_barcode_column, keep="last")
    prediction.index = clean_barcode(prediction[target_barcode_column])
    if "raw_obs_names" in target_adata.obs:
        target_barcodes = clean_barcode(target_adata.obs["raw_obs_names"])
    else:
        target_barcodes = clean_barcode(target_adata.obs_names)
    target_labels = clean_cell_type(
        prediction[target_label_column].reindex(target_barcodes).to_numpy()
    ).fillna("unlabelled").to_numpy()
    target_true_labels = clean_cell_type(
        prediction[target_true_label_column].reindex(target_barcodes).to_numpy()
    ).fillna("unlabelled").to_numpy()
    target_cell_type = clean_cell_type([target_cell_type]).iloc[0]
    target_candidates = np.flatnonzero(
        (target_labels == target_cell_type)
        & crop_mask(target_coords, target_zoom_roi)
    )
    if target_candidates.size == 0:
        present = sorted(set(target_labels) - {"unlabelled"})
        raise ValueError(
            f"No target cells labelled {target_cell_type!r} occur inside "
            f"target_zoom_roi={target_zoom_roi}; present labels: {present}"
        )
    target_indices = representative_indices(target_coords, target_candidates, roi_k)
    source_roi_mask = crop_mask(source_coords, source_zoom_roi)
    if source_zoom_roi is not None and not np.any(source_roi_mask):
        raise ValueError(
            f"source_zoom_roi={source_zoom_roi} does not contain any Visium spots."
        )

    q_cross, r_cross, g_cross = factors(low_rank_cross)
    q_source, r_source, g_source = factors(low_rank_source)
    if q_cross.shape[0] == target_adata.n_obs and r_cross.shape[0] == source_adata.n_obs:
        target_factor, middle_factor = q_cross, r_cross
    elif r_cross.shape[0] == target_adata.n_obs and q_cross.shape[0] == source_adata.n_obs:
        target_factor, middle_factor = r_cross, q_cross
    else:
        raise ValueError(
            "low_rank_cross does not match Visium/Rep1 cell counts: "
            f"q={tuple(q_cross.shape)}, r={tuple(r_cross.shape)}, "
            f"source={source_adata.n_obs}, target={target_adata.n_obs}."
        )
    if source_transport_reverse:
        middle_source_factor, observed_source_factor = r_source, q_source
    else:
        middle_source_factor, observed_source_factor = q_source, r_source
    if (
        middle_source_factor.shape[0] != source_adata.n_obs
        or observed_source_factor.shape[0] != source_adata.n_obs
    ):
        raise ValueError("low_rank_source must describe the Visium source spots.")

    paths, used_middle, used_source = [], set(), set()
    with torch.no_grad():
        for target_index in target_indices:
            target_to_middle = (target_factor[target_index] / g_cross) @ middle_factor.T
            target_to_middle = target_to_middle.clamp_min(0)
            target_to_middle /= target_to_middle.sum().clamp_min(1e-12)
            middle_order = torch.topk(
                target_to_middle, k=min(100, target_to_middle.numel())
            ).indices.tolist()
            valid_middle = [
                index for index in middle_order
                if source_roi_mask[index] and index not in used_middle
            ]
            if not valid_middle:
                continue
            middle_index = valid_middle[0]
            used_middle.add(middle_index)

            middle_to_source = (
                (middle_source_factor[middle_index] / g_source)
                @ observed_source_factor.T
            )
            middle_to_source = middle_to_source.clamp_min(0)
            middle_to_source /= middle_to_source.sum().clamp_min(1e-12)
            source_order = torch.topk(
                middle_to_source, k=min(100, middle_to_source.numel())
            ).indices.tolist()
            valid_source = [
                index for index in source_order
                if source_roi_mask[index] and index not in used_source
            ]
            if not valid_source:
                used_middle.discard(middle_index)
                continue
            source_index = valid_source[0]
            used_source.add(source_index)
            paths.append({
                "source_idx": int(source_index),
                "middle_idx": int(middle_index),
                "target_idx": int(target_index),
                "source_spot": str(source_adata.obs_names[source_index]),
                "middle_spot": str(source_adata.obs_names[middle_index]),
                "target_spot": str(target_adata.obs_names[target_index]),
                "source_cell_type": str(source_labels[source_index]),
                "middle_cell_type": str(source_labels[middle_index]),
                "target_cell_type": str(target_labels[target_index]),
                "target_true_cell_type": str(target_true_labels[target_index]),
                "gamma_hs": float(middle_to_source[source_index].item()),
                "gamma_hh": float(target_to_middle[middle_index].item()),
            })
    path_df = pd.DataFrame(paths)
    if path_df.empty:
        raise ValueError(f"No OT paths were obtained for target cell type {target_cell_type!r}.")

    source_path_indices = np.unique(np.r_[
        path_df["source_idx"].to_numpy(int),
        path_df["middle_idx"].to_numpy(int),
    ])
    source_box = (
        tuple(source_zoom_roi)
        if source_zoom_roi is not None
        else padded_box(source_coords, source_path_indices)
    )
    target_box = (
        tuple(target_zoom_roi)
        if target_zoom_roi is not None
        else padded_box(target_coords, target_candidates)
    )

    source_he = read_image(source_he_path)
    target_he = read_image(target_he_path)
    if source_he_clockwise_flip:
        source_he, source_coords, source_box = transform_clockwise_flip(
            source_he, source_coords, source_box
        )
    if target_he_clockwise_flip:
        target_he, target_coords, target_box = transform_clockwise_flip(
            target_he, target_coords, target_box
        )

    # Visium在第二行不再放大：始终显示完整切片。
    source_full_box = (
        float(source_coords[:, 0].min()), float(source_coords[:, 0].max()),
        float(source_coords[:, 1].min()), float(source_coords[:, 1].max()),
    )
    present_labels = set(source_labels) | set(target_labels) | set(target_true_labels)
    # 与原cell-type图一致，只画四个生物学类别；未标注位置显示底层H&E。
    display_order = [
        label for label in ("DCIS #1", "DCIS #2", "invasive", "other")
        if label in present_labels
    ]
    for label in display_order:
        palette.setdefault(label, "#9E9E9E")

    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(
        2, 5, figsize=(21, 8.5),
        gridspec_kw={"height_ratios": [0.52, 1.0]},
    )
    fig.subplots_adjust(
        left=0.035, right=0.99, top=0.91, bottom=0.14,
        wspace=0.08, hspace=0.08,
    )
    full_axes, zoom_axes = axes[0], axes[1]
    titles = [
        "Source: observed cell type",
        "Source H&E",
        "Target H&E",
        "Target: predicted cell type",
        "Target: ground truth cell type",
    ]

    # 与原来的gene OT图完全一致的五列布局，H&E面板单独保留。
    scatter_cell_types(
        full_axes[0], source_coords, source_labels,
        source_he, source_point_size * full_point_scale,
    )
    show_he(full_axes[1], source_coords, source_he)
    show_he(full_axes[2], target_coords, target_he)
    scatter_cell_types(
        full_axes[3], target_coords, target_labels,
        target_he, target_point_size * full_point_scale,
        show_he_background=False,
    )
    scatter_cell_types(
        full_axes[4], target_coords, target_true_labels,
        target_he, target_point_size * full_point_scale,
        show_he_background=False,
    )
    for axis, title in zip(full_axes, titles):
        axis.set_title(title, fontsize=11, pad=6)

    # Target H&E及两个cell-type图使用同一个Rep1 ROI。
    for axis, box in zip(full_axes[2:], (target_box, target_box, target_box)):
        axis.add_patch(Rectangle(
            (box[0], box[2]), box[1] - box[0], box[3] - box[2],
            fill=False, edgecolor="#E64B35", linewidth=1.8, zorder=6,
        ))

    scatter_cell_types(
        zoom_axes[0], source_coords, source_labels,
        source_he, source_point_size, box=source_full_box,
    )
    show_he(zoom_axes[1], source_coords, source_he, box=source_full_box)
    show_he(zoom_axes[2], target_coords, target_he, box=target_box)
    scatter_cell_types(
        zoom_axes[3], target_coords, target_labels,
        target_he, target_point_size * target_zoom_point_scale,
        box=target_box, show_he_background=False,
    )
    scatter_cell_types(
        zoom_axes[4], target_coords, target_true_labels,
        target_he, target_point_size * target_zoom_point_scale,
        box=target_box, show_he_background=False,
    )

    for row in path_df.itertuples(index=False):
        points = (
            source_coords[int(row.source_idx)],
            source_coords[int(row.middle_idx)],
            target_coords[int(row.target_idx)],
            target_coords[int(row.target_idx)],
        )
        if show_path_rings:
            for axis, point in zip(zoom_axes[:4], points):
                axis.scatter(
                    point[0], point[1], s=65, facecolors="none",
                    edgecolors="#E64B35", linewidths=1.1, zorder=9,
                )
        for axis_a, axis_b, point_a, point_b in zip(
            zoom_axes[:3], zoom_axes[1:4], points[:-1], points[1:]
        ):
            fig.add_artist(ConnectionPatch(
                xyA=point_a, xyB=point_b, coordsA="data", coordsB="data",
                axesA=axis_a, axesB=axis_b, arrowstyle="-",
                linewidth=line_width, color=line_color, alpha=line_alpha,
                clip_on=False, zorder=8,
            ))

    legend_names = {
        "DCIS #1": "DCIS 1", "DCIS #2": "DCIS 2",
        "invasive": "Invasive tumor", "other": "Other",
    }
    handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=8,
               markerfacecolor=palette[label], markeredgecolor="none",
               label=legend_names.get(label, label))
        for label in display_order
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=4, frameon=False,
        handletextpad=0.5, columnspacing=1.8,
        prop={"family": "serif", "size": 12},
    )
    fig.text(0.014, 0.71, "Full view", rotation=90, va="center", fontsize=11)
    fig.text(0.014, 0.30, "Cell-type enlarged region", rotation=90, va="center", fontsize=11)
    fig.suptitle(
        f"Regional cell-type OT provenance for predicted {target_cell_type.replace('#', '')}",
        fontsize=14,
    )

    save_base = os.path.splitext(save_path)[0]
    if os.path.dirname(save_base):
        os.makedirs(os.path.dirname(save_base), exist_ok=True)
    fig.savefig(save_base + ".pdf", dpi=300, bbox_inches="tight", facecolor="white")
    # plt.close(fig)
    plt.show()
    path_df.to_csv(save_base + ".csv", index=False)
    return path_df
