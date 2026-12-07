import os
import numpy as np
import matplotlib
# matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib.ticker import MaxNLocator
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu


def plot_cell_type_roi_graph(
    coords,
    labels,
    target_zoom_roi,
    save_path,
    dcis_labels=("DCIS_1", "DCIS_2"),
    background_image=None,
    graph_k=6,
    show_plot=False
):
    coords = np.asarray(coords)[:, :2]
    labels = np.asarray(labels).astype(str)
    xmin, xmax, ymin, ymax = target_zoom_roi
    roi_mask = (
        (coords[:, 0] >= xmin) & (coords[:, 0] <= xmax)
        & (coords[:, 1] >= ymin) & (coords[:, 1] <= ymax)
    )
    roi_indices = np.flatnonzero(roi_mask)
    roi_coords = coords[roi_mask]
    roi_labels = labels[roi_mask]

    graph_k = min(max(int(graph_k), 1), len(roi_coords) - 1)
    neighbors = cKDTree(roi_coords).query(roi_coords, k=graph_k + 1)[1][:, 1:]
    edges = {
        tuple(sorted((i, int(j))))
        for i in range(len(roi_coords))
        for j in neighbors[i]
        if i != j
    }
    graph = nx.Graph()
    graph.add_nodes_from(range(len(roi_coords)))
    graph.add_edges_from(edges)

    dcis_mask = np.isin(roi_labels, dcis_labels)
    dcis_nodes = np.flatnonzero(dcis_mask)
    other_nodes = np.flatnonzero(~dcis_mask)
    if len(dcis_nodes) < 2 or len(other_nodes) < 2:
        raise ValueError("The ROI must contain both DCIS and non-DCIS cells.")

    def graph_values(nodes):
        subgraph = graph.subgraph(nodes).copy()
        degree = np.array([subgraph.degree(node) for node in nodes], dtype=float)
        centrality = nx.closeness_centrality(subgraph, wf_improved=True)
        closeness = np.array([centrality[node] for node in nodes], dtype=float)
        return subgraph, degree, closeness

    dcis_graph, dcis_degree, dcis_closeness = graph_values(dcis_nodes)
    other_graph, other_degree, other_closeness = graph_values(other_nodes)
    degree_p = mannwhitneyu(dcis_degree, other_degree, alternative="two-sided").pvalue
    closeness_p = mannwhitneyu(
        dcis_closeness, other_closeness, alternative="two-sided"
    ).pvalue

    palette = {
        "Stromal": "#6B6ECF",
        "Invasive_Tumor": "#F7B6D2",
        "DCIS_1": "#7B4173",
        "DCIS_2": "#D6616B",
        "Endothelial": "#C49C94",
        "Macrophages_1": "#FF7F0E",
        "Macrophages_2": "#FFBB78",
        "Myoepi_ACTA2+": "#EEDD82",
        "Myoepi_KRT15+": "#FFD700",
        "B_Cells": "#66CD00",
        "CD8+_T_Cells": "#9ACD32",
        "CD4+_T_Cells": "#B3EE3A",
        "Prolif_Invasive_Tumor": "#CD3278",
        "Perivascular-Like": "#AA40FC",
        "LAMP3+_DCs": "#1F77B4",
        "IRF7+_DCs": "#17BECF",
        "Mast_Cells": "#279E68",
    }
    extra_colors = ("#808080", "#4D4D4D", "#A9A9A9", "#5F5F5F")
    for index, cell_type in enumerate(sorted(set(labels) - set(palette))):
        palette[cell_type] = extra_colors[index % len(extra_colors)]

    def show_background(ax, x0, x1, y0, y1):
        if background_image is not None:
            height, width = background_image.shape[:2]
            ix0, ix1 = max(0, int(x0)), min(width, int(x1))
            iy0, iy1 = max(0, int(y0)), min(height, int(y1))
            ax.imshow(
                background_image[iy0:iy1, ix0:ix1],
                extent=(ix0, ix1, iy1, iy0),
                alpha=0.42,
                rasterized=True,
            )

    def scatter_types(ax, shown_coords, shown_labels, size):
        for cell_type in sorted(set(shown_labels)):
            mask = shown_labels == cell_type
            ax.scatter(
                shown_coords[mask, 0], shown_coords[mask, 1],
                s=size, color=palette[cell_type], linewidths=0,
                rasterized=True,
            )

    padding = 100
    full_xmin = coords[:, 0].min() - padding
    full_xmax = coords[:, 0].max() + padding
    full_ymin = coords[:, 1].min() - padding
    full_ymax = coords[:, 1].max() + padding
    fig = plt.figure(figsize=(14, 8))
    grid = fig.add_gridspec(2, 3, width_ratios=(1.45, 1, 1), hspace=0.16, wspace=0.12)
    full_ax = fig.add_subplot(grid[:, 0])
    zoom_ax = fig.add_subplot(grid[0, 1:])
    graph_ax = fig.add_subplot(grid[1, 1:])

    show_background(full_ax, full_xmin, full_xmax, full_ymin, full_ymax)
    scatter_types(full_ax, coords, labels, 0.6)
    full_ax.add_patch(Rectangle(
        (xmin, ymin), xmax - xmin, ymax - ymin,
        fill=False, edgecolor="#FF4D4D", linewidth=3,
    ))
    full_ax.set_xlim(full_xmin, full_xmax)
    full_ax.set_ylim(full_ymax, full_ymin)
    full_ax.set_aspect("equal")
    full_ax.set_title("Selected cell-type region")
    full_ax.axis("off")

    show_background(zoom_ax, xmin, xmax, ymin, ymax)
    zoom_dcis_mask = np.isin(roi_labels, dcis_labels)
    zoom_ax.scatter(
        roi_coords[~zoom_dcis_mask, 0], roi_coords[~zoom_dcis_mask, 1],
        s=15, color="#6B6ECF", linewidths=0, label="Other", rasterized=True,
    )
    zoom_ax.scatter(
        roi_coords[zoom_dcis_mask, 0], roi_coords[zoom_dcis_mask, 1],
        s=15, color="#D6616B", linewidths=0, label="DCIS", rasterized=True,
    )
    zoom_ax.set_xlim(xmin, xmax)
    zoom_ax.set_ylim(ymax, ymin)
    zoom_ax.set_aspect("equal")
    zoom_ax.set_title("Enlarged selected region")
    zoom_ax.set_xticks([])
    zoom_ax.set_yticks([])

    for y_position in (ymin, ymax):
        fig.add_artist(ConnectionPatch(
            xyA=(xmax, y_position), coordsA=full_ax.transData,
            xyB=(xmin, y_position), coordsB=zoom_ax.transData,
            color="black", linestyle=(0, (3, 3)), linewidth=1.0,
        ))

    dcis_segments = [[roi_coords[i], roi_coords[j]] for i, j in dcis_graph.edges]
    other_segments = [[roi_coords[i], roi_coords[j]] for i, j in other_graph.edges]
    if other_segments:
        graph_ax.add_collection(LineCollection(
            other_segments, colors="#8CB7C9", linewidths=0.6,
            alpha=0.55, rasterized=True,
        ))
    if dcis_segments:
        graph_ax.add_collection(LineCollection(
            dcis_segments, colors="#4C8DA8", linewidths=0.55,
            alpha=0.8, rasterized=True,
        ))
    graph_ax.scatter(
        roi_coords[other_nodes, 0], roi_coords[other_nodes, 1], s=7,
        color="#6B6ECF", linewidths=0, label="Non-DCIS", rasterized=True,
    )
    graph_ax.scatter(
        roi_coords[dcis_nodes, 0], roi_coords[dcis_nodes, 1], s=7,
        color="#D6616B", linewidths=0, label="DCIS", rasterized=True,
    )
    graph_ax.set_xlim(xmin, xmax)
    graph_ax.set_ylim(ymax, ymin)
    graph_ax.set_aspect("equal")
    graph_ax.set_title("DCIS and non-DCIS graph")
    graph_ax.set_xticks([])
    graph_ax.set_yticks([])
    graph_ax.legend(frameon=False, markerscale=2)
    fig.suptitle(
        f"DCIS={len(dcis_nodes)}, non-DCIS={len(other_nodes)}, KNN k={graph_k}"
    )
    output_dir = os.path.dirname(save_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    figure_base = os.path.splitext(save_path)[0]
    fig.savefig(figure_base + ".pdf", bbox_inches="tight", dpi=300, facecolor="white")
    # plt.close(fig)

    centrality_fig, axes = plt.subplots(1, 2, figsize=(7, 4.2))
    for ax, first, second, title, pvalue in (
        (axes[0], dcis_degree, other_degree, "Degree", degree_p),
        (axes[1], dcis_closeness, other_closeness, "Closeness", closeness_p),
    ):
        positions = (1.0, 1.55)

        # 箱体属性
        boxes = ax.boxplot(
            [first, second], labels=["DCIS", "Non-DCIS"],
            positions=positions, widths=0.34, patch_artist=True,
            showfliers=False, medianprops={"color": "black", "linewidth": 1.2},
        )
        for box, color in zip(boxes["boxes"], ("#2878B5", "#F28E2B")):
            box.set_facecolor(color)
        ax.set_title(title)
        ax.text(0.5, 0.96, f"P={pvalue:.2E}", transform=ax.transAxes,
                ha="center", va="top", color="#E64B35")
        ax.set_xlim(0.65, 1.9)
        ax.set_xticks(positions, ["DCIS", "Non-DCIS"])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(False, which="both", axis="both")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    centrality_fig.tight_layout()
    centrality_fig.savefig(
        figure_base + "_centrality.pdf", bbox_inches="tight", dpi=300, facecolor="white"
    )
    # plt.close(centrality_fig)

    rows = []
    for group, nodes, degree, closeness in (
        ("DCIS", dcis_nodes, dcis_degree, dcis_closeness),
        ("Non-DCIS", other_nodes, other_degree, other_closeness),
    ):
        for node, node_degree, node_closeness in zip(nodes, degree, closeness):
            rows.append({
                "cell_index": roi_indices[node],
                "cell_type": roi_labels[node],
                "group": group,
                "degree": node_degree,
                "closeness": node_closeness,
            })
    node_metrics = pd.DataFrame(rows)
    summary = (
        node_metrics.groupby("group", sort=False)
        .agg(
            n_cells=("cell_index", "size"),
            degree_mean=("degree", "mean"),
            degree_variance=("degree", "var"),
            degree_std=("degree", "std"),
            closeness_mean=("closeness", "mean"),
            closeness_variance=("closeness", "var"),
            closeness_std=("closeness", "std"),
        )
        .reset_index()
    )
    node_metrics.to_csv(figure_base + "_node_metrics.csv", index=False)
    summary.to_csv(figure_base + "_centrality_summary.csv", index=False)
    print("\nROI graph degree and closeness summary (sample variance, ddof=1):")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))

    dcis_summary = summary.loc[summary["group"] == "DCIS"].iloc[0]
    other_summary = summary.loc[summary["group"] == "Non-DCIS"].iloc[0]
    if show_plot:
        plt.show()
    else:
        plt.close(fig)
        plt.close(centrality_fig)
    return {
        "degree_pvalue": degree_p,
        "closeness_pvalue": closeness_p,
        "graph_k": graph_k,
        "dcis_cells": len(dcis_nodes),
        "non_dcis_cells": len(other_nodes),
        "dcis_degree_mean": dcis_summary["degree_mean"],
        "dcis_degree_variance": dcis_summary["degree_variance"],
        "dcis_closeness_mean": dcis_summary["closeness_mean"],
        "dcis_closeness_variance": dcis_summary["closeness_variance"],
        "non_dcis_degree_mean": other_summary["degree_mean"],
        "non_dcis_degree_variance": other_summary["degree_variance"],
        "non_dcis_closeness_mean": other_summary["closeness_mean"],
        "non_dcis_closeness_variance": other_summary["closeness_variance"],
    }


def plot_gene_expression_roi_graph(
    coords,
    expression,
    gene_name,
    target_zoom_roi,
    save_path,
    background_image=None,
    graph_k=6,
    group_fraction=0.25,
    random_state=42,
):
    coords = np.asarray(coords)[:, :2]
    if hasattr(expression, "detach"):
        expression = expression.detach().cpu().numpy()
    elif hasattr(expression, "toarray"):
        expression = expression.toarray()
    expression = np.asarray(expression).reshape(-1)
    if len(coords) != len(expression):
        raise ValueError("coords and expression must contain the same number of cells.")
    xmin, xmax, ymin, ymax = target_zoom_roi
    roi_mask = (
        (coords[:, 0] >= xmin) & (coords[:, 0] <= xmax)
        & (coords[:, 1] >= ymin) & (coords[:, 1] <= ymax)
        & np.isfinite(expression)
    )
    roi_indices = np.flatnonzero(roi_mask)
    roi_coords = coords[roi_mask]
    roi_expression = expression[roi_mask]
    if len(roi_coords) < 8:
        raise ValueError("The ROI must contain at least 8 cells with finite expression.")
    if not 0 < group_fraction <= 0.5:
        raise ValueError("group_fraction must be in (0, 0.5].")
    if np.all(roi_expression == roi_expression[0]):
        raise ValueError(f"{gene_name} has no expression variation inside the ROI.")

    group_size = max(2, int(np.floor(len(roi_coords) * group_fraction)))
    group_size = min(group_size, len(roi_coords) // 2)
    rng = np.random.default_rng(random_state)
    tie_break = rng.random(len(roi_expression))
    order = np.lexsort((tie_break, roi_expression))
    low_nodes = order[:group_size]
    high_nodes = order[-group_size:]
    low_threshold = float(roi_expression[low_nodes].max())
    high_threshold = float(roi_expression[high_nodes].min())

    graph_k = min(max(int(graph_k), 1), len(roi_coords) - 1)
    neighbors = cKDTree(roi_coords).query(roi_coords, k=graph_k + 1)[1][:, 1:]
    edges = {
        tuple(sorted((i, int(j))))
        for i in range(len(roi_coords))
        for j in neighbors[i]
        if i != j
    }
    graph = nx.Graph()
    graph.add_nodes_from(range(len(roi_coords)))
    graph.add_edges_from(edges)

    def graph_values(nodes):
        subgraph = graph.subgraph(nodes).copy()
        degree = np.array([subgraph.degree(node) for node in nodes], dtype=float)
        centrality = nx.closeness_centrality(subgraph, wf_improved=True)
        closeness = np.array([centrality[node] for node in nodes], dtype=float)
        return subgraph, degree, closeness

    high_graph, high_degree, high_closeness = graph_values(high_nodes)
    low_graph, low_degree, low_closeness = graph_values(low_nodes)
    degree_p = mannwhitneyu(high_degree, low_degree, alternative="two-sided").pvalue
    closeness_p = mannwhitneyu(high_closeness, low_closeness, alternative="two-sided").pvalue

    def show_background(ax, x0, x1, y0, y1):
        if background_image is None:
            return
        height, width = background_image.shape[:2]
        ix0, ix1 = max(0, int(x0)), min(width, int(x1))
        iy0, iy1 = max(0, int(y0)), min(height, int(y1))
        ax.imshow(
            background_image[iy0:iy1, ix0:ix1],
            extent=(ix0, ix1, iy1, iy0), alpha=0.42, rasterized=True,
        )

    padding = 100
    full_xmin, full_xmax = coords[:, 0].min() - padding, coords[:, 0].max() + padding
    full_ymin, full_ymax = coords[:, 1].min() - padding, coords[:, 1].max() + padding
    finite_expression = expression[np.isfinite(expression)]
    vmax = np.quantile(finite_expression, 0.99)
    if vmax <= finite_expression.min():
        vmax = finite_expression.max()
    fig = plt.figure(figsize=(14, 8))
    grid = fig.add_gridspec(2, 3, width_ratios=(1.45, 1, 1), hspace=0.16, wspace=0.12)
    full_ax = fig.add_subplot(grid[:, 0])
    zoom_ax = fig.add_subplot(grid[0, 1:])
    graph_ax = fig.add_subplot(grid[1, 1:])

    show_background(full_ax, full_xmin, full_xmax, full_ymin, full_ymax)
    full_ax.scatter(
        coords[:, 0], coords[:, 1], c=expression, cmap="viridis",
        vmin=finite_expression.min(), vmax=vmax, s=0.6,
        linewidths=0, rasterized=True,
    )
    full_ax.add_patch(Rectangle(
        (xmin, ymin), xmax - xmin, ymax - ymin,
        fill=False, edgecolor="#FF4D4D", linewidth=3,
    ))
    full_ax.set_xlim(full_xmin, full_xmax)
    full_ax.set_ylim(full_ymax, full_ymin)
    full_ax.set_aspect("equal")
    full_ax.set_title(f"{gene_name} expression")
    full_ax.axis("off")

    show_background(zoom_ax, xmin, xmax, ymin, ymax)
    middle_mask = np.ones(len(roi_coords), dtype=bool)
    middle_mask[high_nodes] = False
    middle_mask[low_nodes] = False
    zoom_ax.scatter(
        roi_coords[middle_mask, 0], roi_coords[middle_mask, 1],
        s=7, color="#BDBDBD", alpha=0.35, linewidths=0, rasterized=True,
    )
    zoom_ax.scatter(
        roi_coords[low_nodes, 0], roi_coords[low_nodes, 1],
        s=10, color="#2878B5", linewidths=0, label="Low", rasterized=True,
    )
    zoom_ax.scatter(
        roi_coords[high_nodes, 0], roi_coords[high_nodes, 1],
        s=10, color="#E64B35", linewidths=0, label="High", rasterized=True,
    )
    zoom_ax.set_xlim(xmin, xmax)
    zoom_ax.set_ylim(ymax, ymin)
    zoom_ax.set_aspect("equal")
    zoom_ax.set_title(f"{gene_name}: high and low expression")
    zoom_ax.set_xticks([])
    zoom_ax.set_yticks([])
    zoom_ax.legend(frameon=False, markerscale=2)

    for y_position in (ymin, ymax):
        fig.add_artist(ConnectionPatch(
            xyA=(xmax, y_position), coordsA=full_ax.transData,
            xyB=(xmin, y_position), coordsB=zoom_ax.transData,
            color="black", linestyle=(0, (3, 3)), linewidth=1.0,
        ))
    low_segments = [[roi_coords[i], roi_coords[j]] for i, j in low_graph.edges]
    high_segments = [[roi_coords[i], roi_coords[j]] for i, j in high_graph.edges]
    if low_segments:
        graph_ax.add_collection(LineCollection(
            low_segments, colors="#8CB7C9", linewidths=0.6,
            alpha=0.65, rasterized=True,
        ))
    if high_segments:
        graph_ax.add_collection(LineCollection(
            high_segments, colors="#C44E52", linewidths=0.6,
            alpha=0.75, rasterized=True,
        ))
    graph_ax.scatter(
        roi_coords[low_nodes, 0], roi_coords[low_nodes, 1],
        s=7, color="#2878B5", linewidths=0, label="Low", rasterized=True,
    )
    graph_ax.scatter(
        roi_coords[high_nodes, 0], roi_coords[high_nodes, 1],
        s=7, color="#E64B35", linewidths=0, label="High", rasterized=True,
    )
    graph_ax.set_xlim(xmin, xmax)
    graph_ax.set_ylim(ymax, ymin)
    graph_ax.set_aspect("equal")
    graph_ax.set_title(f"{gene_name} expression graph")
    graph_ax.set_xticks([])
    graph_ax.set_yticks([])
    graph_ax.legend(frameon=False, markerscale=2)
    fig.suptitle(
        f"High={group_size}, low={group_size}, KNN k={graph_k}, "
        f"high≥{high_threshold:.3g}, low≤{low_threshold:.3g}"
    )
    output_dir = os.path.dirname(save_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    figure_base = os.path.splitext(save_path)[0]
    fig.savefig(figure_base + ".pdf", bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)

    centrality_fig, axes = plt.subplots(1, 2, figsize=(7, 4.2))
    for ax, high_values, low_values, title, pvalue in (
        (axes[0], high_degree, low_degree, "Degree", degree_p),
        (axes[1], high_closeness, low_closeness, "Closeness", closeness_p),
    ):
        positions = (1.0, 1.55)
        boxes = ax.boxplot(
            [high_values, low_values], labels=["High", "Low"],
            positions=positions, widths=0.34, patch_artist=True,
            showfliers=False, medianprops={"color": "black", "linewidth": 1.2},
        )
        for box, color in zip(boxes["boxes"], ("#E64B35", "#2878B5")):
            box.set_facecolor(color)
        ax.set_title(title)
        ax.text(
            0.5, 0.96, f"P={pvalue:.2E}", transform=ax.transAxes,
            ha="center", va="top", color="#E64B35",
        )
        ax.set_xlim(0.65, 1.9)
        ax.set_xticks(positions, ["High", "Low"])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(False, which="both", axis="both")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    centrality_fig.tight_layout()
    centrality_fig.savefig(
        figure_base + "_centrality.pdf", bbox_inches="tight", dpi=300, facecolor="white"
    )
    plt.close(centrality_fig)

    return {
        "degree_pvalue": degree_p,
        "closeness_pvalue": closeness_p,
        "graph_k": graph_k,
        "high_cells": group_size,
        "low_cells": group_size,
        "high_threshold": high_threshold,
        "low_threshold": low_threshold,
        "roi_indices": roi_indices,
    }


def plot_spatialglue_domain_topology(
    adata1,
    adata2,
    domain_results,
    roi_slice1,
    roi_slice2,
    save_path,
    slice1_domain="CP_intact",
    slice2_domain="CP_lesion",
    annotation_key="Annotation",
    graph_k=6,
    point_size=9,
):
    color_map = {"CP_intact": "#1F77B4", "CP_lesion": "#87CEEB"}
    annotation_colors = {
        "ACB": "#9C9EDE",
        "CP_lesion": "#87CEEB",
        "CP_intact": "#1F77B4",
        "CTX": "#088C00",
        "LSX": "#ED746A",
        "MSC": "#D92B03",
        "OT": "#CD3278",
        "VL": "#808080",
        "aco": "#F4A63A",
        "cc": "#FF7F0E",
        "nan": "#DCDCDC",
    }

    def matched_labels(result_key):
        labels = np.asarray(domain_results[result_key])
        mapping = domain_results["color_mapping"][result_key]
        return np.asarray([mapping[int(label)] for label in labels], dtype=str)

    def analyze_slice(data, roi, target_domain, before_key, after_key):
        coords = np.asarray(data.obsm["spatial"])[:, :2]
        annotation = data.obs[annotation_key].astype(str).to_numpy()
        before = matched_labels(before_key)
        after = matched_labels(after_key)
        if not (len(coords) == len(annotation) == len(before) == len(after)):
            raise ValueError("Coordinates, annotation and domain labels must have equal lengths.")
        if roi is None:
            domain_coords = coords[annotation == target_domain]
            if len(domain_coords) < 3:
                raise ValueError(
                    f"Annotation contains fewer than 3 {target_domain} spots."
                )
            x_padding = max(np.ptp(domain_coords[:, 0]) * 0.05, 1.0)
            y_padding = max(np.ptp(domain_coords[:, 1]) * 0.05, 1.0)
            roi = (
                domain_coords[:, 0].min() - x_padding,
                domain_coords[:, 0].max() + x_padding,
                domain_coords[:, 1].min() - y_padding,
                domain_coords[:, 1].max() + y_padding,
            )
        xmin, xmax, ymin, ymax = roi
        roi_mask = (
            (coords[:, 0] >= xmin) & (coords[:, 0] <= xmax)
            & (coords[:, 1] >= ymin) & (coords[:, 1] <= ymax)
        )
        roi_coords = coords[roi_mask]
        if len(roi_coords) < 3:
            raise ValueError(
                f"ROI for {target_domain} contains fewer than 3 spots. "
                f"Current ROI={roi}; full coordinate range is "
                f"x=({coords[:, 0].min():.3f}, {coords[:, 0].max():.3f}), "
                f"y=({coords[:, 1].min():.3f}, {coords[:, 1].max():.3f})."
            )
        k = min(max(int(graph_k), 1), len(roi_coords) - 1)
        neighbors = cKDTree(roi_coords).query(roi_coords, k=k + 1)[1][:, 1:]
        edges = {
            tuple(sorted((i, int(j))))
            for i in range(len(roi_coords))
            for j in neighbors[i]
            if i != j
        }
        base_graph = nx.Graph()
        base_graph.add_nodes_from(range(len(roi_coords)))
        base_graph.add_edges_from(edges)
        stages = {
            "Annotation": annotation[roi_mask],
            "Before": before[roi_mask],
            "After": after[roi_mask],
        }
        stage_results = {}
        for stage, labels in stages.items():
            nodes = np.flatnonzero(labels == target_domain)
            if len(nodes) < 2:
                raise ValueError(
                    f"{stage} has fewer than 2 {target_domain} spots inside the ROI."
                )
            subgraph = base_graph.subgraph(nodes).copy()
            degree = np.asarray([subgraph.degree(node) for node in nodes], dtype=float)
            centrality = nx.closeness_centrality(subgraph, wf_improved=True)
            closeness = np.asarray([centrality[node] for node in nodes], dtype=float)
            stage_results[stage] = {
                "nodes": nodes,
                "graph": subgraph,
                "degree": degree,
                "closeness": closeness,
            }
        stage_results["coords"] = coords
        stage_results["annotation_full"] = annotation
        stage_results["roi_coords"] = roi_coords
        stage_results["roi"] = roi
        stage_results["graph_k"] = k
        return stage_results

    slice1 = analyze_slice(
        adata1, roi_slice1, slice1_domain, "before_slice1", "after_slice1"
    )
    slice2 = analyze_slice(
        adata2, roi_slice2, slice2_domain, "before_slice2", "after_slice2"
    )

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
    for row, (result, domain, slice_name) in enumerate((
        (slice1, slice1_domain, "Slice 1"),
        (slice2, slice2_domain, "Slice 2"),
    )):
        coords = result["coords"]
        roi_coords = result["roi_coords"]
        xmin, xmax, ymin, ymax = result["roi"]
        color = color_map.get(domain, "#E64B35")
        full_annotation = result["annotation_full"]
        for category in np.unique(full_annotation):
            mask = full_annotation == category
            axes[row, 0].scatter(
                coords[mask, 0], coords[mask, 1], s=3,
                color=annotation_colors.get(category, "#BDBDBD"),
                linewidths=0, rasterized=True,
            )
        axes[row, 0].add_patch(Rectangle(
            (xmin, ymin), xmax - xmin, ymax - ymin,
            fill=False, edgecolor="#FF4D4D", linewidth=2.2,
        ))
        axes[row, 0].set_title(f"{slice_name}: {domain} ROI")
        axes[row, 0].set_aspect("equal")
        axes[row, 0].invert_yaxis()
        axes[row, 0].axis("off")

        for column, stage in enumerate(("Annotation", "Before", "After"), start=1):
            ax = axes[row, column]
            stage_result = result[stage]
            nodes = stage_result["nodes"]
            segments = [
                [roi_coords[i], roi_coords[j]]
                for i, j in stage_result["graph"].edges
            ]
            ax.scatter(
                roi_coords[:, 0], roi_coords[:, 1], s=point_size * 0.45,
                color="#D9D9D9", linewidths=0, rasterized=True,
            )
            if segments:
                ax.add_collection(LineCollection(
                    segments, colors="#4C8DA8", linewidths=0.55,
                    alpha=0.7, rasterized=True,
                ))
            ax.scatter(
                roi_coords[nodes, 0], roi_coords[nodes, 1], s=point_size,
                color=color, edgecolors="black", linewidths=0.15,
                rasterized=True,
            )
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymax, ymin)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{stage}\n{domain}, n={len(nodes)}")
    annotation_order = list(annotation_colors)
    present_annotations = set(slice1["annotation_full"]) | set(slice2["annotation_full"])
    legend_categories = [name for name in annotation_order if name in present_annotations]
    legend_categories += sorted(present_annotations.difference(legend_categories))
    legend_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="", markersize=6,
            markerfacecolor=annotation_colors.get(name, "#BDBDBD"),
            markeredgewidth=0, label=name,
        )
        for name in legend_categories
    ]
    fig.legend(
        handles=legend_handles, title="Annotation / matched domain",
        loc="center right", bbox_to_anchor=(0.995, 0.5),
        frameon=False, fontsize=8, title_fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 0.88, 1))
    output_dir = os.path.dirname(save_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    figure_base = os.path.splitext(save_path)[0]
    fig.savefig(figure_base + ".pdf", bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)

    centrality_fig, axes = plt.subplots(2, 2, figsize=(8, 7))
    statistics = {}
    for row, (result, domain, slice_name) in enumerate((
        (slice1, slice1_domain, "Slice 1"),
        (slice2, slice2_domain, "Slice 2"),
    )):
        statistics[slice_name] = {
            "domain": domain,
            "graph_k": result["graph_k"],
            "roi": result["roi"],
        }
        for column, metric in enumerate(("degree", "closeness")):
            values = [result[stage][metric] for stage in ("Annotation", "Before", "After")]
            before_after_p = mannwhitneyu(
                values[1], values[2], alternative="two-sided"
            ).pvalue
            boxes = axes[row, column].boxplot(
                values, labels=["Annotation", "Before", "After"],
                widths=0.5, patch_artist=True, showfliers=False,
                medianprops={"color": "black", "linewidth": 1.2},
            )
            for box, color in zip(boxes["boxes"], ("#808080", "#F28E2B", "#2878B5")):
                box.set_facecolor(color)
            axes[row, column].set_title(
                f"{slice_name} {domain}: {metric.capitalize()}\n"
                f"Before vs After P={before_after_p:.2E}"
            )
            axes[row, column].grid(False)
            axes[row, column].spines["top"].set_visible(False)
            axes[row, column].spines["right"].set_visible(False)
            statistics[slice_name][metric] = {
                stage: {
                    "mean": float(result[stage][metric].mean()),
                    "median": float(np.median(result[stage][metric])),
                    "values": result[stage][metric],
                }
                for stage in ("Annotation", "Before", "After")
            }
            statistics[slice_name][metric]["before_after_pvalue"] = before_after_p
    centrality_fig.tight_layout()
    centrality_fig.savefig(
        figure_base + "_degree_closeness.pdf",
        bbox_inches="tight", dpi=300, facecolor="white",
    )
    plt.close(centrality_fig)
    return statistics
