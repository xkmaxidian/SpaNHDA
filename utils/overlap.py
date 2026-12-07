import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from sklearn.neighbors import NearestNeighbors
from scipy.stats import fisher_exact


def window_from_overlap(roi, fractions):
    xmin, xmax, ymin, ymax = roi
    left, right, top, bottom = fractions

    return (
        xmin + left * (xmax - xmin),
        xmin + right * (xmax - xmin),
        ymin + top * (ymax - ymin),
        ymin + bottom * (ymax - ymin),
    )


def calculate_mnn(features1, features2, k):

    features1 = np.nan_to_num(np.asarray(features1, dtype=np.float32))
    features2 = np.nan_to_num(np.asarray(features2, dtype=np.float32))
    features1 /= np.linalg.norm(features1, axis=1, keepdims=True).clip(1e-12)
    features2 /= np.linalg.norm(features2, axis=1, keepdims=True).clip(1e-12)

    k12 = min(k, len(features2))
    k21 = min(k, len(features1))

    # 1寻找2中的最近邻
    index12 = NearestNeighbors(
        n_neighbors=k12, metric="euclidean", n_jobs=1,
    ).fit(features2).kneighbors(features1, return_distance=False)

    # 2寻找1中的最近邻
    index21 = NearestNeighbors(
        n_neighbors=k21, metric="euclidean", n_jobs=1,
    ).fit(features1).kneighbors(features2, return_distance=False)
    reverse_neighbors = [set(row) for row in index21]

    # 如果一个点，切片1找2时是邻居，且2找1也是邻居，则为互邻居点
    pairs = [(i, int(j)) for i, row in enumerate(index12) for j in row if i in reverse_neighbors[j]]
    cells1 = {i for i, _ in pairs}
    cells2 = {j for _, j in pairs}
    rate1 = len(cells1) / len(features1)
    rate2 = len(cells2) / len(features2)
    rate = (len(cells1) + len(cells2)) / (len(features1) + len(features2))

    return len(pairs), rate, rate1, rate2, len(cells1), len(cells2)


def calculate_full_slice_mnn(adata1, adata2, feature_key="he", k=5):
    if feature_key not in adata1.obsm or feature_key not in adata2.obsm:
        raise KeyError(f"Both SCC slices require obsm['{feature_key}'].")
    pairs, rate, rate1, rate2, mnn_cells1, mnn_cells2 = calculate_mnn(
        adata1.obsm[feature_key], adata2.obsm[feature_key], k,
    )
    result = {
        "cells": (adata1.n_obs, adata2.n_obs),
        "mnn_pairs": pairs,
        "mnn_cells": (mnn_cells1, mnn_cells2),
        "mnn_rate": rate,
        "mnn_rate_per_slice": (rate1, rate2),
    }
    print("SCC full-slice MNN")
    print(f"SCC1 spots: {adata1.n_obs:,}")
    print(f"SCC2 spots: {adata2.n_obs:,}")
    print(f"MNN pairs: {pairs:,}")
    print(f"SCC1 rate: {rate1:.4f}")
    print(f"SCC2 rate: {rate2:.4f}")
    print(f"Combined rate: {rate:.4f}")
    return result


def plot_full_slice_pair(
    adata_list,
    he_images,
    section_ids,
    mnn_result,
    save_path,
    coordinate_key="image_coor",
    point_size=8,
):
    fig = plt.figure(figsize=(10.5, 4.2))
    grid = fig.add_gridspec(1, 3, width_ratios=(1, 1, 0.46), wspace=0.20)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    info_ax = fig.add_subplot(grid[0, 2])
    for adata, image, section_id, ax in zip(adata_list, he_images, section_ids, axes):

        coords = np.asarray(adata.obsm[coordinate_key])[:, :2]
        height, width = image.shape[:2]
        image_step = max(1, int(np.ceil(max(height, width) / 3500)))
        ax.imshow(
            image[::image_step, ::image_step], extent=(0, width, height, 0),
            alpha=0.55, rasterized=True,
        )
        ax.scatter(
            coords[:, 0], coords[:, 1], s=point_size,
            color="#3A264C", linewidths=0, alpha=0.85, rasterized=True,
        )
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.set_aspect("equal")
        ax.set_title(f"SCC {section_id} (n={adata.n_obs:,})")
        ax.set_xlabel("Spatial1")
        ax.set_ylabel("Spatial2")
        ax.tick_params(labelsize=8)
        ax.grid(False)
    info_ax.axis("off")
    info_ax.legend(
        handles=[Line2D([0], [0], marker="o", linestyle="", markersize=7,
                        markerfacecolor="#2C7FB8", markeredgecolor="none",
                        label="Spatial spots")],
        loc="upper left", frameon=False, fontsize=9,
    )
    info_ax.text(
        0.03, 0.70,
        f"Full-slice MNN (k=5)\n"
        f"{section_ids[0]} spots: {mnn_result['cells'][0]:,}\n"
        f"{section_ids[1]} spots: {mnn_result['cells'][1]:,}\n"
        f"MNN pairs: {mnn_result['mnn_pairs']:,}\n"
        f"{section_ids[0]} rate: {mnn_result['mnn_rate_per_slice'][0]:.3f}\n"
        f"{section_ids[1]} rate: {mnn_result['mnn_rate_per_slice'][1]:.3f}\n"
        f"Combined rate: {mnn_result['mnn_rate']:.3f}",
        transform=info_ax.transAxes, ha="left", va="top",
        fontsize=9, linespacing=1.45,
    )
    output_dir = os.path.dirname(save_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    figure_base = os.path.splitext(save_path)[0]
    fig.savefig(figure_base + ".pdf", bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)


def plot_mnn_fisher_comparison(overlap_result, distant_result, save_path):
    overlap_total = sum(overlap_result["center_cells"])
    distant_total = sum(distant_result["cells"])
    overlap_positive = sum(overlap_result["mnn_cells"])
    distant_positive = sum(distant_result["mnn_cells"])
    table = [
        [overlap_positive, overlap_total - overlap_positive],
        [distant_positive, distant_total - distant_positive],
    ]
    p_value = fisher_exact(table, alternative="two-sided")[1]
    rate_groups = [
        100 * np.asarray(overlap_result["mnn_rate_per_slice"]),
        100 * np.asarray(distant_result["mnn_rate_per_slice"]),
    ]
    fig, ax = plt.subplots(figsize=(3.6, 4.1))
    boxes = ax.boxplot(
        rate_groups, widths=0.55, patch_artist=True, showfliers=False,
        medianprops={"color": "black", "linewidth": 1.3},
        whiskerprops={"linewidth": 1.0}, capprops={"linewidth": 1.0},
    )
    colors = ["#2C7FB8", "#E67E22"]
    for box, color in zip(boxes["boxes"], colors):
        box.set(facecolor=color, edgecolor=color, alpha=0.75)
    for x, values in enumerate(rate_groups, start=1):
        offsets = np.linspace(-0.06, 0.06, len(values))
        ax.scatter(x + offsets, values, s=28, facecolor="white",
                   edgecolor="black", linewidth=0.7, zorder=3)

    all_rates = np.concatenate(rate_groups)
    value_range = max(float(np.ptp(all_rates)), 5.0)
    bracket_y = float(all_rates.max()) + 0.22 * value_range
    bracket_h = 0.08 * value_range
    ax.plot([1, 1, 2, 2], [bracket_y, bracket_y + bracket_h,
                            bracket_y + bracket_h, bracket_y], color="black", linewidth=1.0)
    if p_value == 0:
        p_label = r"$P < 10^{-300}$"
    elif p_value < 0.001:
        p_label = rf"$P = {p_value:.2e}$"
    else:
        p_label = rf"$P = {p_value:.3f}$"
    ax.text(1.5, bracket_y + bracket_h, p_label, ha="center", va="bottom", fontsize=9)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Overlapping\n(HBC)", "Distant\n(SCC)"])
    ax.set_ylabel("MNN-positive cells/spots (%)")
    lower = max(0, float(all_rates.min()) - 0.25 * value_range)
    ax.set_ylim(lower, bracket_y + 0.40 * value_range)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    output_dir = os.path.dirname(save_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    figure_base = os.path.splitext(save_path)[0]
    fig.savefig(figure_base + ".pdf", bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)
    print("Fisher exact test table:", table)
    print(f"Fisher exact-test P value: {p_value:.6e}")
    return p_value


def plot_mnn_combined_comparison(non_overlap_result, overlap_result, distant_result, save_path):
    """在同一个坐标系中比较 non-overlapping、overlapping 和 distant。"""
    distant_total = sum(distant_result["cells"])
    distant_positive = sum(distant_result["mnn_cells"])
    p_values = []
    for result in [non_overlap_result, overlap_result]:
        total = sum(result["center_cells"])
        positive = sum(result["mnn_cells"])
        table = [[positive, total - positive],
                 [distant_positive, distant_total - distant_positive]]
        p_values.append(fisher_exact(table, alternative="two-sided")[1])

    rates = [overlap_result["mnn_rate"], non_overlap_result["mnn_rate"],
             distant_result["mnn_rate"]]
    fig, ax = plt.subplots(figsize=(6.3, 4.0))
    bars = ax.bar([0, 1, 2], rates, width=0.62,
                  color=["#2C7FB8", "#2C7FB8", "#3D294F"],
                  edgecolor="black", linewidth=0.9)
    for bar, value in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, value,
                f"{value:.2f}", ha="center", va="bottom", fontsize=9)

    value_range = max(max(rates) - min(rates), 0.05)
    bracket_specs = [(1, 2, p_values[0], 0.18), (0, 2, p_values[1], 0.58)]
    for x1, x2, p_value, offset in bracket_specs:
        y = max(rates) + offset * value_range
        h = 0.07 * value_range
        ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="black", linewidth=1.1)
        p_label = f"P={p_value:.2E}" if p_value >= 1e-300 else "P<1E-300"
        ax.text((x1 + x2) / 2, y + h, p_label, ha="center", va="bottom", fontsize=9)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Overlapping", "Non-overlapping", "Distant"])
    ax.set_ylabel("MNN")
    ax.set_ylim(max(0, min(rates) - 0.06), max(rates) + 0.92 * value_range)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()

    output_dir = os.path.dirname(save_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    figure_base = os.path.splitext(save_path)[0]
    fig.savefig(figure_base + ".pdf", bbox_inches="tight", dpi=300, facecolor="white")
    fig.savefig(figure_base + ".png", bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Non-overlapping vs distant Fisher P: {p_values[0]:.6e}")
    print(f"Overlapping vs distant Fisher P: {p_values[1]:.6e}")
    return tuple(p_values)


def plot_overlap_regions(
    adata_list,
    he_images,
    overlap_rois,
    save_path,
    coordinate_key="image_coor",
    feature_key="he",
    window_fractions=((0.4, 0.6, 0.35, 0.65), (0.4, 0.6, 0.35, 0.65)),
    mnn_k=5,
    point_size=0.7,
):
    if len(adata_list) != 2 or len(he_images) != 2 or len(overlap_rois) != 2:
        raise ValueError("Two slices, two H&E images and two overlap ROIs are required.")
    if len(window_fractions) != 2:
        raise ValueError("Two window fractions are required.")
    center_rois = [
        window_from_overlap(roi, fractions)
        for roi, fractions in zip(overlap_rois, window_fractions)
    ]
    coords_list = []
    overlap_masks = []
    center_masks = []
    for index, (adata, roi, window) in enumerate(zip(adata_list, overlap_rois, center_rois), start=1):
        if coordinate_key not in adata.obsm or feature_key not in adata.obsm:
            raise KeyError(f"Slice {index} requires obsm['{coordinate_key}'] and obsm['{feature_key}'].")
        coords = np.asarray(adata.obsm[coordinate_key])[:, :2]
        xmin, xmax, ymin, ymax = roi
        wxmin, wxmax, wymin, wymax = window
        overlap_mask = (
            (coords[:, 0] >= xmin) & (coords[:, 0] <= xmax)
            & (coords[:, 1] >= ymin) & (coords[:, 1] <= ymax)
        )
        center_mask = (
            (coords[:, 0] >= wxmin) & (coords[:, 0] <= wxmax)
            & (coords[:, 1] >= wymin) & (coords[:, 1] <= wymax)
        )
        if not overlap_mask.any() or not center_mask.any():
            raise ValueError(f"The overlap or center ROI for Slice {index} contains no cells.")
        coords_list.append(coords)
        overlap_masks.append(overlap_mask)
        center_masks.append(center_mask)

    features1 = adata_list[0].obsm[feature_key][center_masks[0]]
    features2 = adata_list[1].obsm[feature_key][center_masks[1]]
    mnn_pairs, mnn_rate, mnn_rate1, mnn_rate2, mnn_cells1, mnn_cells2 = calculate_mnn(
        features1, features2, mnn_k,
    )

    fig = plt.figure(figsize=(12, 7))
    grid = fig.add_gridspec(2, 3, width_ratios=(1, 1, 0.48), hspace=0.34, wspace=0.18)
    full_axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    zoom_axes = [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]
    info_ax = fig.add_subplot(grid[:, 2])

    for index, (image, coords, overlap_mask, center_mask, window, full_ax, zoom_ax) in enumerate(
        zip(he_images, coords_list, overlap_masks, center_masks,
            center_rois, full_axes, zoom_axes), start=1
    ):
        height, width = image.shape[:2]
        image_step = max(1, int(np.ceil(max(height, width) / 3500)))
        full_ax.imshow(
            image[::image_step, ::image_step],
            extent=(0, width, height, 0),
            alpha=0.32,
            rasterized=True,
        )
        full_ax.scatter(
            coords[:, 0], coords[:, 1],
            s=point_size, color="#FFA31A", linewidths=0, rasterized=True,
        )
        full_ax.scatter(
            coords[overlap_mask, 0], coords[overlap_mask, 1],
            s=point_size, color="#2C7FB8", linewidths=0, rasterized=True,
        )
        wxmin, wxmax, wymin, wymax = window
        full_ax.add_patch(Rectangle(
            (wxmin, wymin), wxmax - wxmin, wymax - wymin,
            fill=False, edgecolor="#E53935", linewidth=1.5, linestyle="--",
        ))
        full_ax.set_xlim(0, width)
        full_ax.set_ylim(height, 0)
        full_ax.set_aspect("equal")
        full_ax.set_title(f"Slice {index}")
        full_ax.set_xlabel("Spatial1")
        full_ax.set_ylabel("Spatial2")
        full_ax.tick_params(labelsize=7)
        full_ax.grid(False)

        x0 = max(0, int(np.floor(wxmin)))
        x1 = min(width, int(np.ceil(wxmax)))
        y0 = max(0, int(np.floor(wymin)))
        y1 = min(height, int(np.ceil(wymax)))
        crop = image[y0:y1, x0:x1]
        crop_step = max(1, int(np.ceil(max(crop.shape[:2]) / 1800)))
        zoom_ax.imshow(
            crop[::crop_step, ::crop_step], extent=(x0, x1, y1, y0),
            alpha=0.50, rasterized=True,
        )
        zoom_ax.scatter(
            coords[center_mask, 0], coords[center_mask, 1],
            s=point_size * 2, color="#2C7FB8", linewidths=0, rasterized=True,
        )
        zoom_ax.set_xlim(wxmin, wxmax)
        zoom_ax.set_ylim(wymax, wymin)
        zoom_ax.set_aspect("equal")
        zoom_ax.set_title(f"Central window of Slice {index} (n={center_mask.sum():,})")
        zoom_ax.set_xlabel("Spatial1")
        zoom_ax.set_ylabel("Spatial2")
        zoom_ax.tick_params(labelsize=7)
        zoom_ax.grid(False)

    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=7,
               markerfacecolor="#2C7FB8", markeredgecolor="none",
               label="Largest overlapping area"),
        Line2D([0], [0], marker="o", linestyle="", markersize=7,
               markerfacecolor="#FFA31A", markeredgecolor="none",
               label="Raw sequencing FOV"),
        Line2D([0], [0], color="#E53935", linewidth=1.5, linestyle="--",
               label="Central window"),
    ]
    info_ax.axis("off")
    info_ax.legend(handles=legend_handles, loc="upper left", frameon=False, fontsize=9)
    info_ax.text(
        0.02, 0.58,
        f"Central-window cells\n"
        f"Slice 1: {center_masks[0].sum():,}\n"
        f"Slice 2: {center_masks[1].sum():,}\n\n"
        f"MNN (k={mnn_k}, H&E features)\n"
        f"Pairs: {mnn_pairs:,}\n"
        f"Slice 1 rate: {mnn_rate1:.3f}\n"
        f"Slice 2 rate: {mnn_rate2:.3f}\n"
        f"Combined rate: {mnn_rate:.3f}",
        transform=info_ax.transAxes, ha="left", va="top",
        fontsize=9, linespacing=1.45,
    )
    output_dir = os.path.dirname(save_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    figure_base = os.path.splitext(save_path)[0]
    fig.savefig(figure_base + ".pdf", bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Slice 1 center cells: {center_masks[0].sum():,}")
    print(f"Slice 2 center cells: {center_masks[1].sum():,}")
    print(f"MNN pairs: {mnn_pairs:,}, combined MNN cell rate: {mnn_rate:.4f}")
    return {
        "center_cells": (int(center_masks[0].sum()), int(center_masks[1].sum())),
        "mnn_pairs": mnn_pairs,
        "mnn_cells": (mnn_cells1, mnn_cells2),
        "mnn_rate": mnn_rate,
        "mnn_rate_per_slice": (mnn_rate1, mnn_rate2),
    }
