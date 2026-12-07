import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch


def plot_region_ot_trace(adata_list, adata2_gt, panelA1, panelA2, t0_reverse_topk, t1_topk, gene_name, he1_path, he2_path, save_path, target_zoom_roi, roi_k=5, full_spot_size=7, zoom_spot_size=25):
    def to_numpy(x):
        if hasattr(x, "detach"):
            x = x.detach().cpu().numpy()
        elif hasattr(x, "toarray"):
            x = x.toarray()
        return np.asarray(x)
    t0_reverse = to_numpy(t0_reverse_topk).squeeze()
    t1 = to_numpy(t1_topk).squeeze()
    panelA1 = to_numpy(panelA1)
    panelA2 = to_numpy(panelA2)
    source_gene_idx = adata_list[0].var_names.get_loc(gene_name)
    gene_idx2 = np.where(adata2_gt.var_names == gene_name)[0][0]
    source_expression = panelA1[:, source_gene_idx].ravel()
    # 与单独可视化完全相同：使用最终平滑结果panelA2
    target_expression = panelA2[:, gene_idx2].ravel()
    # 与单独可视化完全相同：从adata2_gt读取真实表达
    true_expression = adata2_gt.layers["X_arr"][:, gene_idx2]
    true_expression = to_numpy(true_expression).ravel()
    coords1 = np.asarray(adata_list[0].obsm["image_coor"])[:, :2]
    coords2 = np.asarray(adata_list[1].obsm["image_coor"])[:, :2]
    # 只处理H&E图片，不改变spot坐标
    he1 = np.flipud(np.rot90(plt.imread(he1_path), k=1))
    he2 = np.flipud(np.rot90(plt.imread(he2_path), k=1))
    x_min, x_max, y_min, y_max = target_zoom_roi
    zoom_mask = ( (coords2[:, 0] >= x_min) & (coords2[:, 0] <= x_max) & (coords2[:, 1] >= y_min) & (coords2[:, 1] <= y_max) )
    zoom_indices = np.where(zoom_mask)[0]
    # 在放大区域中选择最终预测表达最高的spots
    order = np.argsort(target_expression[zoom_indices])[::-1]
    target_indices = zoom_indices[order[:min(roi_k, len(zoom_indices))]]
    t1_gene = t1 * source_expression[None, :]
    best_source_for_h1 = np.argmax(t1_gene, axis=1)
    best_source_weight = np.max(t1_gene, axis=1)
    paths = []
    for target_idx in target_indices:
        h1_score = t0_reverse[target_idx] * best_source_weight
        middle_idx = int(np.argmax(h1_score))
        source_idx = int(best_source_for_h1[middle_idx])
        gamma_hs = float(t1[middle_idx, source_idx])
        gamma_hh = float(t0_reverse[target_idx, middle_idx])
        paths.append({ "source_idx": source_idx, "middle_idx": middle_idx, "target_idx": int(target_idx), "source_spot": str(adata_list[0].obs_names[source_idx]), "middle_spot": str(adata_list[0].obs_names[middle_idx]), "target_spot": str(adata_list[1].obs_names[target_idx]), "gamma_hs": gamma_hs, "gamma_hh": gamma_hh, "source_expression": float(source_expression[source_idx]), "target_expression": float(target_expression[target_idx]), "contribution": gamma_hh * gamma_hs * float(source_expression[source_idx]), "gene": gene_name, })
    path_df = pd.DataFrame(paths)
    source_indices = path_df["source_idx"].astype(int).to_numpy()
    middle_indices = path_df["middle_idx"].astype(int).to_numpy()
    # 五个红框使用完全相同的宽度和高度
    box_width = x_max - x_min
    box_height = y_max - y_min
    source_center = coords1[source_indices].mean(axis=0)
    middle_center = coords1[middle_indices].mean(axis=0)
    source_zoom_box = ( source_center[0] - box_width / 2, source_center[0] + box_width / 2, source_center[1] - box_height / 2, source_center[1] + box_height / 2, )
    middle_zoom_box = ( middle_center[0] - box_width / 2, middle_center[0] + box_width / 2, middle_center[1] - box_height / 2, middle_center[1] + box_height / 2, )
    target_zoom_box = target_zoom_roi
    zoom_boxes = [ source_zoom_box, middle_zoom_box, target_zoom_box, target_zoom_box, target_zoom_box, ]
    save_base = os.path.splitext(save_path)[0]
    save_dir = os.path.dirname(save_base)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    path_df.to_csv(save_base + ".csv", index=False)
    # 三种表达分别使用自己的颜色范围
    source_vmin = source_expression.min()
    source_vmax = source_expression.max()
    # 与单独预测MGP图完全一致
    pred_vmin = target_expression.min()
    pred_vmax = target_expression.max()
    # 与单独GT MGP图完全一致
    gt_vmin = true_expression.min()
    gt_vmax = true_expression.max()
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "none"
    fig, axes = plt.subplots( 2, 5, figsize=(21, 9), gridspec_kw={"height_ratios": [0.58, 1.42]}, )
    fig.subplots_adjust( left=0.025, right=0.985, top=0.91, bottom=0.06, wspace=0.08, hspace=0.05, )
    full_axes = axes[0]
    zoom_axes = axes[1]
    # 第一行：完整切片
    full_axes[0].scatter( coords1[:, 0], coords1[:, 1], c=source_expression, cmap="turbo", s=full_spot_size, vmin=source_vmin, vmax=source_vmax, edgecolors="none", )
    full_axes[0].set_title( rf"$S^{{[1]}}$: observed {gene_name}", fontsize=12, )
    full_axes[1].imshow( he1, origin="upper", )
    full_axes[1].set_title( r"H\&E$_1$", fontsize=12, )
    full_axes[2].imshow( he2, origin="upper", )
    full_axes[2].set_title( r"H\&E$_2$", fontsize=12, )
    # 与单独预测MGP图完全相同的颜色设置
    full_axes[3].scatter( coords2[:, 0], coords2[:, 1], c=target_expression, cmap="turbo", s=full_spot_size, vmin=pred_vmin, vmax=pred_vmax, edgecolors="none", )
    full_axes[3].set_title( rf"$\widehat{{S}}^{{[2]}}$: predicted {gene_name}", fontsize=12, )
    # 与单独GT MGP图完全相同的颜色设置
    full_axes[4].scatter( coords2[:, 0], coords2[:, 1], c=true_expression, cmap="turbo", s=full_spot_size, vmin=gt_vmin, vmax=gt_vmax, edgecolors="none", )
    full_axes[4].set_title( rf"$S_{{GT}}^{{[2]}}$: ground truth {gene_name}", fontsize=12, )
    for ax, coords in zip( [full_axes[0], full_axes[3], full_axes[4]], [coords1, coords2, coords2], ):
        x_padding = 0.02 * np.ptp(coords[:, 0])
        y_padding = 0.02 * np.ptp(coords[:, 1])
        ax.set_xlim( coords[:, 0].min() - x_padding, coords[:, 0].max() + x_padding, )
        ax.set_ylim( coords[:, 1].max() + y_padding, coords[:, 1].min() - y_padding, )
        ax.set_aspect(1)
        ax.axis("off")
    full_axes[1].axis("off")
    full_axes[2].axis("off")
    # 第一行红框
    for ax, box in zip(full_axes, zoom_boxes):
        bx_min, bx_max, by_min, by_max = box
        rectangle = Rectangle( (bx_min, by_min), bx_max - bx_min, by_max - by_min, facecolor="none", edgecolor="#E64B35", linewidth=1.8, zorder=10, )
        ax.add_patch(rectangle)
    # 第二行：放大区域
    zoom_axes[0].scatter( coords1[:, 0], coords1[:, 1], c=source_expression, cmap="turbo", s=zoom_spot_size, vmin=source_vmin, vmax=source_vmax, edgecolors="none", )
    zoom_axes[1].imshow( he1, origin="upper", )
    zoom_axes[1].scatter( coords1[:, 0], coords1[:, 1], s=3, facecolors="none", edgecolors="white", linewidths=0.2, alpha=0.25, )
    zoom_axes[2].imshow( he2, origin="upper", )
    zoom_axes[2].scatter( coords2[:, 0], coords2[:, 1], s=3, facecolors="none", edgecolors="white", linewidths=0.2, alpha=0.25, )
    # 与单独预测MGP图使用相同颜色范围
    zoom_axes[3].scatter( coords2[:, 0], coords2[:, 1], c=target_expression, cmap="turbo", s=zoom_spot_size, vmin=pred_vmin, vmax=pred_vmax, edgecolors="none", )
    # 与单独GT MGP图使用相同颜色范围
    zoom_axes[4].scatter( coords2[:, 0], coords2[:, 1], c=true_expression, cmap="turbo", s=zoom_spot_size, vmin=gt_vmin, vmax=gt_vmax, edgecolors="none", )
    for ax, box in zip(zoom_axes, zoom_boxes):
        bx_min, bx_max, by_min, by_max = box
        ax.set_xlim(bx_min, bx_max)
        ax.set_ylim(by_max, by_min)
        ax.set_aspect(1)
        ax.axis("off")
    path_colors = [ "#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00", ]
    ring_size = zoom_spot_size + 15
    ring_linewidth = 1.0
    # 标出映射spots
    for i, row in path_df.iterrows():
        source_idx = int(row["source_idx"])
        middle_idx = int(row["middle_idx"])
        target_idx = int(row["target_idx"])
        color = path_colors[i % len(path_colors)]
        zoom_axes[0].scatter( coords1[source_idx, 0], coords1[source_idx, 1], s=ring_size, facecolors="none", edgecolors=color, linewidths=ring_linewidth, zorder=11, )
        zoom_axes[1].scatter( coords1[middle_idx, 0], coords1[middle_idx, 1], s=ring_size, facecolors="none", edgecolors=color, linewidths=ring_linewidth, zorder=11, )
        zoom_axes[2].scatter( coords2[target_idx, 0], coords2[target_idx, 1], s=ring_size, facecolors="none", edgecolors=color, linewidths=ring_linewidth, zorder=11, )
        zoom_axes[3].scatter( coords2[target_idx, 0], coords2[target_idx, 1], s=ring_size, facecolors="none", edgecolors=color, linewidths=ring_linewidth, zorder=11, )
        zoom_axes[4].scatter( coords2[target_idx, 0], coords2[target_idx, 1], s=ring_size, facecolors="none", edgecolors=color, linewidths=ring_linewidth, zorder=11, )
    fig.text( 0.012, 0.73, "Full view", rotation=90, va="center", ha="center", fontsize=11, )
    fig.text( 0.012, 0.35, "Enlarged region", rotation=90, va="center", ha="center", fontsize=12, )
    fig.suptitle( rf"Regional OT provenance for {gene_name}", fontsize=15, y=0.975, )
    fig.canvas.draw()
    # 绘制彩色虚线路径
    for i, row in path_df.iterrows():
        source_idx = int(row["source_idx"])
        middle_idx = int(row["middle_idx"])
        target_idx = int(row["target_idx"])
        color = path_colors[i % len(path_colors)]
        connections = [ ( zoom_axes[0], zoom_axes[1], coords1[source_idx], coords1[middle_idx], ), ( zoom_axes[1], zoom_axes[2], coords1[middle_idx], coords2[target_idx], ), ( zoom_axes[2], zoom_axes[3], coords2[target_idx], coords2[target_idx], ), ]
        for ax_a, ax_b, point_a, point_b in connections:
            line = ConnectionPatch( xyA=point_a, xyB=point_b, coordsA="data", coordsB="data", axesA=ax_a, axesB=ax_b, arrowstyle="-", linestyle=(0, (4, 3)), linewidth=1.8, color=color, alpha=1, clip_on=False, zorder=6, )
            fig.add_artist(line)
    plt.savefig(save_base + ".pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)
    return path_df
