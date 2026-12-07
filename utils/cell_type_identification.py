import os
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from matplotlib import pyplot as plt
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from tqdm.auto import tqdm


def to_numpy(x):
    if sparse.issparse(x):
        return x.toarray().astype(np.float32)
    return np.asarray(x, dtype=np.float32)


class CellTypeMLP(torch.nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.layers = torch.nn.Sequential(torch.nn.Linear(input_dim, 128), torch.nn.LeakyReLU(0.1), torch.nn.Linear(128, 64), torch.nn.LeakyReLU(0.1), torch.nn.Linear(64, num_classes), torch.nn.Softmax(dim=1))

    def forward(self, x):
        return self.layers(x)


class FocalLoss(torch.nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, probabilities, targets):
        target_probability = probabilities[torch.arange(targets.shape[0], device=targets.device), targets].clamp_min(1e-8)
        return (-((1.0 - target_probability) ** self.gamma) * torch.log(target_probability)).mean()


def balanced_batches(features, labels, batch_size, noise_scale, rng):

    classes = np.unique(labels)
    samples_per_class = max(1, batch_size // len(classes))
    class_indices = {cell_type: np.where(labels == cell_type)[0] for cell_type in classes}
    largest_class = max(len(indices) for indices in class_indices.values())
    batch_count = int(np.ceil(largest_class / samples_per_class))
    for _ in range(batch_count):
        batch_features, batch_labels = [], []
        for cell_type, indices in class_indices.items():
            selected = rng.choice(indices, size=samples_per_class, replace=len(indices) < samples_per_class)
            class_features = features[selected].copy()
            if len(indices) < largest_class:
                class_features += rng.normal(0, noise_scale, class_features.shape).astype(np.float32)
            batch_features.append(class_features)
            batch_labels.append(np.full(samples_per_class, cell_type, dtype=np.int64))
        batch_features = np.concatenate(batch_features)
        batch_labels = np.concatenate(batch_labels)
        order = rng.permutation(len(batch_labels))
        yield batch_features[order], batch_labels[order]


def train_slice1_predict_slice2(source_expression, source_labels, target_expression, target_labels, n_splits=10, epochs=50, batch_size=10000, noise_scale=0.001, seed=42, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    pca = PCA(n_components=50, svd_solver='randomized', random_state=seed)
    start = perf_counter()
    combined = pca.fit_transform(np.concatenate([source_expression, target_expression])).astype(np.float32)

    source_features = combined[:len(source_expression)]
    target_features = torch.from_numpy(combined[len(source_expression):]).to(device)
    print(f'Joint PCA finished in {perf_counter() - start:.1f} s')
    label_encoder = LabelEncoder()
    source_labels_encoded = label_encoder.fit_transform(source_labels)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_acc = []
    target_probability_sum = np.zeros((len(target_labels), len(label_encoder.classes_)), dtype=np.float32)

    for fold, (train_index, validation_index) in enumerate(splitter.split(source_features, source_labels_encoded), start=1):
        train_x = source_features[train_index]
        train_y = source_labels_encoded[train_index]
        validation_x = torch.from_numpy(source_features[validation_index]).to(device)
        validation_y = source_labels_encoded[validation_index]

        torch.manual_seed(seed + fold)
        torch.cuda.manual_seed_all(seed + fold)

        model = CellTypeMLP(50, len(label_encoder.classes_)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0)
        criterion = FocalLoss(gamma=8.0)
        best_validation_acc, best_state = -1.0, None
        epoch_bar = tqdm(range(epochs), desc=f'Fold {fold}/{n_splits}', unit='epoch')

        for epoch in epoch_bar:
            model.train()
            rng = np.random.default_rng(seed + fold * epochs + epoch)
            total_loss, batch_count = 0.0, 0

            for batch_x, batch_y in balanced_batches(train_x, train_y, batch_size, noise_scale, rng):
                batch_x = torch.from_numpy(batch_x).to(device)
                batch_y = torch.from_numpy(batch_y).long().to(device)
                optimizer.zero_grad()
                loss = criterion(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                batch_count += 1
            model.eval()

            with torch.no_grad():

                validation_prediction = model(validation_x).argmax(1).cpu().numpy()
            validation_acc = accuracy_score(validation_y, validation_prediction)

            if validation_acc > best_validation_acc:
                best_validation_acc = validation_acc
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epoch_bar.set_postfix(loss=f'{total_loss / max(batch_count, 1):.4f}', best=f'{best_validation_acc:.4f}')

        model.load_state_dict(best_state)
        model.eval()

        with torch.no_grad():

            target_probability = model(target_features).cpu().numpy()
        target_prediction = label_encoder.inverse_transform(target_probability.argmax(1))
        target_acc = accuracy_score(target_labels, target_prediction)
        fold_acc.append(target_acc)
        target_probability_sum += target_probability
        print(f'Fold {fold}: Slice1 validation ACC={best_validation_acc:.4f}, Slice2 ACC={target_acc:.4f}')

    fold_acc = np.asarray(fold_acc, dtype=np.float32)
    target_probability = target_probability_sum / n_splits
    target_prediction = label_encoder.inverse_transform(target_probability.argmax(1))
    ensemble_acc = accuracy_score(target_labels, target_prediction)

    return fold_acc, ensemble_acc, target_prediction, target_probability, label_encoder.classes_

reference_colors = {
    'Stromal': '#6B6ECF',
    'Invasive_Tumor': '#F7B6D2',
    'DCIS_1': '#7B4173',
    'DCIS_2': '#D6616B',
    'Endothelial': '#C49C94',
    'Macrophages_1': '#FF7F0E',
    'Macrophages_2': '#FFBB78',
    'Myoepi_ACTA2+': '#EEDD82',
    'Myoepi_KRT15+': '#FFD700',
    'B_Cells': '#66CD00',
    'CD8+_T_Cells': '#9ACD32',
    'CD4+_T_Cells': '#B3EE3A',
    'Prolif_Invasive_Tumor': '#CD3278',
    'Perivascular-Like': '#AA40FC',
    'LAMP3+_DCs': '#1F77B4',
    'IRF7+_DCs': '#17BECF',
    'Mast_Cells': '#279E68',
}


def evaluate_cell_type_transfer(source_expression, source_labels, target_expression, target_labels,
                                source_name, target_name, output_dir, output_prefix,
                                target_barcodes=None, target_coordinates=None, target_image=None,
                                palette=None, crop_padding=None, point_size=2.0, device=None,
                                n_splits=10, epochs=50, batch_size=10000, noise_scale=0.001, gamma=8,
                                n_components=50, seed=42, method_name=None):
    """Train on one slice, predict another slice, and save cell-type metrics/results."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device is None else device
    source_expression = to_numpy(source_expression)
    target_expression = to_numpy(target_expression)
    source_labels = np.asarray(source_labels).astype(str)
    target_labels = np.asarray(target_labels).astype(str)

    pca_dim = min(n_components, source_expression.shape[1], len(source_expression) - 1)
    start = perf_counter()
    pca = PCA(n_components=pca_dim, svd_solver='randomized', random_state=seed)
    source_features = pca.fit_transform(source_expression).astype(np.float32)
    target_features = torch.from_numpy(pca.transform(target_expression).astype(np.float32)).to(device)
    print(f'Source-fitted PCA finished in {perf_counter() - start:.1f} s')

    label_encoder = LabelEncoder()
    source_labels_encoded = label_encoder.fit_transform(source_labels)
    smallest_class = np.bincount(source_labels_encoded).min()
    actual_splits = min(n_splits, int(smallest_class))
    splitter = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=seed)
    fold_acc = []
    fold_balanced_acc = []
    target_probability_sum = np.zeros((len(target_labels), len(label_encoder.classes_)), dtype=np.float32)

    for fold, (train_index, validation_index) in enumerate(splitter.split(source_features, source_labels_encoded), start=1):
        train_x, train_y = source_features[train_index], source_labels_encoded[train_index]
        validation_x = torch.from_numpy(source_features[validation_index]).to(device)
        validation_y = source_labels_encoded[validation_index]
        torch.manual_seed(seed + fold)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + fold)
        model = CellTypeMLP(pca_dim, len(label_encoder.classes_)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = FocalLoss(gamma=gamma)
        best_validation_acc, best_state = -1.0, None
        epoch_bar = tqdm(range(epochs), desc=f'{source_name} -> {target_name}, fold {fold}/{actual_splits}', unit='epoch')
        for epoch in epoch_bar:
            model.train()
            rng = np.random.default_rng(seed + fold * epochs + epoch)
            total_loss, batch_count = 0.0, 0
            for batch_x, batch_y in balanced_batches(train_x, train_y, batch_size, noise_scale, rng):
                batch_x = torch.from_numpy(batch_x).to(device)
                batch_y = torch.from_numpy(batch_y).long().to(device)
                optimizer.zero_grad()
                loss = criterion(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                batch_count += 1
            model.eval()
            with torch.no_grad():
                validation_prediction = model(validation_x).argmax(1).cpu().numpy()
            validation_acc = accuracy_score(validation_y, validation_prediction)
            if validation_acc > best_validation_acc:
                best_validation_acc = validation_acc
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epoch_bar.set_postfix(loss=f'{total_loss / max(batch_count, 1):.4f}', best=f'{best_validation_acc:.4f}')

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            target_probability = model(target_features).cpu().numpy()
        target_prediction = label_encoder.inverse_transform(target_probability.argmax(1))
        target_acc = accuracy_score(target_labels, target_prediction)
        target_balanced_acc = balanced_accuracy_score(target_labels, target_prediction)
        fold_acc.append(target_acc)
        fold_balanced_acc.append(target_balanced_acc)
        target_probability_sum += target_probability
        print(f'Fold {fold}: {source_name} validation ACC={best_validation_acc:.4f}, {target_name} ACC={target_acc:.4f}, BACC={target_balanced_acc:.4f}')

    fold_acc = np.asarray(fold_acc, dtype=np.float32)
    fold_balanced_acc = np.asarray(fold_balanced_acc, dtype=np.float32)
    target_probability = target_probability_sum / actual_splits
    target_prediction = label_encoder.inverse_transform(target_probability.argmax(1))
    ensemble_acc = accuracy_score(target_labels, target_prediction)
    ensemble_balanced_acc = balanced_accuracy_score(target_labels, target_prediction)
    ensemble_macro_f1 = f1_score(target_labels, target_prediction, average='macro')
    os.makedirs(output_dir, exist_ok=True)
    output_dir = output_dir.rstrip('/\\') + '/'
    pd.DataFrame({'fold': np.arange(1, actual_splits + 1), 'acc': fold_acc, 'balanced_acc': fold_balanced_acc}).to_csv(output_dir + output_prefix + '_ACC.csv', index=False)
    pd.DataFrame([{'acc': ensemble_acc, 'balanced_acc': ensemble_balanced_acc, 'macro_f1': ensemble_macro_f1}]).to_csv(output_dir + output_prefix + '_metrics.csv', index=False)
    prediction_data = {'true_cell_type': target_labels, 'predicted_cell_type': target_prediction}
    if target_barcodes is not None:
        prediction_data = {'barcode': np.asarray(target_barcodes), **prediction_data}
    pd.DataFrame(prediction_data).to_csv(output_dir + output_prefix + '_cell_type_prediction.csv', index=False)
    np.savez(output_dir + output_prefix + '_cell_type.npz', fold_acc=fold_acc, fold_balanced_acc=fold_balanced_acc, ensemble_acc=ensemble_acc, ensemble_balanced_acc=ensemble_balanced_acc, ensemble_macro_f1=ensemble_macro_f1, prediction=target_prediction, probabilities=target_probability, classes=label_encoder.classes_, true_labels=target_labels)

    # # 同时保存原始计数和按真实类别归一化的混淆矩阵
    # class_names = label_encoder.classes_.astype(str)
    # confusion = confusion_matrix(target_labels, target_prediction, labels=class_names)
    # confusion_normalized = confusion_matrix(target_labels, target_prediction, labels=class_names, normalize='true')
    # pd.DataFrame(confusion, index=class_names, columns=class_names).to_csv(output_dir + output_prefix + '_confusion_matrix.csv')
    # pd.DataFrame(confusion_normalized, index=class_names, columns=class_names).to_csv(output_dir + output_prefix + '_confusion_matrix_normalized.csv')
    # # 中间为行归一化混淆矩阵，顶部和左侧分别显示预测、真实类别数量
    # n_classes = len(class_names)
    # positions = np.arange(n_classes)
    # fig = plt.figure(figsize=(max(4.5, 0.8 * n_classes + 2), max(4.2, 0.7 * n_classes + 2)), facecolor='white')
    # grid = fig.add_gridspec(2, 2, width_ratios=(1.2, 4), height_ratios=(1.2, 4), hspace=0.05, wspace=0.05)
    # top_axis = fig.add_subplot(grid[0, 1])
    # left_axis = fig.add_subplot(grid[1, 0])
    # matrix_axis = fig.add_subplot(grid[1, 1])
    # predicted_counts = confusion.sum(axis=0)
    # true_counts = confusion.sum(axis=1)
    # count_limit = max(predicted_counts.max(), true_counts.max()) * 1.05
    # top_axis.bar(positions, predicted_counts, width=0.82, color='#EF7468', edgecolor='none')
    # top_axis.set_xlim(-0.5, n_classes - 0.5)
    # top_axis.set_ylim(0, count_limit)
    # top_axis.set_xticks([])
    # top_axis.set_ylabel('Count', fontsize=9)
    # top_axis.set_title(f'{source_name} → {target_name}', fontsize=12)
    # top_axis.grid(False)
    # top_axis.spines[['top', 'right', 'bottom']].set_visible(False)
    # left_axis.barh(positions, true_counts, height=0.82, color='#EF7468', edgecolor='none')
    # left_axis.set_ylim(n_classes - 0.5, -0.5)
    # left_axis.set_xlim(count_limit, 0)
    # left_axis.set_yticks([])
    # left_axis.set_xlabel('Count', fontsize=9)
    # left_axis.grid(False)
    # left_axis.spines[['top', 'left', 'right']].set_visible(False)
    # color_map = plt.get_cmap('Reds')
    # for row in range(n_classes):
    #     for column in range(n_classes):
    #         value = confusion_normalized[row, column]
    #         matrix_axis.add_patch(plt.Rectangle((column - 0.5, row - 0.5), 1, 1,
    #                                              facecolor=color_map(value), edgecolor='none'))
    # matrix_axis.set_xlim(-0.5, n_classes - 0.5)
    # matrix_axis.set_ylim(n_classes - 0.5, -0.5)
    # matrix_axis.set_aspect('equal')
    # matrix_axis.set_xticks(positions, class_names, rotation=35, ha='left', fontsize=9)
    # matrix_axis.xaxis.tick_top()
    # matrix_axis.set_yticks(positions, class_names, fontsize=9)
    # matrix_axis.tick_params(length=0)
    # matrix_axis.set_xlabel('Predicted cell type', fontsize=10)
    # matrix_axis.set_ylabel('True cell type', fontsize=10)
    # matrix_axis.grid(False)
    # for row in range(n_classes):
    #     for column in range(n_classes):
    #         value = confusion_normalized[row, column]
    #         matrix_axis.text(column, row, f'{value:.1%}', ha='center', va='center', fontsize=8,
    #                          color='white' if value > 0.5 else '#6B1E17')
    # for spine in matrix_axis.spines.values():
    #     spine.set_visible(False)
    # fig.savefig(output_dir + output_prefix + '_confusion_matrix.png', dpi=300, bbox_inches='tight', facecolor='white', transparent=False)
    # fig.savefig(output_dir + output_prefix + '_confusion_matrix.pdf', dpi=300, bbox_inches='tight', facecolor='white', transparent=False)
    # # plt.close(fig)
    # plt.show()
    auc_rows = []
    for class_index, cell_type in enumerate(label_encoder.classes_.astype(str)):
        binary_true = (target_labels == cell_type).astype(np.int8)
        auc = roc_auc_score(binary_true, target_probability[:, class_index]) if np.unique(binary_true).size == 2 else np.nan
        auc_rows.append({'method': method_name, 'source': source_name, 'target': target_name, 'cell_type': cell_type, 'auc': auc})
        print(f'{cell_type} AUROC: {auc:.4f}')
    pd.DataFrame(auc_rows).to_csv(output_dir + output_prefix + '_cell_type_AUC.csv', index=False)

    if target_coordinates is not None and target_image is not None:
        coordinates = np.asarray(target_coordinates)
        image = np.asarray(target_image)
        if len(coordinates) != len(target_labels):
            raise ValueError('Target coordinates and labels must have the same length.')
        cell_types = sorted(set(target_labels) | set(target_prediction))
        default_colors = plt.get_cmap('tab20').colors
        palette = {} if palette is None else dict(palette)
        colors = {cell_type: palette.get(cell_type, default_colors[i % len(default_colors)]) for i, cell_type in enumerate(cell_types)}
        if crop_padding is None:
            shown_image, extent = image, None
        else:
            x_min = max(0, int(coordinates[:, 0].min()) - crop_padding)
            x_max = min(image.shape[1], int(coordinates[:, 0].max()) + crop_padding)
            y_min = max(0, int(coordinates[:, 1].min()) - crop_padding)
            y_max = min(image.shape[0], int(coordinates[:, 1].max()) + crop_padding)
            shown_image, extent = image[y_min:y_max, x_min:x_max], (x_min, x_max, y_max, y_min)
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        for axis, shown_labels, title in zip(axes, [target_labels, target_prediction], [f'{target_name} cell-type annotations', f'Prediction from {source_name} (ACC={ensemble_acc:.4f}, BACC={ensemble_balanced_acc:.4f})']):
            axis.imshow(shown_image, extent=extent, alpha=0.42 if extent else 1.0)
            for cell_type in cell_types:
                mask = shown_labels == cell_type
                axis.scatter(coordinates[mask, 0], coordinates[mask, 1], s=point_size, color=colors[cell_type], linewidths=0, alpha=0.9, rasterized=True)
            if extent:
                axis.set_xlim(extent[0], extent[1])
                axis.set_ylim(extent[2], extent[3])
            axis.set_aspect('equal')
            axis.set_title(title, fontsize=14)
            axis.axis('off')
        legend = [Line2D([0], [0], marker='o', linestyle='none', markersize=6, markerfacecolor=colors[cell_type], markeredgewidth=0, label=cell_type) for cell_type in cell_types]
        fig.legend(handles=legend, loc='lower center', ncol=3, frameon=False, fontsize=8)
        fig.subplots_adjust(bottom=0.16, wspace=0.05)
        plt.savefig(output_dir + output_prefix + '_cell_type.pdf', bbox_inches='tight', dpi=300)
        plt.savefig(output_dir + output_prefix + '_cell_type.png', bbox_inches='tight', dpi=300)
        # plt.close(fig)
        plt.show()

    print(f'{source_name} -> {target_name} {actual_splits}-fold ACC: {fold_acc.mean():.4f} +/- {fold_acc.std():.4f}')
    print(f'{source_name} -> {target_name} BACC: {ensemble_balanced_acc:.4f}')
    return {'fold_acc': fold_acc, 'fold_balanced_acc': fold_balanced_acc,
            'ensemble_acc': ensemble_acc, 'ensemble_balanced_acc': ensemble_balanced_acc,
            'ensemble_macro_f1': ensemble_macro_f1, 'prediction': target_prediction,
            'probabilities': target_probability, 'classes': label_encoder.classes_}
