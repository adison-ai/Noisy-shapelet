import os
import sys
import math
import random
from collections import Counter
import numpy as np
import torch
from scipy.io import loadmat, arff
from sklearn.model_selection import train_test_split
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix
from nn_utils import FC_NN, get_loader, train, test


def load_CWRU(test_ratio=0.20, window_size=1200, window_step=600):
    os.makedirs('./data/CWRU', exist_ok=True)

    if (test_ratio - 1.0) > 1e-9:
        print('Invalid split ratio (no training samples). Exiting...')
        exit()
    print('Loading CWRU dataset...')
    dir = './data/CWRU/raw'
    mat_list = [os.path.join(dir, f) for f in os.listdir(dir) if f.endswith('.mat')]

    def generate_cwru_labels(path_list):
        """Generate class labels from CWRU .mat file paths."""
        mapping = {
            "normal": 0, "ir007": 1, "ir014": 2, "ir021": 3, "or007": 4,
            "or014": 5, "or021": 6, "b007": 7, "b014": 8, "b021": 9
        }
        label_list = []
        for path in path_list:
            check_str = path.lower()
            found = False
            for key, value in mapping.items():
                if key in check_str:
                    label_list.append(value)
                    found = True
                    break
            if not found:
                print(f"Warning: No valid class keyword found in path {path}. Exiting...")
                sys.exit(1)
        return label_list

    label_list = generate_cwru_labels(mat_list)

    if not all(isinstance(x, int) and x >= 0 for x in label_list):
        print("Invalid labels detected (non-integer or negative values)!")
        sys.exit(1)
    max_label = max(label_list)
    if set(range(max_label + 1)) != set(label_list):
        print("Missing classes detected in dataset!")
        sys.exit(1)

    all_label = []
    all_chunks = []
    for label in range(len(mat_list)):
        mat_dict = loadmat(mat_list[label])
        mat_data = next(value for key, value in mat_dict.items() if key.endswith('DE_time'))
        window_data = mat_data[np.arange(window_size)[None, :] + np.arange(mat_data.shape[0] - (window_size - 1), step=window_step)[:, None]]
        window_data = np.transpose(window_data, (0, 2, 1))
        all_chunks.append(window_data)
        all_label = all_label + [label_list[label]] * window_data.shape[0]
    all_data = np.concatenate(all_chunks, axis=0)
    print('Loading dataset success!')

    train_data, test_data, train_label, test_label = train_test_split(all_data, all_label, test_size=test_ratio)
    np.save('./data/CWRU/train_data.npy', train_data), np.save('./data/CWRU/train_label.npy', train_label)
    np.save('./data/CWRU/test_data.npy', test_data), np.save('./data/CWRU/test_label.npy', test_label)

    label_counts = dict(Counter(train_label))
    for i in range(len(label_counts)):
        print(f'Class {i}: {label_counts[i]}', end='    ')
    return [train_data, test_data], [train_label, test_label]


def load_HAR():
    os.makedirs('./data/HAR', exist_ok=True)

    def load_HAR_data(data_dir):
        feature_order = ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z",
                         "total_acc_x", "total_acc_y", "total_acc_z"]
        arrays = []
        for key in feature_order:
            fname = [f for f in os.listdir(data_dir) if key in f][0]
            path = os.path.join(data_dir, fname)
            arr = np.loadtxt(path)  # (n, 128)
            arrays.append(arr)
        return np.stack(arrays, axis=1)  # (n, 9, 128)

    train_data = load_HAR_data('./data/HAR/raw/train/Inertial Signals/')
    train_label = np.loadtxt('./data/HAR/raw/train/y_train.txt')
    test_data = load_HAR_data('./data/HAR/raw/test/Inertial Signals/')
    test_label = np.loadtxt('./data/HAR/raw/test/y_test.txt')

    # 类别编号从1-6映射到0-5
    train_label, test_label = train_label.astype(int) - 1, test_label.astype(int) - 1

    np.save('./data/HAR/train_data.npy', train_data), np.save('./data/HAR/train_label.npy', train_label)
    np.save('./data/HAR/test_data.npy', test_data), np.save('./data/HAR/test_label.npy', test_label)

    label_counts = dict(Counter(train_label))
    for i in range(len(label_counts)):
        print(f'Class {i}: {label_counts[i]}', end='    ')
    return [train_data, test_data], [train_label, test_label]


def load_Epilepsy_data():
    """
    Load the Epilepsy dataset (ARFF format) and save as .npy files under ./data/Epilepsy/.
    """
    data_dir = './data/Epilepsy/raw'
    save_root = './data/Epilepsy'

    train_arff = os.path.join(data_dir, 'Epilepsy_TRAIN.arff')
    test_arff = os.path.join(data_dir, 'Epilepsy_TEST.arff')

    if not os.path.exists(train_arff) or not os.path.exists(test_arff):
        raise FileNotFoundError(f'Epilepsy ARFF files not found. Please place them in {data_dir}')

    os.makedirs(save_root, exist_ok=True)

    def _load_arff(path):
        data, _ = arff.loadarff(path)
        X_list, y_list = [], []
        for row in data:
            ts = np.array([np.array(col).tolist() for col in row[0]])
            label = row[1].decode('utf-8') if isinstance(row[1], bytes) else str(row[1])
            X_list.append(ts)
            y_list.append(label)
        X = np.array(X_list)    # (N, C, L)
        X = X.swapaxes(1, 2)    # (N, L, C)
        y = np.array(y_list)
        return X, y

    train_X, train_Y = _load_arff(train_arff)
    test_X, test_Y = _load_arff(test_arff)

    train_X, test_X = np.transpose(train_X, (0, 2, 1)), np.transpose(test_X, (0, 2, 1))

    if train_Y.dtype.kind in {'U', 'S'}:
        le = LabelEncoder()
        le.fit(np.concatenate([train_Y, test_Y]))
        train_Y, test_Y = le.transform(train_Y), le.transform(test_Y)
        print("\n[Epilepsy] Label mapping:")
        for i, class_name in enumerate(le.classes_):
            print(f"    {class_name} -> {i}")

    np.save(os.path.join(save_root, "train_data.npy"), train_X)
    np.save(os.path.join(save_root, "train_label.npy"), train_Y)
    np.save(os.path.join(save_root, "test_data.npy"), test_X)
    np.save(os.path.join(save_root, "test_label.npy"), test_Y)

    return [train_X, test_X], [train_Y, test_Y]


def print_class_distribution(labels, dataset_name=None):
    """
    Print class label distribution.
    """
    total = len(labels)
    counter = Counter(labels.tolist())
    unique_labels = sorted(counter.keys())

    prefix = f"[{dataset_name}] " if dataset_name else ""
    print(f"\n{prefix}Class distribution (total: {total} samples, {len(unique_labels)} classes):")
    print(f"{'Class':<8} {'Count':>8} {'Ratio':>8}")
    print("-" * 30)

    for label in unique_labels:
        count = counter[label]
        percentage = count / total * 100
        print(f"{label:<8} {count:>8} {percentage:>7.2f}%")

    print("-" * 30)


def add_label_noise(args, X_train, y_train, X_test, y_test):
    if args.label_noise == 0.0:
        print('Training with clean ground-truth labels...')
        y_noise = y_train

    elif (0.00 < args.label_noise < 1.00) and (args.noise_mode == 'sym'):
        print('Generating symmetric noisy labels (noise rate: %.2f%%)...' % float(100 * args.label_noise))
        y_noise = y_train.copy()
        n_noisy = int(args.label_noise * len(y_train))
        noisy_idx = np.random.choice(len(y_train), n_noisy, replace=False)
        for i in noisy_idx:
            y_noise[i] = np.random.choice([l for l in range(args.num_classes) if l != y_train[i]])

    elif (0.00 < args.label_noise < 1.00) and (args.noise_mode == 'asym'):
        if args.label_noise >= 0.50:
            print('Asymmetric noise rate is too high (>= 0.50) to train!')
            exit()
        print('Generating asymmetric noisy labels (noise rate: %.2f%%)...' % float(100 * args.label_noise))
        y_noise = y_train.copy()
        n_noisy = int(args.label_noise * len(y_train))
        noisy_idx = np.random.choice(len(y_train), n_noisy, replace=False)
        for i in noisy_idx:
            original_label = y_train[i]
            if original_label < args.num_classes - 1:
                target_class = original_label + 1
            else:
                target_class = 0
            y_noise[i] = target_class

    elif (0.00 < args.label_noise < 1.00) and (args.noise_mode == 'sym+asym'):
        print('Generating sym+asym noisy labels (noise rate: %.2f%%)...' % float(100 * args.label_noise))
        y_noise = y_train.copy()
        n_noisy = int(args.label_noise * len(y_train))
        noisy_idx = np.random.choice(len(y_train), n_noisy, replace=False)

        a = 0.5
        if a >= ((1 - args.label_noise) / args.label_noise):
            print('Flip bias probability a is too large; flipped samples exceed clean samples!')
            exit()
        for i in noisy_idx:
            original_label = y_train[i]
            if original_label < args.num_classes - 1:
                target_class = original_label + 1
                other_classes = [l for l in range(args.num_classes) if l != original_label and l != target_class]
            else:
                target_class = 0
                other_classes = [l for l in range(1, args.num_classes - 1) if l != original_label]
            if other_classes:
                prob_target = a
                prob_others = (1 - a) / len(other_classes)
                probabilities = [prob_target] + [prob_others] * len(other_classes)
                classes_to_choose = [target_class] + other_classes
            else:
                classes_to_choose = [target_class]
                probabilities = [1.0]
            y_noise[i] = np.random.choice(classes_to_choose, p=probabilities)

    elif (args.label_noise >= 1.00) and (args.noise_mode == 'ins_1'):
        few_shot = math.floor(args.label_noise)
        if (few_shot * args.num_classes) < X_train.shape[0]:
            keep_train_idx = []
            for c in range(args.num_classes):
                class_indices = [i for i, label in enumerate(y_train) if label == c]
                random.shuffle(class_indices)
                sampled_idx = class_indices[:few_shot]
                keep_train_idx.extend(sampled_idx)
            random.shuffle(keep_train_idx)
            few_shot_train_data, few_shot_train_label = X_train[keep_train_idx], y_train[keep_train_idx]
        else:
            print('Insufficient training samples for few-shot noisy label simulation!')
            exit()

        # 使用小样本训练弱分类器模拟特征级实例噪声 (ins_feat)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        few_shot_model = FC_NN(args).to(device)
        train_loader = get_loader(few_shot_train_data, few_shot_train_label, batch_size=args.num_classes, use_shuffle=True)
        val_loader = get_loader(X_test, y_test, batch_size=128, use_shuffle=True)
        test_loader = get_loader(X_train, y_train, batch_size=128, use_shuffle=False)
        train(few_shot_model, train_loader, val_loader, device)
        _, pred_labels, test_acc, _, _, _ = test(args, few_shot_model, test_loader, device)
        print('Generated %d-shot instance noisy labels (ins_feat, actual noise rate: %.2f%%).' % (int(few_shot), float(100 * (1 - test_acc))))
        y_noise = np.array(pred_labels)

    elif (args.label_noise >= 1.00) and (args.noise_mode == 'ins_2'):
        few_shot = math.floor(args.label_noise)
        if (few_shot * args.num_classes) < X_train.shape[0]:
            keep_train_idx = []
            for c in range(args.num_classes):
                class_indices = [i for i, label in enumerate(y_train) if label == c]
                random.shuffle(class_indices)
                sampled_idx = class_indices[:few_shot]
                keep_train_idx.extend(sampled_idx)
            random.shuffle(keep_train_idx)
            few_shot_train_data, few_shot_train_label = X_train[keep_train_idx], y_train[keep_train_idx]
        else:
            print('Insufficient training samples for few-shot noisy label simulation!')
            exit()

        # 使用小样本训练弱分类器并基于混淆矩阵生成条件级实例噪声 (ins_cond)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        few_shot_model = FC_NN(args).to(device)
        train_loader = get_loader(few_shot_train_data, few_shot_train_label, batch_size=args.num_classes, use_shuffle=True)
        val_loader = get_loader(X_test, y_test, batch_size=128, use_shuffle=True)
        test_loader = get_loader(X_train, y_train, batch_size=128, use_shuffle=False)
        train(few_shot_model, train_loader, val_loader, device)
        _, pred_labels, test_acc, _, _, _ = test(args, few_shot_model, test_loader, device)
        pred_labels = np.array(pred_labels)

        cm = confusion_matrix(y_train, pred_labels, labels=np.arange(args.num_classes)).astype(float)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, np.maximum(row_sums, 1e-12))

        print("\nWeak classifier confusion matrix (row: true label, col: predicted label):")
        print("     " + " ".join([f"{j:<7}" for j in range(args.num_classes)]))
        for i in range(args.num_classes):
            row_str = f"{i}:   "
            for prob in cm[i]:
                row_str += f"{prob:.4f}  "
            print(row_str)

        y_noise = y_train.copy()
        n_samples = len(y_train)
        for i in range(n_samples):
            true_label = y_train[i]
            probs = cm[true_label]
            new_label = np.random.choice(len(probs), p=probs)
            y_noise[i] = new_label

        noise_rate_actual = 100.0 * np.mean(y_noise != y_train)
        print('Generated %d-shot instance noisy labels (ins_cond, actual noise rate: %.2f%%).' % (int(few_shot), noise_rate_actual))

    else:
        print('Invalid noise rate or noise mode parameter!')
        exit()

    # 计算并打印标签噪声转移矩阵
    T = np.zeros((args.num_classes, args.num_classes))
    for true_label, noise_label in zip(y_train, y_noise):
        T[true_label][noise_label] += 1
    for i in range(args.num_classes):
        row_sum = np.sum(T[i])
        if row_sum > 0:
            T[i] /= row_sum

    print("\nLabel noise transition matrix (row: true label, col: noisy label):")
    print("     " + " ".join([f"{j:<7}" for j in range(args.num_classes)]))
    for i in range(args.num_classes):
        row_str = f"{i}:   "
        for prob in T[i]:
            row_str += f"{prob:.4f}  "
        print(row_str)

    return y_noise


def sample_ts_segments(X, shapelets_size, n_segments=10000):
    """
    Sample random time-series segments for K-means initialization.
    """
    n_ts, n_channels, len_ts = X.shape
    samples_i = random.choices(range(n_ts), k=n_segments)
    segments = np.empty((n_segments, n_channels, shapelets_size))
    for i, k in enumerate(samples_i):
        s = random.randint(0, len_ts - shapelets_size)
        segments[i] = X[k, :, s:s + shapelets_size]
    return segments


def get_weights_via_kmeans(X, shapelets_size, num_shapelets, n_segments=10000, batch_size=1000):
    """
    Initialize shapelet weights via MiniBatchKMeans.
    """
    segments = sample_ts_segments(X, shapelets_size, n_segments)  # [n_segments, n_channels, shapelets_size]
    n_segments, n_channels, seg_len = segments.shape
    segments_flat = segments.reshape(n_segments, -1)
    k_means = MiniBatchKMeans(n_clusters=num_shapelets, batch_size=batch_size, max_iter=50).fit(segments_flat)
    clusters = k_means.cluster_centers_.reshape(num_shapelets, n_channels, seg_len)
    return clusters


def eval_accuracy(model, X, Y, device='cuda', batch_size=128):
    """
    Evaluate classification accuracy in batches.
    """
    model.eval()
    with torch.no_grad():
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float, device=device)
        else:
            X = X.to(device=device, dtype=torch.float, non_blocking=True).contiguous()

        if not isinstance(Y, torch.Tensor):
            Y = torch.tensor(Y, dtype=torch.long, device=device)
        else:
            Y = Y.to(device=device, dtype=torch.long, non_blocking=True).contiguous()

        n = X.shape[0]
        correct = 0
        for i in range(0, n, batch_size):
            xb = X[i:i + batch_size]
            yb = Y[i:i + batch_size]
            preds = model(xb, optimize='acc')
            if preds.ndim == 2:
                preds = preds.argmax(dim=1)
            correct += (preds == yb).sum().item()

    return correct / Y.numel()


def sorted_repeat_tensor(input_dict):
    """Construct a length tensor sorted in ascending order of shapelet lengths."""
    sorted_items = sorted(input_dict.items(), key=lambda x: x[0])
    tensors = [torch.full((value,), key, dtype=torch.int32) for key, value in sorted_items if value > 0]
    return torch.cat(tensors) if tensors else torch.tensor([], dtype=torch.int32)


def shapelets_class_direction(dists_mat, y):
    """
    Build a clean subset via feature-space k-NN consistency and estimate each shapelet's class distribution.
    """
    dists_mat = torch.tensor(dists_mat).to(y.device)
    n_train, _ = dists_mat.shape
    num_classes = int(y.max().item() + 1)

    # 基于样本之间相似度构建纯净子集
    nn = max(int(n_train // 100), 5)    # 至少5个近邻
    dists_norm = torch.nn.functional.normalize(dists_mat, p=2, dim=1)

    num_samples = dists_norm.size(0)
    if num_samples <= 10000:
        tmp_idx = torch.arange(num_samples, device=dists_norm.device)
    else:
        tmp_idx = torch.randperm(num_samples, device=dists_norm.device)[:10000]
    sim_mat = torch.matmul(dists_norm, dists_norm[tmp_idx].T)

    sim_mat.fill_diagonal_(-float('inf'))
    _, indices = torch.topk(sim_mat, k=nn, dim=1, largest=True)
    del sim_mat

    nn_labels = y[indices]
    class_counts = torch.zeros((n_train, num_classes), device=y.device, dtype=torch.long)
    for i in range(num_classes):
        class_counts[:, i] = (nn_labels == i).sum(dim=1)
    del indices, nn_labels

    max_counts, max_classes = class_counts.max(dim=1)
    has_tie = (class_counts == max_counts.unsqueeze(1)).sum(dim=1) > 1
    clean_mask = (~has_tie) & (max_classes == y)

    dists_mat_clean = dists_mat[clean_mask]
    y_clean = y[clean_mask]

    n_train_clean = len(y_clean)
    if n_train_clean == 0:
        print('Failed to extract clean subset (noise rate too high or too few training samples)!')
        exit()

    # 获取与每个 shapelet 最近的 k 个纯净样本并估计其类别分布
    k = min(n_train_clean // 100, 10) or 1
    topk_indices = torch.topk(dists_mat_clean, k=k, dim=0, largest=False).indices    # (k, num_shapelets)
    topk_labels = y_clean[topk_indices]    # (k, num_shapelets)

    one_hot = torch.nn.functional.one_hot(topk_labels, num_classes)
    class_counts = one_hot.sum(dim=0)
    class_probs = class_counts / k    # (num_shapelets, num_classes)

    return class_probs, clean_mask


def gen_multi_labels(shapelets_part, shapelets_class, num_classes):
    """
    Generate part-level soft label distributions from top-m matched shapelets.
    Args:
        shapelets_part : Tensor [batch_size, m]
        shapelets_class : Tensor [num_shapelets, num_classes]
        num_classes : int
    Returns:
        multi_y : Tensor [batch_size, num_classes]
    """
    class_probs = shapelets_class[shapelets_part]
    multi_y = class_probs.mean(dim=1)
    return multi_y
