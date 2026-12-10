import argparse
import random
import numpy as np
import torch
from utils import load_CWRU, load_HAR, load_Epilepsy_data, print_class_distribution, add_label_noise

parser = argparse.ArgumentParser(description='Data loading and noisy label generation for Noisy-shapelet')
# 支持的数据集: ['HAR', 'CWRU', 'Epilepsy']
parser.add_argument('--dataset', default='HAR', type=str, help='Dataset name (options: HAR, CWRU, Epilepsy)')
parser.add_argument('--noise-mode', default='ins_1', type=str,
                    help='Label noise mode: sym (label-noise=0.0 for clean), asym, sym+asym, '
                         'ins_1 (feature-dependent instance noise, ins_feat), '
                         'ins_2 (class-conditional instance noise, ins_cond)')
parser.add_argument('--label-noise', default=20, type=float,
                    help='Noise rate (<1.0), or few-shot samples per class (>=1.0) for training the weak classifier')
parser.add_argument('--seed', default=42, type=int, help='Random seed (positive integer or None; do not use 0 or negative values)')
args = parser.parse_args()

# 控制随机化参数
if args.seed:
    random.seed(args.seed), np.random.seed(args.seed)
    torch.manual_seed(args.seed), torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 加载数据集
dataset = args.dataset
try:
    X_train, y_train = np.load(f'./data/{dataset}/train_data.npy'), np.load(f'./data/{dataset}/train_label.npy')
    X_test, y_test = np.load(f'./data/{dataset}/test_data.npy'), np.load(f'./data/{dataset}/test_label.npy')
    print('Loaded existing preprocessed dataset files successfully.')
except FileNotFoundError:
    if dataset == 'CWRU':
        [X_train, X_test], [y_train, y_test] = load_CWRU(test_ratio=0.20, window_size=1200, window_step=600)
    elif dataset == 'HAR':
        [X_train, X_test], [y_train, y_test] = load_HAR()
    elif dataset == 'Epilepsy':
        [X_train, X_test], [y_train, y_test] = load_Epilepsy_data()
    else:
        print('\nDataset files not found or unsupported dataset. Loading failed!')
        exit(1)

print(f"Shape X_train: {X_train.shape}\nShape X_test: {X_test.shape}\nNumber of classes: {len(np.unique(y_test))}")
if (args.noise_mode == 'sym') and (args.label_noise == 0.0):
    print_class_distribution(y_train, dataset_name=dataset)

args.num_classes = len(np.unique(y_train))
args.window_size, args.feature, args.dropout_rate = X_train.shape[2], X_train.shape[1], 0.5

# 生成并保存含噪标签
y_train_noise = add_label_noise(args, X_train, y_train, X_test, y_test)
np.save(f'./data/{dataset}/train_noise_label.npy', y_train_noise)
