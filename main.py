import argparse
import random
import warnings
import numpy as np
import torch
from torch import nn, optim
from tqdm.auto import tqdm
from sklearn.utils.class_weight import compute_class_weight
from learning_shapelets import LearningShapelets
from utils import get_weights_via_kmeans

warnings.simplefilter(action='ignore', category=FutureWarning)

parser = argparse.ArgumentParser(description='Noisy-shapelet: Robust Time Series Classification under Noisy Labels')
parser.add_argument('--dataset', default='HAR', type=str, help='Dataset name (options: HAR, CWRU, Epilepsy)')
parser.add_argument('--num-shapelets-per-len', default=20, type=int, help='Number of shapelets per length')
parser.add_argument('--epochs', default=100, type=int, help='Total number of training epochs')
parser.add_argument('--warm-epochs', default=20, type=int, help='Number of warm-up epochs')
parser.add_argument('--alpha', default=1.0, type=float, help='Weight of the part-level soft-label loss (0.0 for Shapelet baseline)')
parser.add_argument('--batch-size', default=128, type=int, help='Mini-batch size (HAR/CWRU: 128, Epilepsy: 32)')
parser.add_argument('--lr', default=1e-2, type=float, help='Learning rate')
parser.add_argument('--gamma', default=0.1, type=float, help='Learning rate decay factor after warm-up (unused when alpha=0)')
parser.add_argument('--weight-decay', default=1e-3, type=float, help='Weight decay rate')
parser.add_argument('--seed', default=42, type=int, help='Random seed (positive integer or None; do not use 0 or negative values)')
args = parser.parse_args()

# 控制随机化参数
dataset = args.dataset
if args.seed:
    random.seed(args.seed), np.random.seed(args.seed)
    torch.manual_seed(args.seed), torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

X_train, y_train = np.load(f'./data/{dataset}/train_data.npy'), np.load(f'./data/{dataset}/train_label.npy')
X_test, y_test = np.load(f'./data/{dataset}/test_data.npy'), np.load(f'./data/{dataset}/test_label.npy')
y_train_noise = np.load(f'./data/{dataset}/train_noise_label.npy')
print('Training with label noise rate: %.2f%%...' % float(100 * np.mean(y_train_noise != y_train)))

# 设备与类别数设置
torch.cuda.set_device(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
args.num_classes = len(np.unique(y_train))

# 定义要学习shapelet的长度和数目
n_ts, n_channels, len_ts = X_train.shape
basic_len = max(len_ts // 100, 1)
shapelets_size_and_len = {
    basic_len: args.num_shapelets_per_len, 2 * basic_len: args.num_shapelets_per_len,
    5 * basic_len: args.num_shapelets_per_len, 10 * basic_len: args.num_shapelets_per_len,
    20 * basic_len: args.num_shapelets_per_len, 50 * basic_len: args.num_shapelets_per_len
}

# 设置类别平衡系数与损失函数
initial_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train_noise), y=y_train_noise)
weights = np.ones(args.num_classes, dtype=float)
weights[np.unique(y_train_noise)] = initial_weights
loss_func = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float).to(device))

# 初始化模型
k = int(0.1 * args.batch_size) if args.batch_size <= n_ts else n_ts
learning_shapelets = LearningShapelets(shapelets_size_and_len=shapelets_size_and_len, in_channels=n_channels,
                                       num_classes=args.num_classes, loss_func=loss_func, to_cuda=True, verbose=True,
                                       dist_measure='euclidean', l1=0.1, l2=0.01, k=k, alpha=args.alpha)

# 通过k-means初始化shapelets
for i, (shapelets_size, num_shapelets) in tqdm(enumerate(shapelets_size_and_len.items()),
                                               total=len(shapelets_size_and_len),
                                               desc="Initializing shapelets via K-means"):
    # weights_block -> [num_shapelets, n_channels, shapelets_size]
    weights_block = get_weights_via_kmeans(X_train, shapelets_size, num_shapelets)
    learning_shapelets.set_shapelet_weights_of_block(i, weights_block)

# 初始化优化器与学习率调度器
if args.alpha:
    optimizer = optim.Adam(learning_shapelets.model.parameters(), lr=args.lr, weight_decay=args.weight_decay, eps=1e-7)
else:
    # Shapelet基线模式不进行预热, 学习率直接设为衰减后数值
    optimizer = optim.Adam(learning_shapelets.model.parameters(), lr=args.gamma * args.lr, weight_decay=args.weight_decay, eps=1e-7)
learning_shapelets.set_optimizer(optimizer)
if args.gamma:
    learning_shapelets.set_scheduler(args)

# 模型训练与权重保存
if args.alpha != 0.0:
    print('Training with Noisy-shapelet soft-label loss (alpha=%.2f)...' % args.alpha)
    learning_shapelets.fit(X_train, y_train_noise, X_test, y_test, Y_pure=y_train, epochs=args.epochs, batch_size=args.batch_size,
                           shuffle=True, drop_last=False, warm_epochs=args.warm_epochs, alpha=args.alpha, gamma=args.gamma)
    torch.save(learning_shapelets.model.state_dict(), f'./data/{dataset}/noisy_shapelet.pth')
else:
    print('Training with standard Shapelet baseline...')
    learning_shapelets.fit(X_train, y_train_noise, X_test, y_test, epochs=args.epochs, batch_size=args.batch_size, shuffle=True, drop_last=False)
    torch.save(learning_shapelets.model.state_dict(), f'./data/{dataset}/shapelet.pth')

logits = learning_shapelets.predict(X_test, batch_size=args.batch_size)
y_pred = np.argmax(logits, axis=1)
