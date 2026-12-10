from collections import OrderedDict
import warnings
import numpy as np
import torch
from torch import tensor, nn, optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from utils import sorted_repeat_tensor, shapelets_class_direction, gen_multi_labels, eval_accuracy


class MinEuclideanDistBlock(nn.Module):
    """
    Calculates the euclidean distances of a bunch of shapelets to a data set and performs global min-pooling.
    """
    def __init__(self, shapelets_size, num_shapelets, in_channels=1, to_cuda=True):
        super(MinEuclideanDistBlock, self).__init__()
        self.to_cuda = to_cuda
        self.num_shapelets = num_shapelets
        self.shapelets_size = shapelets_size
        self.in_channels = in_channels

        shapelets = torch.randn(self.in_channels, self.num_shapelets, self.shapelets_size, requires_grad=True)
        if self.to_cuda:
            shapelets = shapelets.cuda()
        self.shapelets = nn.Parameter(shapelets).contiguous()
        self.shapelets.retain_grad()

    def forward(self, x):
        # unfold time series to emulate sliding window
        x = x.unfold(2, self.shapelets_size, 1).contiguous()
        # calculate euclidean distance
        x = torch.cdist(x, self.shapelets, p=2)
        # sum distances across channels for multivariate time series
        x = torch.sum(x, dim=1, keepdim=True).transpose(2, 3)
        # global min-pooling
        x, _ = torch.min(x, 3)
        return x

    def get_shapelets(self):
        return self.shapelets.transpose(1, 0)

    def set_shapelet_weights(self, weights):
        if not isinstance(weights, torch.Tensor):
            weights = torch.tensor(weights, dtype=torch.float)
        if self.to_cuda:
            weights = weights.cuda()
        weights = weights.transpose(1, 0)

        if not list(weights.shape) == list(self.shapelets.shape):
            raise ValueError(f"Shapes do not match. Currently set weights have shape {list(self.shapelets.shape)}"
                             f"compared to {list(weights.shape)}")

        self.shapelets = nn.Parameter(weights)
        self.shapelets.retain_grad()

    def set_weights_of_single_shapelet(self, j, weights):
        if not list(weights.shape) == list(self.shapelets[:, j].shape):
            raise ValueError(f"Shapes do not match. Currently set weights have shape {list(self.shapelets[:, j].shape)}"
                             f"compared to {list(weights[j].shape)}")
        if not isinstance(weights, torch.Tensor):
            weights = torch.Tensor(weights, dtype=torch.float)
        if self.to_cuda:
            weights = weights.cuda()
        self.shapelets[:, j] = weights
        self.shapelets = nn.Parameter(self.shapelets).contiguous()
        self.shapelets.retain_grad()


class ShapeletsDistBlocks(nn.Module):
    """
    Defines a number of blocks containing shapelets of the same length within each block.
    """
    def __init__(self, shapelets_size_and_len, in_channels=1, dist_measure='euclidean', to_cuda=True):
        super(ShapeletsDistBlocks, self).__init__()
        self.to_cuda = to_cuda
        self.shapelets_size_and_len = OrderedDict(sorted(shapelets_size_and_len.items(), key=lambda x: x[0]))
        self.in_channels = in_channels
        self.dist_measure = dist_measure
        if dist_measure == 'euclidean':
            self.blocks = nn.ModuleList(
                [MinEuclideanDistBlock(shapelets_size=shapelets_size, num_shapelets=num_shapelets,
                                       in_channels=in_channels, to_cuda=self.to_cuda)
                 for shapelets_size, num_shapelets in self.shapelets_size_and_len.items()])
        else:
            raise ValueError("dist_measure must be 'euclidean'")

    def forward(self, x):
        out = torch.tensor([], dtype=torch.float).cuda() if self.to_cuda else torch.tensor([], dtype=torch.float)
        for block in self.blocks:
            out = torch.cat((out, block(x)), dim=2)
        return out

    def get_blocks(self):
        return self.blocks

    def get_block(self, i):
        return self.blocks[i]

    def set_shapelet_weights_of_block(self, i, weights):
        self.blocks[i].set_shapelet_weights(weights)

    def get_shapelets_of_block(self, i):
        return self.blocks[i].get_shapelets()

    def get_shapelet(self, i, j):
        shapelet_weights = self.blocks[i].get_shapelets()
        return shapelet_weights[j, :]

    def set_shapelet_weights_of_single_shapelet(self, i, j, weights):
        self.blocks[i].set_weights_of_single_shapelet(j, weights)

    def get_shapelets(self):
        max_shapelet_len = max(self.shapelets_size_and_len.keys())
        num_total_shapelets = sum(self.shapelets_size_and_len.values())
        shapelets = torch.Tensor(num_total_shapelets, self.in_channels, max_shapelet_len)
        shapelets[:] = np.nan
        start = 0
        for block in self.blocks:
            shapelets_block = block.get_shapelets()
            end = start + block.num_shapelets
            shapelets[start:end, :, :block.shapelets_size] = shapelets_block
            start += block.num_shapelets
        return shapelets


class ShapeletsDistanceLoss(nn.Module):
    """
    Calculates the average distance to the top-k best-matching time series per shapelet.
    """
    def __init__(self, dist_measure='euclidean', k=6):
        super(ShapeletsDistanceLoss, self).__init__()
        if dist_measure != 'euclidean':
            raise ValueError("Parameter 'dist_measure' must be 'euclidean'.")
        if not isinstance(k, int):
            raise ValueError("Parameter 'k' must be an integer.")
        self.dist_measure = dist_measure
        self.k = k

    def forward(self, x):
        y_top, _ = torch.topk(x.clamp(1e-8), self.k, largest=False, sorted=False, dim=0)
        return torch.mean(y_top)


class ShapeletsSimilarityLoss(nn.Module):
    """
    Calculates the cosine similarity of each block of shapelets and sums over the blocks.
    """
    def __init__(self):
        super(ShapeletsSimilarityLoss, self).__init__()

    def cosine_distance(self, x1, x2=None, eps=1e-8):
        x2 = x1 if x2 is None else x2
        x1 = x1.unfold(2, x2.shape[2], 1).contiguous()
        x1 = x1.transpose(0, 1)
        x1 = x1 / x1.norm(p=2, dim=3, keepdim=True).clamp(min=1e-8)
        x2 = x2 / x2.norm(p=2, dim=2, keepdim=True).clamp(min=1e-8)
        x1 = torch.matmul(x1, x2.transpose(1, 2))
        n_dims = x1.shape[1]
        x1 = torch.sum(x1, dim=1) / n_dims
        return x1

    def forward(self, shapelet_blocks):
        losses = 0.
        for block in shapelet_blocks:
            shapelets = block[1]    # [channel, num_per_length, length]
            shapelets.retain_grad()
            sim = self.cosine_distance(shapelets, shapelets)
            losses += torch.mean(sim)
        return losses


class LearningShapeletsModel(nn.Module):
    """
    Combines ShapeletsDistBlocks with linear classification heads.
    """
    def __init__(self, shapelets_size_and_len, in_channels=1, num_classes=2, dist_measure='euclidean',
                 to_cuda=True, alpha=None):
        super(LearningShapeletsModel, self).__init__()

        self.to_cuda = to_cuda
        self.shapelets_size_and_len = shapelets_size_and_len
        self.num_shapelets = sum(shapelets_size_and_len.values())
        self.shapelets_blocks = ShapeletsDistBlocks(in_channels=in_channels,
                                                    shapelets_size_and_len=shapelets_size_and_len,
                                                    dist_measure=dist_measure, to_cuda=to_cuda)
        self.linear = nn.Linear(self.num_shapelets, num_classes)    # 主分类头
        if alpha:
            self.linear_multiclass = nn.Linear(self.num_shapelets, num_classes)    # 软标签辅助分类头

        if self.to_cuda:
            self.cuda()

    def forward(self, x, optimize='acc'):
        x = self.shapelets_blocks(x)    # [batch_size, 1, num_shapelets]
        if optimize == 'acc':
            x = self.linear(x)          # [batch_size, 1, num_classes]
        elif optimize == 'part':
            x = self.linear_multiclass(x)
        elif optimize == 'dists':
            pass
        else:
            print('Invalid optimize mode...')
            exit()
        x = torch.squeeze(x, 1)
        return x

    def transform(self, X):
        return self.shapelets_blocks(X)

    def get_shapelets(self):
        return self.shapelets_blocks.get_shapelets()

    def set_shapelet_weights(self, weights):
        start = 0
        for i, (shapelets_size, num_shapelets) in enumerate(self.shapelets_size_and_len.items()):
            end = start + num_shapelets
            self.set_shapelet_weights_of_block(i, weights[start:end, :, :shapelets_size])
            start = end

    def set_shapelet_weights_of_block(self, i, weights):
        self.shapelets_blocks.set_shapelet_weights_of_block(i, weights)

    def set_weights_of_shapelet(self, i, j, weights):
        self.shapelets_blocks.set_shapelet_weights_of_single_shapelet(i, j, weights)


class LearningShapelets:
    """
    Noisy-shapelet / Shapelet trainer wrapper.
    """
    def __init__(self, shapelets_size_and_len, loss_func, in_channels=1, num_classes=2,
                 dist_measure='euclidean', verbose=0, to_cuda=True, k=0, l1=0.0, l2=0.0, alpha=None):

        self.model = LearningShapeletsModel(shapelets_size_and_len=shapelets_size_and_len,
                                            in_channels=in_channels, num_classes=num_classes, dist_measure=dist_measure,
                                            to_cuda=to_cuda, alpha=alpha)
        self.to_cuda = to_cuda
        if self.to_cuda:
            self.model.cuda()

        self.shapelets_size_and_len = shapelets_size_and_len
        self.loss_func = loss_func
        self.verbose = verbose
        self.optimizer = None

        if not all([k == 0, l1 == 0.0, l2 == 0.0]) and not all([k > 0, l1 > 0.0]):
            raise ValueError("For using the regularizer, the parameters 'k' and 'l1' must be greater than zero."
                             " Otherwise 'k', 'l1', and 'l2' must all be set to zero.")
        self.k = k
        self.l1 = l1
        self.l2 = l2
        self.loss_dist = ShapeletsDistanceLoss(dist_measure=dist_measure, k=k)
        self.loss_sim_block = ShapeletsSimilarityLoss()
        self.use_regularizer = True if k > 0 and l1 > 0.0 else False

    def set_optimizer(self, optimizer):
        self.optimizer = optimizer

    def set_scheduler(self, args):
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer=self.optimizer, milestones=[args.warm_epochs], gamma=args.gamma)
        self.scheduler = scheduler

    def set_shapelet_weights(self, weights):
        self.model.set_shapelet_weights(weights)
        if self.optimizer is not None:
            warnings.warn("Updating the model parameters requires to reinitialize the optimizer. Please reinitialize"
                          " the optimizer via set_optimizer(optim)")

    def set_shapelet_weights_of_block(self, i, weights):
        self.model.set_shapelet_weights_of_block(i, weights)
        if self.optimizer is not None:
            warnings.warn("Updating the model parameters requires to reinitialize the optimizer. Please reinitialize"
                          " the optimizer via set_optimizer(optim)")

    def update(self, x, y):
        y_hat = self.model(x)
        loss = self.loss_func(y_hat, y)
        loss.backward()

        self.optimizer.step()
        self.optimizer.zero_grad()
        return loss.item()

    def loss_sim(self):
        blocks = [params for params in self.model.named_parameters() if 'shapelets_blocks' in params[0]]
        return self.loss_sim_block(blocks)

    def update_regularized(self, x, y):
        y_hat = self.model(x, 'acc')    # [batch_size, num_classes]
        loss_ce = self.loss_func(y_hat, y)
        loss_ce.backward(retain_graph=True)

        dists_mat = self.model(x, 'dists')    # [batch_size, num_shapelets]
        loss_dist = self.loss_dist(dists_mat) * self.l1
        loss_dist.backward(retain_graph=True)

        if self.l2 > 0.0:
            loss_sim = self.loss_sim() * self.l2
            loss_sim.backward(retain_graph=True)

        self.optimizer.step()
        self.optimizer.zero_grad()

        return (loss_ce.item(), loss_dist.item(), loss_sim.item()) if self.l2 > 0.0 else (loss_ce.item(), loss_dist.item())

    def update_partial_regularized(self, x, y, alpha, shapelets_class):
        # 主分类损失
        y_hat = self.model(x, 'acc')    # [batch_size, num_classes]
        loss_ce = self.loss_func(y_hat, y)
        loss_ce.backward(retain_graph=True)

        # Shapelet 距离正则项
        dists_mat = self.model(x, 'dists')    # [batch_size, num_shapelets]
        loss_dist = self.loss_dist(dists_mat) * self.l1
        loss_dist.backward(retain_graph=True)

        # Shapelet 相似度正则项
        if self.l2 > 0.0:
            loss_sim = self.loss_sim() * self.l2
            loss_sim.backward(retain_graph=True)

        # 基于局部匹配 shapelets 的多标签软监督损失
        with torch.no_grad():
            shapelets_len = sorted_repeat_tensor(self.shapelets_size_and_len).to(dists_mat.device)
            mean_dists_mat = dists_mat / shapelets_len
            shapelets_part = torch.topk(mean_dists_mat, k=2, dim=1, largest=False).indices    # 匹配前 m=2 个 shapelet
            multi_y = gen_multi_labels(shapelets_part, shapelets_class, num_classes=self.model.linear.out_features)
            multi_y = multi_y.detach()

        self.loss_part = nn.CrossEntropyLoss()
        y_part_hat = self.model(x, 'part')
        loss_part = self.loss_part(y_part_hat, multi_y) * alpha
        loss_part.backward(retain_graph=True)

        self.optimizer.step()
        self.optimizer.zero_grad()

        return (loss_ce.item(), loss_dist.item(), loss_sim.item(), loss_part.item()) if self.l2 > 0.0 else (
            loss_ce.item(), loss_dist.item(), loss_part.item())

    def fit(self, X, Y, X_test, Y_test, Y_pure=None, epochs=1, warm_epochs=float('inf'), alpha=1.0,
            batch_size=128, shuffle=False, drop_last=False, gamma=0.0):
        if self.optimizer is None:
            raise ValueError("No optimizer set. Please initialize an optimizer via set_optimizer(optim)")

        if not isinstance(X, torch.Tensor):
            X = tensor(X, dtype=torch.float).contiguous()
        if not isinstance(Y, torch.Tensor):
            Y = tensor(Y, dtype=torch.long).contiguous()
        if self.to_cuda:
            X = X.cuda()
            Y = Y.cuda()

        idx = torch.arange(len(Y), device=Y.device)
        train_ds = TensorDataset(X, Y, idx)
        train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)

        self.model.train()

        losses_ce = []
        losses_dist = []
        losses_sim = []
        losses_part = []
        last_5_epoch_acc = []
        progress_bar = tqdm(range(epochs), disable=False if self.verbose > 0 else True)

        current_loss_ce = 0
        current_loss_dist = 0
        current_loss_sim = 0
        current_loss_part = 0

        for epoch in progress_bar:
            self.model.train()
            if epoch < warm_epochs:
                for _, (x, y, _) in enumerate(train_dl):
                    if not self.use_regularizer:
                        current_loss_ce = self.update(x, y)
                        losses_ce.append(current_loss_ce)
                    else:
                        if self.l2 > 0.0:
                            current_loss_ce, current_loss_dist, current_loss_sim = self.update_regularized(x, y)
                        else:
                            current_loss_ce, current_loss_dist = self.update_regularized(x, y)
                        losses_ce.append(current_loss_ce)
                        losses_dist.append(current_loss_dist)
                        if self.l2 > 0.0:
                            losses_sim.append(current_loss_sim)

                if not self.use_regularizer:
                    progress_bar.set_description(f"Loss: {current_loss_ce}")
                else:
                    if self.l1 > 0.0 and self.l2 > 0.0:
                        progress_bar.set_description(f"Loss CE: {current_loss_ce:.4f}, Loss dist: {current_loss_dist:.4f}, "
                                                     f"Loss sim: {current_loss_sim:.4f}")
                    else:
                        progress_bar.set_description(f"Loss CE: {current_loss_ce:.4f}, Loss dist: {current_loss_dist:.4f}")
            else:
                num_classes = int(Y.max().item() + 1)
                # 计算 shapelet 类别倾向并更新修正标签
                with torch.no_grad():
                    init_features = self.transform(X, batch_size=batch_size)
                    shapelets_class, clean_mask = shapelets_class_direction(init_features, Y)

                    # 纯净子集保留原标签, 其余样本使用当前模型预测标签更新
                    self.model.eval()
                    y_logit = self.predict(X, batch_size=batch_size)
                    y_logit = torch.from_numpy(y_logit).to(device=Y.device, dtype=torch.float)
                    y_conf_per_class = torch.softmax(y_logit, dim=1)
                    y_pred = y_conf_per_class.argmax(dim=1)
                    self.model.train()

                    y_update = y_pred.clone()
                    y_update[clean_mask] = Y[clean_mask]
                    Y_corr_onehot_new = torch.nn.functional.one_hot(y_update, num_classes=num_classes)

                    if epoch == warm_epochs:
                        Y_corr_onehot_last = torch.nn.functional.one_hot(Y, num_classes=num_classes)
                    else:
                        Y_corr_onehot_last = Y_corr_onehot_update

                    # EMA 平滑更新标签
                    beta = 0.80
                    Y_corr_onehot_update = beta * Y_corr_onehot_last + (1 - beta) * Y_corr_onehot_new

                    # 动态更新类别平衡权重
                    class_freqs = Y_corr_onehot_update.mean(dim=0)
                    num_total_classes = len(np.unique(Y_pure)) if Y_pure is not None else num_classes
                    if torch.any(class_freqs == 0):
                        weight = torch.ones(num_total_classes, device=Y_corr_onehot_update.device, dtype=torch.float32)
                    else:
                        inv_freqs = 1.0 / class_freqs
                        weight = (inv_freqs / inv_freqs.sum() * num_total_classes).to(device=Y_corr_onehot_update.device)
                    self.loss_func.weight = weight

                for _, (x, _, idx) in enumerate(train_dl):
                    y = Y_corr_onehot_update[idx]

                    if not self.use_regularizer:
                        current_loss_ce = self.update(x, y)
                        losses_ce.append(current_loss_ce)
                    else:
                        if self.l2 > 0.0:
                            current_loss_ce, current_loss_dist, current_loss_sim, current_loss_part = \
                                self.update_partial_regularized(x, y, alpha, shapelets_class)
                        else:
                            current_loss_ce, current_loss_dist, current_loss_part = \
                                self.update_partial_regularized(x, y, alpha, shapelets_class)
                        losses_ce.append(current_loss_ce)
                        losses_dist.append(current_loss_dist)
                        if self.l2 > 0.0:
                            losses_sim.append(current_loss_sim)
                        losses_part.append(current_loss_part)

                if not self.use_regularizer:
                    progress_bar.set_description(f"Loss: {current_loss_ce}")
                else:
                    if self.l1 > 0.0 and self.l2 > 0.0:
                        progress_bar.set_description(f"Loss CE: {current_loss_ce:.4f}, Loss dist: {current_loss_dist:.4f}, "
                                                     f"Loss sim: {current_loss_sim:.4f}, Loss part: {current_loss_part:.4f}")
                    else:
                        progress_bar.set_description(f"Loss CE: {current_loss_ce:.4f}, Loss dist: {current_loss_dist:.4f}, "
                                                     f"Loss part: {current_loss_part:.4f}")
            if gamma:
                self.scheduler.step()

            test_acc = eval_accuracy(self.model, X_test, Y_test, batch_size=batch_size)

            # 统计最后5轮平均测试准确率
            if (epoch + 1) > (epochs - 5):
                last_5_epoch_acc = last_5_epoch_acc + [test_acc]
                if (epoch + 1) == epochs:
                    avg_test_acc = 100 * np.mean(np.array(last_5_epoch_acc, dtype=float))
                    std_test_acc = 100 * np.std(np.array(last_5_epoch_acc, dtype=float))
                    print(f'\nFinal 5 epochs average test acc: {avg_test_acc:.2f}±{std_test_acc:.2f} %.')

        return losses_ce if not self.use_regularizer else (losses_ce, losses_dist, losses_sim, losses_part) if self.l2 > 0.0 else (
            losses_ce, losses_dist, losses_part)

    def transform(self, X, batch_size):
        """
        Perform shapelet transform in batches to reduce GPU memory usage.
        """
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float)
        if self.to_cuda:
            X = X.cuda()
        batches = torch.split(X, batch_size, dim=0)
        transformed = []
        self.model.eval()
        with torch.no_grad():
            for batch in batches:
                batch_transform = self.model.transform(batch)
                batch_transform = batch_transform.squeeze().cpu()
                transformed.append(batch_transform)
                del batch, batch_transform
                if self.to_cuda:
                    torch.cuda.empty_cache()
        return torch.cat(transformed, dim=0).numpy()

    def predict(self, X, batch_size=128):
        """
        Use the model for inference.
        """
        X = torch.from_numpy(X).to(torch.float32) if isinstance(X, np.ndarray) else X.to(torch.float32)
        if self.to_cuda:
            X = X.cuda()
        ds = TensorDataset(X)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False)

        self.model.eval()

        result = None
        with torch.no_grad():
            for x in dl:
                y_hat = self.model(x[0], optimize='acc')
                y_hat = y_hat.cpu().detach().numpy()
                result = y_hat if result is None else np.concatenate((result, y_hat), axis=0)
        return result

    def get_shapelets(self):
        return self.model.get_shapelets().clone().cpu().detach().numpy()

    def get_weights_linear_layer(self):
        return (self.model.linear.weight.data.clone().cpu().detach().numpy(),
                self.model.linear.bias.data.clone().cpu().detach().numpy())
