import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


def get_loader(data, label, batch_size, use_shuffle):
    """
    Create a PyTorch DataLoader.
    use_shuffle: whether to shuffle samples at every epoch.
    """
    data_tensor = torch.FloatTensor(data)
    label_tensor = torch.LongTensor(label)
    dataset = TensorDataset(data_tensor, label_tensor)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=use_shuffle, num_workers=0)
    return data_loader


def train(model, train_loader, val_loader, device):
    """
    Train the weak classifier used to generate instance-level noisy labels (ins_1 / ins_2).
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.1)
    criterion = nn.CrossEntropyLoss()
    for _ in tqdm(range(200), desc='NN training epochs'):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        scheduler.step()
        val(model, train_loader, device)
        val(model, val_loader, device)


def val(model, test_loader, device):
    criterion = nn.CrossEntropyLoss(reduction='none')
    model.eval()
    val_loss = []
    corrects, totals = 0, 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            corrects += torch.sum(preds == labels).item()
            totals += labels.size(0)
            loss = criterion(outputs, labels)
            val_loss += loss.cpu().tolist()
        val_acc = corrects / totals
    return val_loss, val_acc


def test(args, model, test_loader, device):
    criterion = nn.CrossEntropyLoss(reduction='none')
    model.eval()
    val_loss = []
    corrects, totals = 0, 0
    class_corrects, class_totals = [0] * args.num_classes, [0] * args.num_classes
    confs, all_class_confs, pred_labels, all_logits = [], [], [], []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_logits.append(outputs.cpu())

            softmax_outputs = F.softmax(outputs, dim=-1)
            all_class_confs += softmax_outputs.cpu()
            confidence_values, predicted_labels_batch = torch.max(softmax_outputs, 1)
            confs += confidence_values.cpu().tolist()
            pred_labels += predicted_labels_batch.cpu().tolist()

            corrects += torch.sum(preds == labels).item()
            totals += labels.size(0)
            for c in range(args.num_classes):
                class_corrects[c] += torch.sum((preds == c) & (labels == c)).item()
                class_totals[c] += torch.sum(labels == c).item()
            loss = criterion(outputs, labels)
            val_loss += loss.cpu().tolist()

    all_class_confs = torch.stack(all_class_confs).numpy()
    all_logits = torch.cat(all_logits).numpy()
    test_acc = corrects / totals
    class_acc = [class_corrects[c] / class_totals[c] if class_totals[c] > 0 else 0 for c in range(args.num_classes)]

    return confs, pred_labels, test_acc, class_acc, all_class_confs, all_logits


class FC_NN(nn.Module):
    """
    Fully connected weak classifier for simulating instance-level noisy labels.
    """
    def __init__(self, args):
        super(FC_NN, self).__init__()
        self.input_size = args.window_size * args.feature
        self.dropout_rate, self.num_classes = args.dropout_rate, args.num_classes
        self.fc1 = nn.Linear(self.input_size, self.input_size // 2)
        self.fc2 = nn.Linear(self.input_size // 2, self.input_size // 4)
        self.fc3 = nn.Linear(self.input_size // 4, self.num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(self.dropout_rate)

    def forward(self, x):
        out = x.view(x.shape[0], -1)
        out = self.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.relu(self.fc2(out))
        out = self.dropout(out)
        out = self.fc3(out)
        return out
