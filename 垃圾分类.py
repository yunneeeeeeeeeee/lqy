import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from tqdm import tqdm
from multiprocessing import freeze_support

# ====================== 1. 配置参数（适配CPU+维度修正） ======================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "E:\\Garbage classification"
CLASSES = ["trash", "plastic", "paper", "metal", "glass", "cardboard"]
NUM_CLASSES = len(CLASSES)

# 超参数优化（适配CPU）
BATCH_SIZE = 8  # 减小批次，降低CPU内存占用
EPOCHS = 60
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 15
DROPOUT_RATE = 0.3
HIDDEN_SIZE = 256
NUM_LAYERS = 1
SEQ_LENGTH = 64
EMBEDDING_DIM = 128
CNN_OUT_DIM = 512  # ResNet18输出维度，固定为512

# ====================== 2. 数据预处理（极致增强） ======================
# 训练集增强
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(p=0.6),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(45),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.2),
    transforms.RandomGrayscale(p=0.2),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.2))
])

# 验证/测试集增强
val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# 基础数据集类
class GarbageDataset(Dataset):
    def __init__(self, data_dir, classes, transform=None):
        self.data_dir = data_dir
        self.classes = classes
        self.transform = transform
        self.image_paths = []
        self.labels = []

        for idx, cls in enumerate(classes):
            cls_dir = os.path.join(data_dir, cls)
            if not os.path.exists(cls_dir):
                raise FileNotFoundError(f"类别文件夹不存在：{cls_dir}")
            img_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
            for img_name in os.listdir(cls_dir):
                if img_name.lower().endswith(img_extensions):
                    self.image_paths.append(os.path.join(cls_dir, img_name))
                    self.labels.append(idx)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image.float(), torch.tensor(label, dtype=torch.long)


# ====================== 3. 模型构建（维度修正+适配CPU） ======================
class AttentionLayer(nn.Module):
    def __init__(self, hidden_size):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x):
        attn_weights = torch.softmax(self.attention(x), dim=1)
        context_vector = torch.sum(x * attn_weights, dim=1)
        return context_vector, attn_weights


# 迁移学习+CNN-LSTM融合模型（维度修正）
class GarbageTransferModel(nn.Module):
    def __init__(self, num_classes, hidden_size, num_layers, dropout_rate):
        super().__init__()
        # 加载预训练ResNet18（修正weights参数，适配新版本torchvision）
        self.cnn_backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        # 冻结前10层参数
        for param in list(self.cnn_backbone.parameters())[:10]:
            param.requires_grad = False
        # 移除ResNet最后一层
        self.cnn_features = nn.Sequential(*list(self.cnn_backbone.children())[:-2])

        # 池化层：将ResNet输出的[batch, 512, 7, 7]转为[batch, 64, 512]（匹配SEQ_LENGTH）
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((SEQ_LENGTH, 1)),  # [batch, 512, 64, 1]
            nn.Flatten(2)  # [batch, 512, 64]
        )

        # LSTM层：输入维度固定为512（ResNet输出维度），修正之前的维度错误
        self.lstm = nn.LSTM(
            input_size=CNN_OUT_DIM,  # 固定为512，匹配ResNet输出
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate if num_layers > 1 else 0
        )

        # 注意力层
        self.attention = AttentionLayer(hidden_size * 2)

        # 分类头
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_size),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, num_classes)
        )

    def forward(self, x):
        # x: [batch_size, 3, 224, 224]
        batch_size = x.size(0)

        # CNN特征提取: [batch, 512, 7, 7]
        cnn_features = self.cnn_features(x)

        # 调整形状: [batch, 512, 64] → [batch, 64, 512]（匹配LSTM输入）
        cnn_features = self.pool(cnn_features).permute(0, 2, 1)

        # LSTM特征提取（维度匹配）
        lstm_out, _ = self.lstm(cnn_features)

        # 注意力机制
        context_vector, _ = self.attention(lstm_out)

        # 分类
        out = self.classifier(context_vector)
        return out


# ====================== 4. 训练函数（移除CPU不支持的半精度） ======================
def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip=1.0):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Training")
    for inputs, labels in pbar:
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # 移除CPU不支持的半精度训练
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # 梯度裁剪
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        # 统计指标
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        pbar.set_postfix({"loss": total_loss / len(loader), "acc": correct / total})

    avg_loss = total_loss / len(loader)
    avg_acc = correct / total
    return avg_loss, avg_acc


# ====================== 5. 验证函数 ======================
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = total_loss / len(loader)
    avg_acc = correct / total
    return avg_loss, avg_acc


# ====================== 主程序入口 ======================
if __name__ == '__main__':
    freeze_support()

    # 加载数据集
    full_dataset = GarbageDataset(DATA_DIR, CLASSES)
    train_size = int(0.7 * len(full_dataset))
    val_size = int(0.15 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size

    # 拆分数据集
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    # 应用不同变换
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_test_transform
    test_dataset.dataset.transform = val_test_transform

    # 数据加载器（适配CPU）
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 打印数据集信息
    print(f"训练集数量: {len(train_dataset)}")
    print(f"验证集数量: {len(val_dataset)}")
    print(f"测试集数量: {len(test_dataset)}")
    print(f"类别数: {NUM_CLASSES}")
    print(f"使用设备: {DEVICE}")

    # 初始化模型
    model = GarbageTransferModel(
        num_classes=NUM_CLASSES,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout_rate=DROPOUT_RATE
    ).to(DEVICE)

    # ====================== 训练配置 ======================
    # 类别加权损失
    class_counts = np.bincount(full_dataset.labels)
    class_weights = torch.tensor(1.0 / class_counts, dtype=torch.float).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # 优化器（分层学习率）
    optimizer = optim.AdamW([
        {'params': model.cnn_features.parameters(), 'lr': LEARNING_RATE / 10},
        {'params': list(model.lstm.parameters()) + list(model.attention.parameters()) + list(
            model.classifier.parameters())}
    ], lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2,
        eta_min=1e-6
    )

    # 训练记录
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    best_val_acc = 0.0
    best_model_weights = None
    early_stop_counter = 0

    # ====================== 训练循环 ======================
    print("\n开始训练...")
    for epoch in range(EPOCHS):
        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

        # 训练
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        # 验证
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)
        # 学习率更新
        scheduler.step()

        # 记录指标
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f"训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.4f}")
        print(f"验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.4f}")
        print(f"当前学习率: {scheduler.get_last_lr()[-1]:.6f}")

        # 保存最优模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_weights = model.state_dict()
            torch.save(best_model_weights, "./best_garbage_model.pth")
            early_stop_counter = 0
            print(f"保存最优模型，验证准确率: {best_val_acc:.4f}")
        else:
            early_stop_counter += 1
            print(f"早停计数器: {early_stop_counter}/{PATIENCE}")
            if early_stop_counter >= PATIENCE:
                print("早停触发，终止训练")
                break

    # ====================== 测试评估 ======================
    print("\n开始测试...")
    # 加载最优模型
    model.load_state_dict(torch.load("./best_garbage_model.pth", weights_only=True))
    test_loss, test_acc = validate(model, test_loader, criterion, DEVICE)
    print(f"\n测试集最终结果：")
    print(f"测试损失: {test_loss:.4f}, 测试准确率: {test_acc:.4f}")

    # 收集预测结果
    all_preds = []
    all_labels = []
    model.eval()
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # ====================== 可视化 ======================
    # 损失/准确率曲线
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss", color="blue")
    plt.plot(val_losses, label="Val Loss", color="red")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label="Train Acc", color="blue")
    plt.plot(val_accs, label="Val Acc", color="red")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("./loss_acc_curve.png")
    plt.show()

    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("./confusion_matrix.png")
    plt.show()

    # 分类报告
    print("\n分类报告：")
    print(classification_report(all_labels, all_preds, target_names=CLASSES))