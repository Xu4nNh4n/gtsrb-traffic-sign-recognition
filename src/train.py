import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.optim import lr_scheduler
from data_loader import get_data_loaders, NUM_CLASSES
from model import TrafficSignResNet18

# Cấu hình huấn luyện
EPOCHS = 40
LEARNING_RATE = 0.0005 # MobileNetV3 pre-trained nên dùng LR nhỏ để ổn định
PATIENCE = 10
CHECKPOINT_VERSION = 3  # Version 3: Chuyển sang ResNet18
LABEL_MAPPING_VERSION = 2  # Nhãn train/val đã map về ClassId thật (0..42).

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_SAVE_PATH = os.path.join(root_dir, 'models', 'traffic_sign_model.pth')
CHECKPOINT_PATH = os.path.join(root_dir, 'models', 'checkpoint.pth')
PLOT_SAVE_PATH = os.path.join(root_dir, 'results', 'training_curves.png')

class FocalLoss(nn.Module):
    """
    Focal Loss: Đặc trị vấn đề mất cân bằng dữ liệu.
    Tăng trọng số cho các mẫu khó (ít xuất hiện), giảm cho mẫu dễ.
    """
    def __init__(self, alpha=1, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

def save_checkpoint(state, filename=CHECKPOINT_PATH):
    torch.save(state, filename)

def load_checkpoint(model, optimizer, scheduler, device):
    default_history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    if os.path.isfile(CHECKPOINT_PATH):
        print(f"  => Khôi phục tiến trình từ: {CHECKPOINT_PATH}")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
        checkpoint_version = checkpoint.get("checkpoint_version", 1)
        if checkpoint_version != CHECKPOINT_VERSION:
            print("  => Checkpoint cũ không tương thích (khác version), sẽ train mới từ đầu.")
            return 0, 0.0, default_history
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        history = checkpoint.get('history', default_history)
        return checkpoint['epoch'], checkpoint['best_acc'], history
    return 0, 0.0, default_history

def plot_history(history):
    """Vẽ và cập nhật biểu đồ Loss/Accuracy."""
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Biểu đồ Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    plt.plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Biểu đồ Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], 'b-', label='Train Acc')
    plt.plot(epochs, history['val_acc'], 'r-', label='Val Acc')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(PLOT_SAVE_PATH)
    plt.close() # Đóng để tránh tốn RAM

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Đang huấn luyện ResNet18 trên: {device}")

    train_loader, val_loader, test_loader = get_data_loaders()
    model = TrafficSignResNet18().to(device)

    # In tổng số tham số
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Tổng tham số: {total_params:,}  |  Trainable: {trainable_params:,}")

    # Sử dụng Focal Loss thay cho CrossEntropy
    criterion = FocalLoss(gamma=2.0)
    
    # Optimizer AdamW: Tốt hơn cho mô hình có Dropout và Weight Decay
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)

    steps_per_epoch = len(train_loader)
    scheduler = lr_scheduler.OneCycleLR(
        optimizer, max_lr=LEARNING_RATE*5, epochs=EPOCHS, 
        steps_per_epoch=steps_per_epoch
    )

    start_epoch, best_val_acc, history = load_checkpoint(model, optimizer, scheduler, device)
    no_improve_count = 0  # Đếm số epoch không cải thiện (Early Stopping)

    print(f"\n{'='*70}")
    print(f"Bắt đầu train từ epoch {start_epoch+1}/{EPOCHS} | LR: {LEARNING_RATE} | Patience: {PATIENCE}")
    print(f"{'='*70}\n")

    for epoch in range(start_epoch, EPOCHS):
        epoch_start = time.time()
        
        # --- Train ---
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            _, pred = outputs.max(1)
            total += labels.size(0)
            correct += pred.eq(labels).sum().item()
        
        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct / total
        
        # --- Validation ---
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_running_loss += loss.item()
                _, pred = outputs.max(1)
                val_total += labels.size(0)
                val_correct += pred.eq(labels).sum().item()
        
        val_loss = val_running_loss / len(val_loader)
        val_acc = 100. * val_correct / val_total
        epoch_time = time.time() - epoch_start

        # Lưu lịch sử
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        # Vẽ biểu đồ
        plot_history(history)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    'state_dict': model.state_dict(),
                    'model_arch': 'TrafficSignResNet18',
                    'label_mapping_version': LABEL_MAPPING_VERSION,
                },
                MODEL_SAVE_PATH,
            )
            no_improve_count = 0
            improved = " ★ BEST"
        else:
            no_improve_count += 1
            improved = ""

        save_checkpoint({
            'checkpoint_version': CHECKPOINT_VERSION,
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_acc': best_val_acc,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'history': history
        })

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch [{epoch+1:2d}/{EPOCHS}] "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | "
              f"LR: {current_lr:.6f} | "
              f"Time: {epoch_time:.1f}s{improved}")

        # Early Stopping
        if no_improve_count >= PATIENCE:
            print(f"\n⚠ Early stopping! Không cải thiện sau {PATIENCE} epoch liên tiếp.")
            break

    print(f"\n{'='*70}")
    print(f"Kết thúc train. Best Val Acc: {best_val_acc:.2f}%")
    print(f"{'='*70}")

    if os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)
        print("\n✅ Đã hoàn thành huấn luyện. Đã dọn dẹp file checkpoint.")

    # --- ĐÁNH GIÁ CUỐI CÙNG TRÊN TẬP TEST ---
    model_payload = torch.load(MODEL_SAVE_PATH, map_location=device, weights_only=False)
    if isinstance(model_payload, dict) and 'state_dict' in model_payload:
        model.load_state_dict(model_payload['state_dict'])
    else:
        model.load_state_dict(model_payload)
    model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, pred = outputs.max(1)
            test_total += labels.size(0)
            test_correct += pred.eq(labels).sum().item()
    
    print(f"\n🎯 Test Accuracy: {100. * test_correct / test_total:.2f}%")
    print(f"{'='*70}")

if __name__ == '__main__':
    train()