import torch
import torch.nn as nn
from torchvision import models

# Cấu hình chung
IMG_SIZE = 48
NUM_CLASSES = 43

class TrafficSignResNet18(nn.Module):
    """
    Sử dụng ResNet18:
    - Mạng Tích chập tiêu chuẩn (Standard Convolutions), giữ lại khả năng trích xuất hình khối thô tốt.
    - Cơ chế Skip-connection giúp hội tụ sâu mà không mất gradient.
    - Sử dụng pre-trained weights trên ImageNet. Rất phù hợp cho phân loại biển báo kích thước nhỏ.
    """
    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super(TrafficSignResNet18, self).__init__()
        
        # Load mô hình ResNet18
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.base_model = models.resnet18(weights=weights)
        
        # Thay đổi lớp Classifier cuối cùng để khớp với 43 lớp biển báo
        in_features = self.base_model.fc.in_features
        
        # Thiết kế khối phân loại (Classifier)
        self.base_model.fc = nn.Sequential(
            nn.Dropout(p=0.5, inplace=False),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3, inplace=False),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        return self.base_model(x)

if __name__ == "__main__":
    # Test thử kiến trúc
    model = TrafficSignResNet18()
    test_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    output = model(test_input)
    print(f"Kiến trúc ResNet18 sẵn sàng!")
    print(f"Input shape: {test_input.shape}")
    print(f"Output shape: {output.shape} (43 classes)")
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Tổng số tham số: {total_params:,}")