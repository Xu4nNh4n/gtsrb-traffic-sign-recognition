# 🚦 Nhận diện Biển báo Giao thông (Traffic Sign Recognition)

Đồ án sử dụng mạng **ResNet-18** (Transfer Learning từ ImageNet) xây dựng trên **PyTorch** để nhận diện **43 loại biển báo** giao thông từ bộ dữ liệu GTSRB.

## Kết quả đạt được

| Metric | Giá trị |
|---|---|
| **Test Accuracy** | **99.71%** (12,593/12,630) |
| Kiến trúc | ResNet-18 + Custom Classifier |
| Tổng tham số | ~11.2M |
| Kích thước model | ~45MB |
| Loss function | Focal Loss (γ=2.0) |
| Optimizer | AdamW (lr=0.0005, weight_decay=0.01) |
| Scheduler | OneCycleLR |
| Input size | 48×48 RGB |

## Cấu trúc thư mục

```
Đồ án/
├── app.py                  ← GUI chính (Tkinter dark theme)
├── requirements.txt        ← Danh sách thư viện
├── README.md
├── src/                    ← Mã nguồn chính
│   ├── model.py            ← Kiến trúc ResNet-18
│   ├── train.py            ← Huấn luyện + Early Stopping
│   ├── evaluate.py         ← Đánh giá + xuất báo cáo
│   ├── predict.py          ← Module dự đoán (Top-K)
│   ├── data_loader.py      ← Xử lý dữ liệu + Augmentation
│   └── gradcam.py          ← Grad-CAM (Explainable AI)
├── models/                 ← Trọng số model đã train
│   └── traffic_sign_model.pth
├── data/                   ← Bộ dữ liệu GTSRB
│   └── archive/
├── results/                ← Biểu đồ, báo cáo đánh giá
└── docs/                   ← Tài liệu dự án
```

## Cách chạy dự án

### 1. Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### 2. Huấn luyện mô hình (nếu chưa có file .pth)
```bash
python src/train.py
```

### 3. Chạy giao diện nhận diện
```bash
python app.py
```

### 4. Đánh giá mô hình
```bash
python src/evaluate.py
```

## Tính năng chính

- **Nhận diện 43 loại biển báo** với độ chính xác ~99.7%
- **ResNet-18 + Transfer Learning** — pretrained trên ImageNet, fine-tune cho GTSRB
- **Focal Loss + AdamW** — xử lý mất cân bằng dữ liệu, hội tụ ổn định
- **Data Augmentation** — Rotation, Affine, ColorJitter, Normalize ImageNet
- **Giao diện GUI** dark theme với 3 tab:
  - ⚡ **Nhận diện** — chọn ảnh hoặc webcam, xem Top-5 kết quả
  - 🔬 **Tiền xử lý** — trực quan 6 bước pipeline xử lý ảnh
  - 🧠 **Phân tích đặc trưng** — Grad-CAM giải thích vùng model tập trung
- **Webcam** — chế độ Capture & Predict
- **Lịch sử nhận diện** — lưu trữ và quản lý các lần nhận diện

## Công nghệ sử dụng

- **Framework**: PyTorch + torchvision
- **Model**: ResNet-18 (pretrained ImageNet)
- **GUI**: Tkinter
- **Dataset**: GTSRB (German Traffic Sign Recognition Benchmark)
- **Explainability**: Grad-CAM
