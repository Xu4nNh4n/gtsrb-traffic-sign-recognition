import os
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from model import TrafficSignResNet18, IMG_SIZE

# Giá trị chuẩn hóa (giống data_loader)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Bảng tên 43 lớp biển báo
CLASS_NAMES = {
    0: "Giới hạn tốc độ 20km/h",
    1: "Giới hạn tốc độ 30km/h",
    2: "Giới hạn tốc độ 50km/h",
    3: "Giới hạn tốc độ 60km/h",
    4: "Giới hạn tốc độ 70km/h",
    5: "Giới hạn tốc độ 80km/h",
    6: "Hết giới hạn 80km/h",
    7: "Giới hạn tốc độ 100km/h",
    8: "Giới hạn tốc độ 120km/h",
    9: "Cấm vượt (xe cơ giới)",
    10: "Cấm vượt xe tải trên 3,5 tấn",
    11: "Giao lộ – nhường đường",
    12: "Đường ưu tiên",
    13: "Nhường đường",
    14: "Dừng lại (STOP)",
    15: "Cấm tất cả các loại phương tiện",
    16: "Cấm xe tải (trọng lượng trên 3.5 tấn)",
    17: "Cấm đi ngược chiều",
    18: "Chú ý nguy hiểm",
    19: "Chỗ ngoặt nguy hiểm vòng bên trái",
    20: "Chỗ ngoặt nguy hiểm vòng bên phải",
    21: "Nhiều chỗ ngoặt nguy hiểm liên tiếp (trái trước)",
    22: "Đường gồ ghề",
    23: "Đường trơn trượt",
    24: "Đường bị thu hẹp về phía bên phải",
    25: "Công trường đang thi công",
    26: "Tín hiệu đèn giao thông",
    27: "Người đi bộ cắt ngang đường",
    28: "Trẻ em qua đường",
    29: "Xe đạp qua đường",
    30: "Chú ý băng tuyết",
    31: "Động vật hoang dã qua đường",
    32: "Hết tất cả các lệnh cấm (tốc độ và cấm vượt)",
    33: "Bắt buộc rẽ phải",
    34: "Bắt buộc rẽ trái",
    35: "Bắt buộc đi thẳng",
    36: "Bắt buộc đi thẳng hoặc rẽ phải",
    37: "Bắt buộc đi thẳng hoặc rẽ trái",
    38: "Đi vòng sang phải (Tránh chướng ngại vật)",
    39: "Đi vòng sang trái (Tránh chướng ngại vật)",
    40: "Nơi giao nhau chạy theo vòng xuyến",
    41: "Hết lệnh cấm vượt",
    42: "Hết lệnh cấm xe tải vượt",
}

predict_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class TrafficSignPredictor:
    def __init__(self, model_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        if model_path is None:
            model_path = self._find_model(root_dir)

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Không tìm thấy model: {model_path}")

        self.model_path = model_path
        state_dict, metadata = self._load_model_payload(model_path)
        self.model_metadata = metadata

        self.model = TrafficSignResNet18(pretrained=False)
        try:
            self.model.load_state_dict(state_dict)
        except RuntimeError as exc:
            raise RuntimeError(
                "File trọng số (.pth) hiện hành là của kiến trúc cũ (MobileNetV3) nên không khớp với ResNet18. "
                "VUI LÒNG CHẠY LẠI: 'python src/train.py' để train model mới!"
            ) from exc
        self.model.to(self.device)
        self.model.eval()

    def _find_model(self, root_dir):
        """Tìm file model .pth trong thư mục models/"""
        candidates = [
            os.path.join(root_dir, 'models', 'traffic_sign_model.pth'),
            os.path.join(root_dir, 'models', 'traffic_sign_model_advanced.pth'),
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        raise FileNotFoundError("Không tìm thấy file model .pth trong models/")

    def _load_model_payload(self, model_path):
        payload = torch.load(model_path, map_location=self.device, weights_only=False)
        if isinstance(payload, dict) and 'state_dict' in payload:
            state_dict = payload['state_dict']
            metadata = {k: v for k, v in payload.items() if k != 'state_dict'}
        else:
            state_dict = payload
            metadata = {}

        if not isinstance(state_dict, dict):
            raise RuntimeError(f"Định dạng model không hợp lệ: {model_path}")

        return state_dict, metadata

    def get_gradcam_target_layer(self):
        return self.model.base_model.layer4[-1]

    def _load_and_transform(self, image_input):
        """Đọc ảnh và transform 1 lần duy nhất."""
        if isinstance(image_input, str):
            image = Image.open(image_input).convert('RGB')
        else:
            image = image_input.convert('RGB')
        return predict_transform(image).unsqueeze(0).to(self.device)

    def predict(self, image_input):
        image_tensor = self._load_and_transform(image_input)
        with torch.no_grad():
            logits = self.model(image_tensor)
            probs = F.softmax(logits, dim=1)
            confidence, class_id = probs.max(1)
        class_name = CLASS_NAMES.get(class_id.item(), "Không xác định")
        return class_name, confidence.item(), class_id.item()

    def predict_top_k(self, image_input, k=5):
        image_tensor = self._load_and_transform(image_input)
        with torch.no_grad():
            logits = self.model(image_tensor)
            probs = F.softmax(logits, dim=1)
            top_probs, top_ids = probs.topk(k, dim=1)
        results = []
        for i in range(k):
            cid = top_ids[0][i].item()
            conf = top_probs[0][i].item()
            name = CLASS_NAMES.get(cid, f"ID: {cid}")
            results.append((name, conf, cid))
        return results

    def predict_full(self, image_input, k=5):
        """Nhận diện 1 lần: trả về (top1, top_k) trong 1 forward pass."""
        image_tensor = self._load_and_transform(image_input)
        with torch.no_grad():
            logits = self.model(image_tensor)
            probs = F.softmax(logits, dim=1)
            top_probs, top_ids = probs.topk(k, dim=1)
        # Top-1
        best_id = top_ids[0][0].item()
        best_conf = top_probs[0][0].item()
        best_name = CLASS_NAMES.get(best_id, "Không xác định")
        top1 = (best_name, best_conf, best_id)
        # Top-k
        top_k = []
        for i in range(k):
            cid = top_ids[0][i].item()
            conf = top_probs[0][i].item()
            name = CLASS_NAMES.get(cid, f"ID: {cid}")
            top_k.append((name, conf, cid))
        return top1, top_k
