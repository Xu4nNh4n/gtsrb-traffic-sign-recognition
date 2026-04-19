import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

class GradCAM:
    """
    Tạo bản đồ nhiệt (Heatmap) Grad-CAM để giải thích dự đoán của mô hình CNN.
    Trích xuất gradient và activation từ lớp convolutional cuối cùng.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        
        # Đăng ký hooks và lưu lại handles để gỡ bỏ sau
        self.hook_handles.append(self.target_layer.register_forward_hook(self.save_activation))
        self.hook_handles.append(self.target_layer.register_full_backward_hook(self.save_gradient))
        
    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
        
    def remove_hooks(self):
        """Gỡ bỏ các hooks để tránh rò rỉ bộ nhớ hoặc tính toán sai lệch lần sau."""
        for handle in self.hook_handles:
            handle.remove()

    def generate_cam(self, input_tensor, target_class=None, return_steps=False):
        try:
            self.model.eval()
            self.model.zero_grad()
            
            # Forward pass
            output = self.model(input_tensor)
            
            if target_class is None:
                target_class = output.argmax(dim=1).item()
                
            # Backward pass
            score = output[0, target_class]
            score.backward(retain_graph=True)
            
            # Lấy dữ liệu
            gradients = self.gradients[0].cpu().data.numpy()
            activations = self.activations[0].cpu().data.numpy()
            
            # Tính trọng số (GAP)
            weights = np.mean(gradients, axis=(1, 2))
            
            # Weighted sum
            cam = np.zeros(activations.shape[1:], dtype=np.float32)
            for i, w in enumerate(weights):
                cam += w * activations[i]
                
            # ReLU và Chuẩn hóa sơ bộ
            cam = np.maximum(cam, 0)
            
            # --- KỸ THUẬT NÂNG CAO: LÀM SẮC NÉT VÙNG TẬP TRUNG ---
            # 1. Dùng hàm mũ để làm nổi bật vùng "đỉnh", thu hẹp vùng "rìa"
            cam = cam ** 1.5 
            
            # 2. Loại bỏ nhiễu nền (Thresholding)
            # Chỉ giữ lại những vùng có nhiệt độ > 15% so với mức cao nhất
            cam_max_val = np.max(cam)
            if cam_max_val > 0:
                cam[cam < 0.15 * cam_max_val] = 0
            # --------------------------------------------------
            
            cam_raw = cam.copy()
            
            cam_min, cam_max = np.min(cam), np.max(cam)
            if cam_max - cam_min != 0:
                cam = (cam - cam_min) / (cam_max - cam_min)
                cam_raw = (cam_raw - cam_min) / (cam_max - cam_min)
            else:
                cam = np.zeros_like(cam)
                cam_raw = np.zeros_like(cam_raw)
                
            # Resize
            cam_img = Image.fromarray(np.uint8(cam * 255))
            cam_img = cam_img.resize((input_tensor.shape[3], input_tensor.shape[2]), Image.LANCZOS)
            cam_resized = np.array(cam_img) / 255.0
            
            if return_steps:
                steps_data = {
                    'activations': activations,
                    'gradients': gradients,
                    'weights': weights,
                    'cam_raw': cam_raw
                }
                return cam_resized, target_class, steps_data
                
            return cam_resized, target_class
        finally:
            # LUÔN LUÔN gỡ hooks sau khi xong việc
            self.remove_hooks()

def overlay_cam_on_image(original_image_path, cam, alpha=0.55):
    """
    Chồng heatmap (Grad-CAM) lên ảnh gốc với độ tương phản cao.
    """
    if isinstance(original_image_path, str):
        img = Image.open(original_image_path).convert('RGB')
    else:
        img = original_image_path.convert('RGB')
        
    # Làm rực rỡ vùng tập trung
    cam_high_contrast = cam ** 1.2
    heatmap = plt.cm.jet(cam_high_contrast)[:, :, :3] * 255
    heatmap = Image.fromarray(np.uint8(heatmap))
    
    # Kéo giãn ảnh heatmap ra bằng đúng kích thước ảnh gốc
    heatmap = heatmap.resize(img.size, Image.LANCZOS)
    
    # Trộn ảnh gốc và heatmap
    overlay = Image.blend(img, heatmap, alpha)
    return overlay
