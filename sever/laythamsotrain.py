import torch
from pprint import pprint

# Nạp tệp .pt lên CPU (cần weights_only=False để đọc được dictionary của Ultralytics)
ckpt = torch.load("fire_smoke.pt", map_location="cpu", weights_only=False)

print("=== 1. THÔNG TIN CHUNG ===")
print("Epoch dừng:", ckpt.get("epoch"))  # Giá trị -1 nghĩa là đã train xong và lược bỏ optimizer
print("Best fitness:", ckpt.get("best_fitness"))
print("Ngày lưu:", ckpt.get("date"))
print("Phiên bản Ultralytics:", ckpt.get("version"))

print("\n=== 2. THÔNG SỐ HUẤN LUYỆN (TRAIN ARGS) ===")
pprint(ckpt.get("train_args", {}))

print("\n=== 3. CHỈ SỐ ĐÁNH GIÁ TỐT NHẤT (TRAIN METRICS) ===")
pprint(ckpt.get("train_metrics", {}))