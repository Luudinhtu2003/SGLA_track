import os
import cv2
from tqdm import tqdm

# =========================================
# Config
# =========================================
ROOT_DIR   = r"F:\My_workspace\SGLATrack_copy\data\seq_test_onnx"   # folder chứa các folder con video
PRED_DIR   = r"F:\My_workspace\SGLATrack_copy\results_onnx"    # folder chứa các file .txt bbox pred
OUTPUT_DIR = r"F:\My_workspace\SGLATrack_copy\visualized" # folder lưu video output
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================
# Hàm đọc bbox từ file txt
# =========================================
def read_boxes(filepath):
    boxes = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            vals = [float(v) for v in line.replace(",", " ").split()]
            boxes.append(vals)
    return boxes

# =========================================
# Lặp qua từng sequence
# =========================================
sequences = sorted([
    d for d in os.listdir(ROOT_DIR)
    if os.path.isdir(os.path.join(ROOT_DIR, d))
])

for seq_name in tqdm(sequences):
    video_path = os.path.join(ROOT_DIR, seq_name, f"{seq_name}.mp4")
    pred_path  = os.path.join(PRED_DIR, f"{seq_name}.txt")
    gt_path    = os.path.join(ROOT_DIR, seq_name, "groundtruth_rect.txt")
    out_path   = os.path.join(OUTPUT_DIR, f"{seq_name}.mp4")

    # Kiểm tra file bắt buộc
    if not os.path.exists(video_path):
        print(f"[SKIP] Video không tìm thấy: {video_path}")
        continue
    if not os.path.exists(pred_path):
        print(f"[SKIP] Pred không tìm thấy: {pred_path}")
        continue

    print(f"[RUN] {seq_name}")

    # Đọc pred và gt
    pred_boxes = read_boxes(pred_path)
    gt_boxes   = read_boxes(gt_path) if os.path.exists(gt_path) else []

    # Mở video
    cap    = cv2.VideoCapture(video_path)
    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Vẽ Ground Truth — màu đỏ
        if frame_id < len(gt_boxes):
            x, y, w, h = [int(v) for v in gt_boxes[frame_id]]
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(frame, "GT", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # Vẽ Pred — màu xanh lá
        if frame_id < len(pred_boxes):
            x, y, w, h = [int(v) for v in pred_boxes[frame_id]]
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, "Pred", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Frame counter
        cv2.putText(frame, f"Frame: {frame_id}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        writer.write(frame)
        frame_id += 1

    cap.release()
    writer.release()
    print(f"[DONE] {seq_name} → {out_path} ({frame_id} frames)")

print("\nHoàn thành tất cả sequences.")