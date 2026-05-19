import sys
import os
from tqdm import tqdm

prj_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, prj_path)

import cv2
import torch
import numpy as np
import onnxruntime as ort
from lib.test.tracker.data_utils import Preprocessor
from lib.train.data.processing_utils import sample_target
from lib.utils.box_ops import clip_box

# =========================================
# 1. Load ONNX model
# =========================================
session = ort.InferenceSession("sglatrack.onnx",
                                providers=["CUDAExecutionProvider"])

preprocessor = Preprocessor()

# =========================================
# Config
# =========================================
template_factor = 2.0
template_size   = 128
search_factor   = 4.0
search_size     = 256

ROOT_DIR    = r"F:\My_workspace\SGLATrack_copy\data\seq_test_onnx"   # ← folder chứa các folder con
OUTPUT_DIR  = r"F:\My_workspace\SGLATrack_copy\results_onnx"    # ← folder lưu kết quả
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================
# Lấy danh sách folder con
# =========================================
sequences = sorted([
    d for d in os.listdir(ROOT_DIR)
    if os.path.isdir(os.path.join(ROOT_DIR, d))
])

for seq_name in tqdm(sequences):
    seq_dir    = os.path.join(ROOT_DIR, seq_name)
    video_path = os.path.join(seq_dir, f"{seq_name}.mp4")
    gt_path    = os.path.join(seq_dir, "groundtruth_rect.txt")

    # Kiểm tra file tồn tại
    if not os.path.exists(video_path):
        print(f"[SKIP] Video không tìm thấy: {video_path}")
        continue
    if not os.path.exists(gt_path):
        print(f"[SKIP] GT không tìm thấy: {gt_path}")
        continue

    print(f"[RUN] {seq_name}")

    # =========================================
    # Đọc init bbox từ dòng đầu groundtruth
    # =========================================
    with open(gt_path, "r") as f:
        first_line = f.readline().strip()

    # Hỗ trợ cả dấu "," và dấu cách
    init_bbox = [float(v) for v in first_line.replace(",", " ").split()]
    # init_bbox = [x, y, w, h]

    # =========================================
    # Đọc frame đầu tiên
    # =========================================
    cap = cv2.VideoCapture(video_path)
    ret, first_frame = cap.read()
    if not ret:
        print(f"[SKIP] Không đọc được frame đầu: {video_path}")
        cap.release()
        continue

    first_frame_rgb = cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)

    # =========================================
    # Initialize template (1 lần / video)
    # =========================================
    z_patch_arr, resize_factor_z, z_amask_arr = sample_target(
        first_frame_rgb, init_bbox, template_factor, output_sz=template_size
    )
    template_tensor = preprocessor.process(z_patch_arr, z_amask_arr)
    template_np = template_tensor.tensors.detach().cpu().numpy()

    state = init_bbox.copy()

    # Lưu kết quả
    pred_results = []
    # Ghi frame đầu tiên dùng gt làm init
    pred_results.append(init_bbox)

    # =========================================
    # Track — lặp từng frame
    # =========================================
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        H, W, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Crop search region
        x_patch_arr, resize_factor, x_amask_arr = sample_target(
            frame_rgb, state, search_factor, output_sz=search_size
        )
        search_tensor = preprocessor.process(x_patch_arr, x_amask_arr)
        search_np = search_tensor.tensors.detach().cpu().numpy()

        # ONNX inference
        pred_boxes, score_map, size_map, offset_map = session.run(
            ["pred_boxes", "score_map", "size_map", "offset_map"],
            {"template": template_np, "search": search_np}
        )

        # Tính bbox
        pred_boxes = torch.from_numpy(pred_boxes).view(-1, 4)
        pred_box = (pred_boxes.mean(dim=0) * search_size / resize_factor).tolist()

        # Map về tọa độ ảnh gốc
        cx_prev  = state[0] + 0.5 * state[2]
        cy_prev  = state[1] + 0.5 * state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * search_size / resize_factor
        cx_real  = cx + (cx_prev - half_side)
        cy_real  = cy + (cy_prev - half_side)
        state = clip_box(
            [cx_real - 0.5*w, cy_real - 0.5*h, w, h], H, W, margin=10
        )

        pred_results.append(list(state))

    cap.release()

    # =========================================
    # Lưu kết quả ra file
    # =========================================
    out_file = os.path.join(OUTPUT_DIR, f"{seq_name}.txt")
    with open(out_file, "w") as f:
        for box in pred_results:
            f.write(",".join([f"{v:.4f}" for v in box]) + "\n")

    print(f"[DONE] {seq_name} → {out_file} ({len(pred_results)} frames)")

print("\nHoàn thành tất cả sequences.")