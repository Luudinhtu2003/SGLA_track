import cv2
import os
import numpy as np
from tqdm import tqdm

# ===== PATH =====
img_dir = r"F:\My_workspace\SGLATrack\data\UAV123\data_seq\UAV123\uav1"
pred_file = r"F:\My_workspace\SGLATrack\lib\test\tracking_results\sglatrack\deit_distilled\uav123\uav_uav1_1.txt"
gt_file = r"F:\My_workspace\SGLATrack\data\UAV123\anno\UAV123\uav1_1.txt"
time_file = r"F:\My_workspace\SGLATrack\lib\test\tracking_results\sglatrack\deit_distilled\uav123\uav_uav1_1_time.txt"

# ===== LOAD DATA =====
preds = np.loadtxt(pred_file, delimiter='\t')   # (N,4)
gts   = np.loadtxt(gt_file, delimiter=',')     # (N,4)
times = np.loadtxt(time_file)                  # (N,)

img_files = sorted(os.listdir(img_dir))

# ===== VIDEO WRITER =====
h, w = cv2.imread(os.path.join(img_dir, img_files[0])).shape[:2]
out = cv2.VideoWriter("tracking_result.mp4",
                      cv2.VideoWriter_fourcc(*'mp4v'),
                      30, (w, h))

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0]+boxA[2], boxB[0]+boxB[2])
    yB = min(boxA[1]+boxA[3], boxB[1]+boxB[3])

    inter = max(0, xB-xA) * max(0, yB-yA)
    areaA = boxA[2]*boxA[3]
    areaB = boxB[2]*boxB[3]

    return inter / (areaA + areaB - inter + 1e-6)

# ===== LOOP =====
for i, img_name in tqdm(enumerate(img_files), total=len(img_files)):
    img = cv2.imread(os.path.join(img_dir, img_name))

    pred = preds[i]
    gt   = gts[i]

    # Draw GT (green)
    # Draw GT (green)
    if gt is not None and not np.isnan(gt).any():
        cv2.rectangle(img,
                    (int(gt[0]), int(gt[1])),
                    (int(gt[0] + gt[2]), int(gt[1] + gt[3])),
                    (0, 255, 0), 2)

    # Draw Prediction (red)
    if pred is not None and not np.isnan(pred).any():
        cv2.rectangle(img,
                    (int(pred[0]), int(pred[1])),
                    (int(pred[0] + pred[2]), int(pred[1] + pred[3])),
                    (0, 0, 255), 2)

    # IoU
    iou = compute_iou(pred, gt)

    # FPS
    fps = 1.0 / times[i] if times[i] > 0 else 0

    # Text
    cv2.putText(img, f"Frame: {i}", (20,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    cv2.putText(img, f"IoU: {iou:.2f}", (20,60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    cv2.putText(img, f"FPS: {fps:.2f}", (20,90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    out.write(img)

out.release()
print("Saved video: tracking_result_uav_1_1.mp4")