# -*- coding: utf-8 -*-
"""
Created on Fri Feb 20 14:00:08 2026

@author: austi
"""


import torch
import mmcv
import numpy
import cv2
import torch
import numpy as np
import mmdet
import mmpose
from mmengine.registry import init_default_scope
from mmdet.utils import register_all_modules as register_mmdet
from mmpose.utils import register_all_modules as register_mmpose


register_mmdet()
register_mmpose()

print("Torch:", torch.__version__)
print("MMCV:", mmcv.__version__)
print("MMPose:", mmpose.__version__)
print("NumPy:", numpy.__version__)
print(mmdet.__version__)



from pkg_resources import get_distribution
from mmpose.apis import init_model
from mmpose.apis import inference_topdown
from mmpose.visualization import PoseLocalVisualizer
from mmdet.apis import init_detector, inference_detector

# ==============================
# 1️⃣ Setup Devicea
# ==============================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ==============================
# 2️⃣ Load Person Detector
# ==============================

det_config = "C:/Users/austi/Documents/Spring 2025/Post Graduate Project A/configs/configs_mmdet/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py"

det_checkpoint = "C:/Users/austi/Documents/Spring 2025/Post Graduate Project A/Checkpoints/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth"

det_model = init_detector(det_config, det_checkpoint, device=device)

# ==============================
# 3️⃣ Load HRNet Pose Model
# ==============================
pose_config = "C:/Users/austi/Documents/Spring 2025/Post Graduate Project A/configs/configs_mmpose/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w32_8xb64-210e_coco-256x192.py"
pose_checkpoint = "C:/Users/austi/Documents/Spring 2025/Post Graduate Project A/Checkpoints/hrnet_w32_coco_256x192-c78dce93_20200708.pth"

pose_model = init_model(pose_config, pose_checkpoint, device=device)

# ==============================
# 4️⃣ Start Webcam
# ==============================
cap = cv2.VideoCapture(0)

print("Press 'q' to quit")

visualizer = PoseLocalVisualizer()
visualizer.set_dataset_meta(pose_model.dataset_meta)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --- Detection ---
    init_default_scope('mmdet')
    mmdet_results = inference_detector(det_model, frame)

    pred_instances = mmdet_results.pred_instances
    bboxes = pred_instances.bboxes.cpu().numpy()
    scores = pred_instances.scores.cpu().numpy()
    labels = pred_instances.labels.cpu().numpy()

    person_mask = (labels == 0) & (scores > 0.5)
    person_bboxes = bboxes[person_mask]
    
    # --- Pose ---
    init_default_scope('mmpose')
    
    pose_results = inference_topdown(
    pose_model,
    frame,
    person_bboxes,
    bbox_format='xyxy'
    )

    # --- Draw Keypoints ---
    if len(pose_results) > 0:
        frame = visualizer.add_datasample(
            'result',
            frame,
            data_sample=pose_results[0],
            draw_gt=False,
            draw_heatmap=False,
            show=False
        )

    cv2.imshow("HRNet Pose Estimation", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()