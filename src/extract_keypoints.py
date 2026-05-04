# -*- coding: utf-8 -*-
"""
Created on Thu Mar  5 15:14:07 2026

@author: austi
"""

import os
import cv2
import numpy as np
from mmpose.apis import inference_topdown, init_model
from mmdet.apis import init_detector, inference_detector
from mmengine.registry import init_default_scope

# -------------------------
# Paths
# -------------------------

GOOD_PATH = r"C:\Users\austi\Documents\Spring 2025\Post Graduate Project A\Dataset\Good"
BAD_PATH = r"C:\Users\austi\Documents\Spring 2025\Post Graduate Project A\Dataset\Bad"

SAVE_PATH = r"C:\Users\austi\Documents\Spring 2025\Post Graduate Project A\Features"

os.makedirs(SAVE_PATH, exist_ok=True)

# -------------------------
# Load Models
# -------------------------

device = "cuda:0"

det_config = r"C:\Users\austi\Documents\Spring 2025\Post Graduate Project A\configs\configs_mmdet\faster_rcnn\faster-rcnn_r50_fpn_1x_coco.py"
det_checkpoint = r"C:\Users\austi\Documents\Spring 2025\Post Graduate Project A\Checkpoints\faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth"

pose_config = r"C:\Users\austi\Documents\Spring 2025\Post Graduate Project A\configs\configs_mmpose\configs\body_2d_keypoint\topdown_heatmap\coco\td-hm_hrnet-w32_8xb64-210e_coco-256x192.py"
pose_checkpoint = r"C:\Users\austi\Documents\Spring 2025\Post Graduate Project A\Checkpoints\hrnet_w32_coco_256x192-c78dce93_20200708.pth"

init_default_scope('mmdet')
det_model = init_detector(det_config, det_checkpoint, device=device)

init_default_scope('mmpose')
pose_model = init_model(pose_config, pose_checkpoint, device=device)

# -------------------------
# Process Video
# -------------------------

def process_video(video_path):

    cap = cv2.VideoCapture(video_path)
    keypoints_sequence = []

    while True:

        ret, frame = cap.read()
        if not ret:
            break

        # Detection
        init_default_scope('mmdet')
        det_results = inference_detector(det_model, frame)

        pred = det_results.pred_instances

        bboxes = pred.bboxes.cpu().numpy()
        scores = pred.scores.cpu().numpy()
        labels = pred.labels.cpu().numpy()

        mask = (labels == 0) & (scores > 0.5)

        person_bboxes = bboxes[mask]

        # If no person detected, skip frame
        if person_bboxes.shape[0] == 0:
            continue

        # Pose estimation
        init_default_scope('mmpose')

        pose_results = inference_topdown(
            pose_model,
            frame,
            person_bboxes
        )

        # If pose detection failed
        if pose_results is None or len(pose_results) == 0:
            continue

        keypoints = pose_results[0].pred_instances.keypoints

        if keypoints is None or len(keypoints) == 0:
            continue

        keypoints = keypoints[0]

        keypoints_sequence.append(keypoints.flatten())

    cap.release()

    return np.array(keypoints_sequence)

# -------------------------
# Process Dataset
# -------------------------

def process_folder(folder, label):

    for video in os.listdir(folder):

        path = os.path.join(folder, video)

        print("Processing:", video)

        features = process_video(path)

        save_name = video.replace(".mp4", ".npy")

        np.save(os.path.join(SAVE_PATH, save_name), features)

# Run
process_folder(GOOD_PATH, "good")
process_folder(BAD_PATH, "bad")