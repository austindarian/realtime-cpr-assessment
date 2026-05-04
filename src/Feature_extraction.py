# -*- coding: utf-8 -*-
"""
Created on Sun Mar  8 15:19:03 2026

@author: austi
"""

import numpy as np
import os

def compute_angle(a, b, c):

    ba = a - b
    bc = c - b

    denom = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denom == 0:
        return np.nan

    cosine = np.dot(ba, bc) / denom
    cosine = np.clip(cosine, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine))

    return angle




data_folder = "C:/Users/austi/Documents/Spring 2025/Post Graduate Project A/Features"   # folder containing .npy files

X = []
y = []

for file in os.listdir(data_folder):

    data = np.load(os.path.join(data_folder, file))

    elbow_angles = []

    for frame in data:

        frame = frame.reshape(17,2)

        left_shoulder = frame[5]
        left_elbow = frame[7]
        left_wrist = frame[9]

        angle = compute_angle(left_shoulder, left_elbow, left_wrist)

        elbow_angles.append(angle)
        
    elbow_angles = np.array(elbow_angles)
    elbow_angles = elbow_angles[~np.isnan(elbow_angles)]

    mean_angle = np.mean(elbow_angles)
    min_angle = np.min(elbow_angles)
    std_angle = np.std(elbow_angles)

    features = [mean_angle, min_angle, std_angle]

    X.append(features)

    if "good" in file:
        y.append(1)
    else:
        y.append(0)

X = np.array(X)
y = np.array(y)

np.save("features.npy", X)
np.save("labels.npy", y)