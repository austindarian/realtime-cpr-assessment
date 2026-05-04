# -*- coding: utf-8 -*-
"""
Created on Tue Mar 17 10:17:25 2026

@author: austi
"""

# -*- coding: utf-8 -*-


import cv2
import numpy as np
import joblib             #to load .pkl model
from scipy.signal import find_peaks
from mmpose.apis import MMPoseInferencer
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

MODEL_PATH    = "cpr_model.pkl" #random forest classifier
WINDOW_SIZE   = 90        # rolling buffer frames (~3 s at 30 fps)
WEBCAM_FPS    = 30

# Frequency zones (bpm)
FREQ_PASS_MIN  = 100
FREQ_PASS_MAX  = 120
FREQ_WARN_MIN  =  90
FREQ_WARN_MAX  = 130

# Depth zones (cm)
DEPTH_PASS_MIN = 5.0  # 5.0-6.0 cm is the AHA ideal range
DEPTH_PASS_MAX = 6.0
DEPTH_WARN_MIN = 4.0  # 4.0-4.9 or 6.1-7.0 cm is close but not ideal
DEPTH_WARN_MAX = 7.0  # outside 4.0-7.0 is a clear fail

# NEED TO CALIBRATE ***
PIXELS_PER_CM  = 10.0 #Used to convert pixel distanced into real cm


# ─────────────────────────────────────────────────────────────────────────────
# Status constants
# ─────────────────────────────────────────────────────────────────────────────
PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"

#Colour displayed on screen based on the status.

STATUS_COLOR = {
    PASS: (0, 200, 0),      # green
    WARN: (0, 165, 255),    # orange
    FAIL: (0, 0, 220),      # red
    None: (160, 160, 160),  # grey (no data yet)
}


# ─────────────────────────────────────────────────────────────────────────────
# Load classifier  (trained on elbow angle features only)
# ─────────────────────────────────────────────────────────────────────────────
model = joblib.load(MODEL_PATH)
print("Loaded CPR model from", MODEL_PATH)

inferencer = MMPoseInferencer('human')
print("Pose inferencer ready.  Press q to quit.")
# Loads MMPose with a pre-configured human body keypoint model
# This handles person detection + pose estimation internally


# ─────────────────────────────────────────────────────────────────────────────
# Feature helpers
# ─────────────────────────────────────────────────────────────────────────────

def compute_angle(a, b, c):
    ba = a - b   # vector from elbow → shoulder
    bc = c - b   # vector from elbow → wrist

    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    # norm() gives the length of each vector
    # multiplied together = the denominator of the cosine formula

    if denom == 0:
        return np.nan   # avoid division by zero if keypoints overlap

    cosine = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    # dot product / (length_a * length_b) = cosine of the angle
    # clip to [-1, 1] to prevent floating point errors breaking arccos

    return np.degrees(np.arccos(cosine))
    # arccos gives the angle in radians → convert to degrees


def zone_frequency(bpm):
    if FREQ_PASS_MIN <= bpm <= FREQ_PASS_MAX:  # 100–120
        return PASS
    if FREQ_WARN_MIN <= bpm <= FREQ_WARN_MAX:  # 90–130 (but not 100–120)
        return WARN
    return FAIL                                 # everything else


def zone_depth(cm):
    if DEPTH_PASS_MIN <= cm <= DEPTH_PASS_MAX:  # 5.0–6.0
        return PASS
    if DEPTH_WARN_MIN <= cm <= DEPTH_WARN_MAX:  # 4.0–7.0 (but not 5.0–6.0)
        return WARN
    return FAIL

def smooth_signal(signal, window=9):        # ← change window default from 2 to 9
    kernel = np.ones(window) / window
    return np.convolve(signal, kernel, mode='same')

def remove_outliers(signal, threshold=30):
    cleaned = signal.copy()
    
    # Calculate median as stable reference point
    median = np.median(cleaned)
    
    for i in range(len(cleaned)):
        if abs(cleaned[i] - median) > threshold:  # compare to median, not previous frame
            cleaned[i] = median                    # replace with median instead
    return cleaned

def detect_compressions(wrist_positions, fps):
    if len(wrist_positions) < 2:
        return 0.0, [], np.array([])

    positions = np.array(wrist_positions, dtype=float)  # (N, 2)
    # converts the list of (x,y) tuples into a 2D numpy array
    # each row is one frame: [x_pixel, y_pixel]

    y_signal  = positions[:, 1]
    # grabs only the Y column — shape (90,)
    # Y position tells us how high/low the wrist is over time

    ptp_px = np.ptp(y_signal)
    # ptp = peak-to-peak = max(y) - min(y)
    # tells us the total vertical range the wrist moved across 90 frames

    # ── Guard: if wrist barely moved, signal is noise not compression ──
    RAW_MOVEMENT_THRESHOLD_PX = 5  # adjust if needed
    if ptp_px < RAW_MOVEMENT_THRESHOLD_PX:
        return 0.0, [], np.array([])
    # KEY FIX for the false frequency bug:
    # if the wrist moved less than 20 pixels total across 3 seconds,
    # the person is not compressing — return zero immediately
    # without this, normalisation would stretch tiny noise to fill 0–1
    # making random jitter look like real compressions
    
    # Smooth aggressively to remove MMPose jitter
    y_signal = remove_outliers(y_signal, threshold=50)  # remove jumps first
    y_signal = smooth_signal(y_signal, window=3)         # then smooth
    
    norm     = (y_signal - y_signal.min()) / (np.ptp(y_signal) + 1e-8)
    # normalise Y signal to 0–1 range
    # min value becomes 0.0, max value becomes 1.0

    inverted = 1.0 - norm
    #In the raw signal, compressions appear as peaks while releases appear as troughs
    #After inverting, the compressions appear as trougs while releases appear as peaks

    min_dist   = max(1, int(fps * 0.4))
    # minimum number of frames between two peaks
    # 0.3 seconds * 30 fps = 9 frames minimum gap
    # prevents the same compression being counted twice
    
    peaks,   _ = find_peaks(inverted, distance=min_dist, prominence=0.05)
    # finds all peaks in the inverted signal
    # distance=min_dist: peaks must be at least 9 frames apart
    # prominence=0.1: a peak must rise at least 10% above surrounding signal filters out tiny wobbles
    
    troughs, _ = find_peaks(norm,     distance=min_dist, prominence=0.05)
    # finds troughs by running find_peaks on the NON-inverted signal
    # troughs in original = peaks in norm signal
    # used later to measure depth per cycle
    
    if len(peaks) < 2:
        return 0.0, [], peaks
    # need at least 2 peaks to calculate a meaningful frequency
    # 1 peak could just be noise

    freq_bpm = (len(peaks) / (len(y_signal) / fps)) * 60.0
    # len(y_signal) / fps = duration in seconds (90 / 30 = 3.0 s)
    # len(peaks) / duration = compressions per second (Hz)
    # * 60 = compressions per minute (bpm)
    # example: 5 peaks in 3 seconds → 5/3 * 60 = 100 bpm

    depths_cm = []
    if len(troughs) > 0:
        for p in peaks:
            following = troughs[troughs > p]
            # find all troughs that come AFTER this peak
            # we want the very next trough = the bottom of this compression

            if len(following) == 0:
                continue
            # no trough after this peak — last compression may be incomplete, skip it

            t = following[0]
            # take the first (nearest) trough after this peak

            dist_px = np.linalg.norm(positions[p] - positions[t])
            # Euclidean distance between wrist at peak and wrist at trough
            # positions[p] = (x, y) at top of compression
            # positions[t] = (x, y) at bottom of compression
            # √((x1-x2)² + (y1-y2)²) = actual 2D displacement in pixels

            depths_cm.append(dist_px / PIXELS_PER_CM)
            # convert pixels to cm using your calibration factor
    
    return freq_bpm, depths_cm, peaks


# ─────────────────────────────────────────────────────────────────────────────
# Overlay helpers
# ─────────────────────────────────────────────────────────────────────────────

def put_text(frame, text, pos, color=(255, 255, 255), scale=0.65, thickness=2):
    """Text with a dark shadow for readability on any background."""
    cv2.putText(frame, text, pos,
                cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2)
    cv2.putText(frame, text, pos,
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def draw_metric_row(frame, label, value_str, status, y):
    """
    Draw one metric row:
      [label: value_str]   [coloured PASS / WARN / FAIL badge]
    """
    badge_color = STATUS_COLOR[status]
    badge_text  = status if status is not None else "..."

    put_text(frame, f"{label}: {value_str}", (20, y))

    badge_x = 370
    cv2.rectangle(frame, (badge_x, y - 18), (badge_x + 65, y + 5),
                  badge_color, -1)
    cv2.putText(frame, badge_text, (badge_x + 5, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def build_feedback(form_status, freq_status, freq_bpm,
                   depth_status, depth_cm):
    """
    Return specific feedback strings for every non-PASS metric.
    WARN produces a softer message; FAIL produces a direct correction.
    """
    msgs = []

    # Elbow form
    if form_status == FAIL:
        msgs.append("Fix elbow form — keep arms fully straight")

    # Frequency
    if freq_status == WARN:
        if freq_bpm < FREQ_PASS_MIN:
            msgs.append(
                f"Slightly too slow ({freq_bpm:.0f} bpm) — try to reach 100-120 bpm")
        else:
            msgs.append(
                f"Slightly too fast ({freq_bpm:.0f} bpm) — ease back to 100-120 bpm")
    elif freq_status == FAIL:
        if freq_bpm < FREQ_WARN_MIN:
            msgs.append(
                f"Too slow ({freq_bpm:.0f} bpm) — must be 100-120 bpm")
        else:
            msgs.append(
                f"Too fast ({freq_bpm:.0f} bpm) — must be 100-120 bpm")

    # Depth
    if depth_status == WARN:
        if depth_cm < DEPTH_PASS_MIN:
            msgs.append(
                f"Depth slightly shallow ({depth_cm:.1f} cm) — aim for 5-6 cm")
        else:
            msgs.append(
                f"Depth slightly too deep ({depth_cm:.1f} cm) — aim for 5-6 cm")
    elif depth_status == FAIL:
        if depth_cm < DEPTH_WARN_MIN:
            msgs.append(
                f"Depth too shallow ({depth_cm:.1f} cm) — must reach 5-6 cm")
        else:
            msgs.append(
                f"Depth too deep ({depth_cm:.1f} cm) — must stay within 5-6 cm")

    return msgs


# ─────────────────────────────────────────────────────────────────────────────
# Rolling buffers and display state
# ─────────────────────────────────────────────────────────────────────────────
angle_buffer = []   # stores elbow angle (float) for each frame
wrist_buffer = []   # stores wrist (x, y) for each frame

live_angle    = np.nan
display_freq  = 0.0
display_depth = 0.0
form_status   = None
freq_status   = None
depth_status  = None
feedback_msgs = []


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────
plt.ion()
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    # ret = True if frame was successfully grabbed
    # frame = the actual image as a numpy array (height, width, 3)
    if not ret:
        break

    # ── Pose estimation ──────────────────────────────────────────────────────
    result = next(inferencer(frame, show=False))
    # runs person detection + pose estimation on this single frame
    # returns keypoint coordinates for every person detected
    # show=False means MMPose won't open its own display window

    if len(result['predictions'][0]) > 0:
        keypoints     = np.array(result['predictions'][0][0]['keypoints'])
        left_shoulder = keypoints[5][:2] #COCO Keypoint index 5 = left shoulder
        left_elbow    = keypoints[7][:2]
        left_wrist  = keypoints[9][:2]
        right_wrist = keypoints[10][:2]
        avg_wrist   = (left_wrist + right_wrist) / 2.0

        angle      = compute_angle(left_shoulder, left_elbow, left_wrist)
        live_angle = angle

        if not np.isnan(angle):
            angle_buffer.append(angle)
            wrist_buffer.append(tuple(avg_wrist))


            if len(angle_buffer) > WINDOW_SIZE:
                angle_buffer.pop(0) # remove oldest frame from front
                wrist_buffer.pop(0)
                # this is what makes it a ROLLING window
                # it always contains the most recent 90 frames
                # frame 91 comes in → frame 1 gets dropped
                
        # ── Assessment (runs once buffer is full) ────────────────────────────
        if len(angle_buffer) == WINDOW_SIZE:
            # only run assessment once we have a full 90-frame window
            # before this, we're still collecting — nothing to assess yet
            angles = np.array(angle_buffer)

            # 1. Elbow form — Random Forest
            features = np.array([
                float(np.mean(angles)),
                float(np.min(angles)),
                float(np.std(angles)),
            ]).reshape(1, -1)
            form_pred   = model.predict(features)[0]
            # reshape(1, -1) turns [a, b, c] into [[a, b, c]]
            # sklearn expects a 2D array even for a single sample
            # [0] at the end unpacks the single prediction from the result array
            form_status = PASS if form_pred == 1 else FAIL
            # model returns 1 for good, 0 for bad

            # 2. Compression frequency — rule-based with zones
            freq_bpm, depths_cm, _ = detect_compressions(
                wrist_buffer, WEBCAM_FPS)
            # _ discards the peaks array — we only need bpm and depths here

            display_freq = freq_bpm
            freq_status  = zone_frequency(freq_bpm)

            # 3. Compression depth — rule-based with zones
            mean_depth_cm = float(np.mean(depths_cm)) if depths_cm else 0.0
            # if depths_cm is empty (no compressions detected), default to 0
            # otherwise average all per-cycle depths into one number
            display_depth = mean_depth_cm
            depth_status  = zone_depth(mean_depth_cm)

            # 4. Specific feedback for anything not PASS
            feedback_msgs = build_feedback(
                form_status, freq_status, freq_bpm,
                depth_status, mean_depth_cm)
            
            # ── Plot wrist Y signal ──────────────────────────────────────────
            y_signal  = np.array([pos[1] for pos in wrist_buffer])
            y_cleaned = remove_outliers(y_signal, threshold=50)
            y_smooth  = smooth_signal(y_cleaned, window=3)


            plt.clf()
            plt.plot(y_signal,  alpha=0.3, color="steelblue", label="Raw")
            plt.plot(y_cleaned, alpha=0.6, color="orange",    label="Cleaned")
            plt.plot(y_smooth,  linewidth=2, color="red",     label="Smoothed")
            plt.title("Wrist Y Signal")
            plt.xlabel("Frames")
            plt.ylabel("Y pixel value")
            plt.legend()
            plt.pause(0.001)

    # ── HUD ──────────────────────────────────────────────────────────────────

    all_pass = (form_status == PASS and
                freq_status == PASS and
                depth_status == PASS)
    # True only if every single check passed — one fail or warn = False


    # Top banner
    if form_status is None:
        banner_text  = f"Collecting data...  {len(angle_buffer)}/{WINDOW_SIZE} frames"
        banner_color = (180, 180, 180)
        banner_bg    = (40, 40, 40)
        # shown while buffer hasn't filled yet (first 3 seconds)
    elif all_pass:
        banner_text  = "GOOD CPR"
        banner_color = (0, 220, 0)
        banner_bg    = (0, 60, 0)
    else:
        banner_text  = "NEEDS IMPROVEMENT"
        banner_color = (50, 120, 255)
        banner_bg    = (0, 0, 60)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 55), banner_bg, -1)
    cv2.putText(frame, banner_text, (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, banner_color, 3)
    # draws a full-width coloured bar across the top of the frame
    # frame.shape[1] = frame width in pixels
    # height = 55 pixels
    # -1 = filled rectangle
    
    # Metric rows
    y0 = 85
    dy = 32

    angle_str = f"{live_angle:.1f} deg" if not np.isnan(live_angle) else "--"
    draw_metric_row(frame, "Elbow form ", angle_str,              form_status,  y0)
    draw_metric_row(frame, "Frequency  ", f"{display_freq:.1f} bpm", freq_status, y0 + dy)
    draw_metric_row(frame, "Depth      ", f"{display_depth:.1f} cm", depth_status, y0 + 2 * dy)

    # Feedback lines
    if feedback_msgs:
        fb_y = y0 + 3 * dy + 10
        put_text(frame, "Feedback:", (20, fb_y),
                 color=(255, 220, 80), scale=0.6)
        for i, msg in enumerate(feedback_msgs):
            put_text(frame, f"  - {msg}", (20, fb_y + 25 + i * 24),
                     color=(255, 200, 60), scale=0.55)
        # i * 24 spaces each message 24 pixels below the previous one
    # so multiple feedback lines stack vertically without overlapping

    cv2.imshow("Real-Time CPR Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()