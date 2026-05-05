"""
src/feature_extractor.py - Step 3: Extract exactly 33 features.
Groups: Color(12), Composition(6), Stroke(8), Object-heuristics(7).
"""

import cv2
import numpy as np
from scipy.stats import skew as scipy_skew


# ── Ordered feature names (33 total) ───────────────────────────────────────

FEATURE_NAMES = [
    # Color (12)
    "hue_mean", "hue_std", "hue_skew",
    "sat_mean", "sat_std", "sat_skew",
    "val_mean", "val_std", "val_skew",
    "warm_cool_ratio", "color_entropy", "dominant_color_ratio",
    # Composition (6)
    "figure_ratio", "center_x", "center_y",
    "symmetry_score", "empty_space", "num_objects_composition",
    # Stroke (8)
    "edge_density", "mean_thickness", "thickness_std",
    "num_objects", "lbp_uniformity", "num_corners",
    "stroke_length_mean", "stroke_curvature",
    # Object heuristics (7)
    "has_sun", "has_strong_red", "red_ratio",
    "blue_ratio", "dark_ratio", "has_face_like", "has_tree_like",
]

assert len(FEATURE_NAMES) == 33


# ── Helpers ─────────────────────────────────────────────────────────────────

def _safe_skew(arr):
    flat = arr.flatten().astype(float)
    if len(flat) < 3 or np.std(flat) == 0:
        return 0.0
    return float(scipy_skew(flat))


def _color_entropy(hist, total):
    """Shannon entropy of a normalised histogram."""
    p = hist / (total + 1e-9)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p + 1e-12)))


def _lbp_uniformity(gray):
    """Simplified LBP uniformity: fraction of uniform patterns in 3x3."""
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    center = gray[1:-1, 1:-1].astype(int)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1),
               (1, 1), (1, 0), (1, -1), (0, -1)]
    bits = np.zeros_like(center, dtype=np.uint8)
    for i, (dy, dx) in enumerate(offsets):
        bits |= ((gray[1+dy:h-1+dy, 1+dx:w-1+dx].astype(int) >= center)
                  .astype(np.uint8) << i)
    # Count transitions
    total = bits.size
    uniform = 0
    for val in bits.flatten():
        b = format(val, "08b")
        trans = sum(b[i] != b[i+1] for i in range(7)) + (b[7] != b[0])
        if trans <= 2:
            uniform += 1
    return uniform / total if total else 0.0


# ── Main extractor ──────────────────────────────────────────────────────────

def extract_features(image_path):
    """
    Extract 33 features from *image_path*.
    Returns dict {feature_name: float}.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot load image: {image_path}")

    img = cv2.resize(img, (128, 128))
    h, w = img.shape[:2]
    total_pixels = h * w

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(float)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(float)

    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # ── COLOR (12) ──────────────────────────────────────────────────────
    hue_mean = float(np.mean(H))
    hue_std = float(np.std(H))
    hue_skew = _safe_skew(H)
    sat_mean = float(np.mean(S))
    sat_std = float(np.std(S))
    sat_skew = _safe_skew(S)
    val_mean = float(np.mean(V))
    val_std = float(np.std(V))
    val_skew = _safe_skew(V)

    # Warm (red/yellow/orange, hue 0-60 or 150-180) vs cool (60-150)
    warm = np.sum((H < 30) | (H > 75))   # OpenCV hue 0-180
    cool = np.sum((H >= 30) & (H <= 75))
    warm_cool_ratio = float(warm / (cool + 1))

    # Color entropy (hue histogram)
    hue_hist = cv2.calcHist([hsv[:, :, 0].astype(np.uint8)],
                            [0], None, [180], [0, 180]).flatten()
    color_entropy = _color_entropy(hue_hist, total_pixels)

    # Dominant color ratio (largest k-means cluster)
    pixels_f = img.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, _ = cv2.kmeans(pixels_f, 3, None, criteria, 5,
                              cv2.KMEANS_RANDOM_CENTERS)
    _, counts = np.unique(labels, return_counts=True)
    dominant_color_ratio = float(max(counts) / total_pixels)

    # ── COMPOSITION (6) ────────────────────────────────────────────────
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        biggest = max(contours, key=cv2.contourArea)
        figure_ratio = float(cv2.contourArea(biggest) / total_pixels)
        M = cv2.moments(biggest)
        cx = float(M["m10"] / (M["m00"] + 1e-9)) / w
        cy = float(M["m01"] / (M["m00"] + 1e-9)) / h
    else:
        figure_ratio, cx, cy = 0.0, 0.5, 0.5

    # Symmetry: compare left and right halves
    left = binary[:, :w // 2]
    right = cv2.flip(binary[:, w // 2:], 1)
    min_w = min(left.shape[1], right.shape[1])
    if min_w > 0:
        diff = np.sum(np.abs(left[:, :min_w].astype(int)
                             - right[:, :min_w].astype(int)))
        symmetry_score = 1.0 - float(diff / (255.0 * h * min_w + 1e-9))
    else:
        symmetry_score = 0.0

    # Empty space
    fg_pixels = np.sum(binary > 0)
    empty_space = 1.0 - float(fg_pixels / total_pixels)

    num_objects_comp = float(len(contours))

    # ── STROKE (8) ─────────────────────────────────────────────────────
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.sum(edges > 0) / total_pixels)

    # Estimate stroke thickness via distance transform on binary
    if np.any(binary > 0):
        dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        stroke_vals = dist[binary > 0]
        mean_thickness = float(np.mean(stroke_vals)) if len(stroke_vals) else 0.0
        thickness_std = float(np.std(stroke_vals)) if len(stroke_vals) else 0.0
    else:
        mean_thickness, thickness_std = 0.0, 0.0

    num_objects = float(len(contours))

    lbp_uni = _lbp_uniformity(gray)

    corners = cv2.goodFeaturesToTrack(gray, 300, 0.01, 10)
    num_corners = float(len(corners)) if corners is not None else 0.0

    # Stroke length & curvature
    if contours:
        lengths = [cv2.arcLength(c, True) for c in contours]
        stroke_length_mean = float(np.mean(lengths))
        curvatures = []
        for c in contours:
            area = cv2.contourArea(c)
            peri = cv2.arcLength(c, True)
            curvatures.append(4 * np.pi * area / (peri ** 2 + 1e-9))
        stroke_curvature = float(np.mean(curvatures))
    else:
        stroke_length_mean, stroke_curvature = 0.0, 0.0

    # ── OBJECT HEURISTICS (7) ──────────────────────────────────────────
    # Sun: bright yellow circle in upper quarter
    upper = hsv[:h // 4, :, :]
    yellow_mask = ((upper[:, :, 0] > 10) & (upper[:, :, 0] < 35) &
                   (upper[:, :, 1] > 80) & (upper[:, :, 2] > 180))
    has_sun = 1.0 if np.sum(yellow_mask) > 100 else 0.0

    # Strong red presence
    r_ch = rgb[:, :, 0]
    strong_red = (r_ch > 150) & (rgb[:, :, 1] < 100) & (rgb[:, :, 2] < 100)
    has_strong_red = 1.0 if np.sum(strong_red) > 200 else 0.0

    red_ratio = float(np.sum(strong_red) / total_pixels)
    blue_ch = rgb[:, :, 2]
    blue_mask = (blue_ch > 150) & (rgb[:, :, 0] < 100) & (rgb[:, :, 1] < 100)
    blue_ratio = float(np.sum(blue_mask) / total_pixels)

    dark_ratio = float(np.sum(V < 50) / total_pixels)

    # Face-like: circle in upper region of largest contour
    has_face_like = 0.0
    if contours:
        big = max(contours, key=cv2.contourArea)
        x, y_b, bw, bh = cv2.boundingRect(big)
        head_region = gray[y_b:y_b + max(bh // 3, 1), x:x + bw]
        if head_region.size > 0:
            circles = cv2.HoughCircles(
                head_region, cv2.HOUGH_GRADIENT, 1, 20,
                param1=50, param2=30, minRadius=5, maxRadius=bw // 2)
            if circles is not None:
                has_face_like = 1.0

    # Tree-like: tall narrow green contour
    has_tree_like = 0.0
    green_mask = ((hsv[:, :, 0] > 25) & (hsv[:, :, 0] < 75) &
                  (hsv[:, :, 1] > 40) & (hsv[:, :, 2] > 40))
    green_binary = (green_mask.astype(np.uint8) * 255)
    tree_cnts, _ = cv2.findContours(green_binary, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    for tc in tree_cnts:
        _, _, tw, th = cv2.boundingRect(tc)
        if th > tw * 1.5 and cv2.contourArea(tc) > 200:
            has_tree_like = 1.0
            break

    # ── Assemble ────────────────────────────────────────────────────────
    feat = {
        "hue_mean": hue_mean, "hue_std": hue_std, "hue_skew": hue_skew,
        "sat_mean": sat_mean, "sat_std": sat_std, "sat_skew": sat_skew,
        "val_mean": val_mean, "val_std": val_std, "val_skew": val_skew,
        "warm_cool_ratio": warm_cool_ratio, "color_entropy": color_entropy,
        "dominant_color_ratio": dominant_color_ratio,
        "figure_ratio": figure_ratio, "center_x": cx, "center_y": cy,
        "symmetry_score": symmetry_score, "empty_space": empty_space,
        "num_objects_composition": num_objects_comp,
        "edge_density": edge_density, "mean_thickness": mean_thickness,
        "thickness_std": thickness_std, "num_objects": num_objects,
        "lbp_uniformity": lbp_uni, "num_corners": num_corners,
        "stroke_length_mean": stroke_length_mean,
        "stroke_curvature": stroke_curvature,
        "has_sun": has_sun, "has_strong_red": has_strong_red,
        "red_ratio": red_ratio, "blue_ratio": blue_ratio,
        "dark_ratio": dark_ratio, "has_face_like": has_face_like,
        "has_tree_like": has_tree_like,
    }

    assert len(feat) == 33, f"Expected 33 features, got {len(feat)}"
    return feat


def extract_and_save(image_path, image_id, db):
    """Extract features from an image and save to the features table."""
    feat = extract_features(image_path)
    db.save_features(image_id, feat)
    return feat


def extract_all(db, processed_dir):
    """Extract features for all images that have been processed."""
    from db_manager import DatabaseManager
    cur = db.conn.execute("""
        SELECT i.image_id, i.filename
        FROM images i
        LEFT JOIN features f ON i.image_id = f.image_id
        WHERE i.processed = 1 AND f.feature_id IS NULL""")
    rows = cur.fetchall()
    count = 0
    for row in rows:
        fpath = os.path.join(processed_dir, row["filename"])
        if not os.path.isfile(fpath):
            print(f"  [WARN] Processed file missing: {fpath}")
            continue
        try:
            extract_and_save(fpath, row["image_id"], db)
            count += 1
        except Exception as e:
            print(f"  [ERR] {row['filename']}: {e}")
    print(f"  Extracted features for {count} images")
    return count


import os
