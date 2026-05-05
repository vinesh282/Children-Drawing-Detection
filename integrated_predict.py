#!/usr/bin/env python3
"""
integrated_predict.py
=====================
Integrates the trained ML model (classifier_augmented.pkl) with the
rule-based analyzer (drawing.py) for child-drawing emotion prediction.

Usage:
    python integrated_predict.py <image_path>
    python integrated_predict.py <image_path> --method ml
    python integrated_predict.py <image_path> --method rule
    python integrated_predict.py <image_path> --method both --verbose
"""

import sys
import os
import argparse
import warnings

import cv2
import numpy as np
from collections import Counter

# ── Constants ───────────────────────────────────────────────────────────────

MODEL_PATH = "classifier_augmented.pkl"
CLASS_LABELS = {0: "Happy", 1: "Angry", 2: "Fearful", 3: "Sad"}

# The 31 feature names in the exact order used during training.
# The model's pipeline (StandardScaler -> SelectKBest -> RF) was trained on
# these features.  SelectKBest internally drops indices 15, 19-25, 28-30.
DEFAULT_FEATURE_NAMES = [
    # --- Dominant colour 1 (indices 0-3) ---
    "color1_r", "color1_g", "color1_b", "color1_proportion",
    # --- Dominant colour 2 (indices 4-7) ---
    "color2_r", "color2_g", "color2_b", "color2_proportion",
    # --- Dominant colour 3 (indices 8-11) ---
    "color3_r", "color3_g", "color3_b", "color3_proportion",
    # --- Global intensity (indices 12-14) ---
    "darkness_score", "avg_brightness", "avg_saturation",
    # --- Figure shape (indices 15-18) ---
    "small_figure_flag", "figure_area_percent",
    "figure_aspect_ratio", "figure_solidity",
    # --- Contour statistics (indices 19-22) ---
    "num_contours", "contour_density",
    "max_contour_area_ratio", "total_contour_area_ratio",
    # --- Missing body parts (indices 23-27) ---
    "missing_head", "missing_arms", "missing_legs",
    "missing_torso", "total_missing_parts",
    # --- Facial expression indicators (indices 28-30) ---
    "face_happy", "face_sad", "face_angry",
]

assert len(DEFAULT_FEATURE_NAMES) == 31, "Feature list must have 31 entries"


# ── Model loading ───────────────────────────────────────────────────────────

def load_model(model_path):
    """Load the sklearn Pipeline from disk via joblib."""
    try:
        import joblib
    except ImportError:
        print("ERROR: joblib is required.  pip install joblib")
        sys.exit(1)

    if not os.path.isfile(model_path):
        print(f"ERROR: Model file not found: {model_path}")
        sys.exit(1)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = joblib.load(model_path)
        return model
    except Exception as exc:
        print(f"ERROR: Failed to load model - {exc}")
        sys.exit(1)


def get_feature_names(model):
    """Return the ordered feature-name list the model expects."""
    # 1) Try pipeline-level attribute
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)

    # 2) Try the scaler step
    if hasattr(model, "named_steps"):
        scaler = model.named_steps.get("scaler")
        if scaler and hasattr(scaler, "feature_names_in_"):
            return list(scaler.feature_names_in_)

    # 3) Validate dimensionality against the default list
    n = getattr(model, "n_features_in_", None)
    if n is not None and n != len(DEFAULT_FEATURE_NAMES):
        print(
            f"ERROR: Model expects {n} features but the default list "
            f"has {len(DEFAULT_FEATURE_NAMES)}.  Cannot proceed."
        )
        sys.exit(1)

    print(
        f"INFO: Feature names not stored in model; "
        f"using built-in default list ({len(DEFAULT_FEATURE_NAMES)} features)."
    )
    return DEFAULT_FEATURE_NAMES


# ── Feature extraction ──────────────────────────────────────────────────────

def _dominant_colors(img_rgb, k=3):
    """K-means dominant colours -> list of (r, g, b, proportion)."""
    pixels = img_rgb.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )
    counts = Counter(labels.flatten())
    total = len(labels)
    colors = []
    for i in range(k):
        c = centers[i].astype(float)
        colors.append((c[0], c[1], c[2], counts[i] / total))
    colors.sort(key=lambda x: x[3], reverse=True)
    return colors


def _is_human_like(contour, img_area):
    """Heuristic filter for human-figure contours."""
    area = cv2.contourArea(contour)
    if area < img_area * 0.005:
        return False
    x, y, bw, bh = cv2.boundingRect(contour)
    if min(bw, bh) == 0:
        return False
    if max(bw, bh) / min(bw, bh) > 3.0:
        return False
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    if hull_area == 0:
        return False
    solidity = area / hull_area
    if solidity < 0.2 or solidity > 0.95:
        return False
    peri = cv2.arcLength(contour, True)
    if peri == 0:
        return False
    compactness = (peri ** 2) / area
    if compactness < 10 or compactness > 40:
        return False
    return True


def _detect_missing(figure_contour):
    """Return dict of binary flags for missing body parts."""
    missing = {"head": 0, "arms": 0, "legs": 0, "torso": 0}
    if figure_contour is None:
        return {"head": 1, "arms": 1, "legs": 1, "torso": 1}

    x, y, bw, bh = cv2.boundingRect(figure_contour)
    if bw <= 0 or bh <= 0:
        return {"head": 1, "arms": 1, "legs": 1, "torso": 1}

    mask = np.zeros((bh, bw), dtype=np.uint8)
    shifted = figure_contour - [x, y]
    cv2.drawContours(mask, [shifted], -1, 255, cv2.FILLED)

    head_end = int(bh * 0.3)
    torso_end = int(bh * 0.7)

    if np.sum(mask[0:head_end, :]) < 50:
        missing["head"] = 1
    if np.sum(mask[torso_end:bh, :]) < 100:
        missing["legs"] = 1
    arm_zone = mask[head_end:torso_end, :]
    if np.sum(arm_zone[:, :bw // 2]) < 200 or np.sum(arm_zone[:, bw // 2:]) < 200:
        missing["arms"] = 1
    if np.sum(mask[head_end:torso_end, :]) < 200:
        missing["torso"] = 1

    return missing


def _detect_face_flags(figure_contour, img_bgr):
    """Return dict with binary happy/sad/angry flags from mouth shape."""
    result = {"happy": 0, "sad": 0, "angry": 0}
    if figure_contour is None:
        return result

    x, y, fw, fh = cv2.boundingRect(figure_contour)
    head_h = int(fh * 0.3)
    head_x = x + int(fw * 0.2)
    head_w = int(fw * 0.6)
    if head_w <= 0 or head_h <= 0:
        return result

    head_roi = img_bgr[y:y + head_h, head_x:head_x + head_w]
    if head_roi.size == 0:
        return result

    gray_head = cv2.cvtColor(head_roi, cv2.COLOR_BGR2GRAY)
    _, head_bin = cv2.threshold(gray_head, 127, 255, cv2.THRESH_BINARY_INV)
    cnts, _ = cv2.findContours(head_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    hh, hw = head_bin.shape
    mouth_candidates = []
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < 10:
            continue
        xc, yc, wc, hc = cv2.boundingRect(cnt)
        aspect = wc / hc if hc > 0 else 0
        if aspect > 2 and area > 50 and yc > hh // 2:
            mouth_candidates.append(cnt)

    if not mouth_candidates:
        return result

    mouth_cnt = max(mouth_candidates, key=cv2.contourArea)
    xm, ym, wm, hm = cv2.boundingRect(mouth_cnt)

    # Determine curvature direction
    mid_x = xm + wm // 2
    pts = mouth_cnt.reshape(-1, 2)
    left_pts = pts[pts[:, 0] < mid_x]
    right_pts = pts[pts[:, 0] >= mid_x]
    if len(left_pts) > 0 and len(right_pts) > 0:
        y_edges = (np.mean(left_pts[:, 1]) + np.mean(right_pts[:, 1])) / 2
        center_mask = np.abs(pts[:, 0] - mid_x) < wm * 0.3
        center_pts = pts[center_mask]
        y_center = np.mean(center_pts[:, 1]) if len(center_pts) > 0 else y_edges

        if y_center > y_edges + 2:
            result["happy"] = 1
        elif y_center < y_edges - 2:
            result["sad"] = 1

    # Wide-open mouth -> angry
    if wm > hw * 0.4 and hm > hh * 0.15:
        result["angry"] = 1
        result["happy"] = 0
        result["sad"] = 0

    return result


def extract_features(image_path, feature_names, verbose=False):
    """
    Extract a 31-element feature vector from *image_path* in the order
    given by *feature_names*.  Returns a 1x31 numpy array.
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"ERROR: Cannot load image: {image_path}")
        sys.exit(1)

    h, w = img.shape[:2]
    total_area = h * w
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 1) Dominant colours
    colors = _dominant_colors(img_rgb, k=3)

    # 2) Intensity channels
    v_ch = img_hsv[:, :, 2].astype(float)
    s_ch = img_hsv[:, :, 1].astype(float)
    darkness_score = (np.sum(v_ch < 50) / v_ch.size) * 100
    avg_brightness = float(np.mean(v_ch))
    avg_saturation = float(np.mean(s_ch))

    # 3) Contours
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )
    kernel = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    num_contours = len(contours)
    c_areas = [cv2.contourArea(c) for c in contours]
    max_c_area = max(c_areas) if c_areas else 0
    total_c_area = sum(c_areas)
    contour_density = num_contours / (total_area / 1e6) if total_area else 0
    max_contour_area_ratio = max_c_area / total_area if total_area else 0
    total_contour_area_ratio = total_c_area / total_area if total_area else 0

    # 4) Human figure
    human_cnts = [c for c in contours if _is_human_like(c, total_area)]
    main_fig = max(human_cnts, key=cv2.contourArea) if human_cnts else None

    if main_fig is not None:
        fig_area = cv2.contourArea(main_fig)
        fig_ratio = (fig_area / total_area) * 100
        _, _, bw, bh = cv2.boundingRect(main_fig)
        fig_aspect = bh / bw if bw > 0 else 0.0
        hull_a = cv2.contourArea(cv2.convexHull(main_fig))
        fig_solidity = fig_area / hull_a if hull_a > 0 else 0.0
    else:
        fig_ratio = 0.0
        fig_aspect = 0.0
        fig_solidity = 0.0

    small_flag = 1.0 if fig_ratio < 10 else 0.0

    # 5) Missing parts
    miss = _detect_missing(main_fig)
    total_missing = sum(miss.values())

    # 6) Facial expression
    face = _detect_face_flags(main_fig, img)

    # ── Build feature dict ──
    feat = {
        "color1_r": colors[0][0],
        "color1_g": colors[0][1],
        "color1_b": colors[0][2],
        "color1_proportion": colors[0][3],
        "color2_r": colors[1][0],
        "color2_g": colors[1][1],
        "color2_b": colors[1][2],
        "color2_proportion": colors[1][3],
        "color3_r": colors[2][0],
        "color3_g": colors[2][1],
        "color3_b": colors[2][2],
        "color3_proportion": colors[2][3],
        "darkness_score": darkness_score,
        "avg_brightness": avg_brightness,
        "avg_saturation": avg_saturation,
        "small_figure_flag": small_flag,
        "figure_area_percent": fig_ratio,
        "figure_aspect_ratio": fig_aspect,
        "figure_solidity": fig_solidity,
        "num_contours": float(num_contours),
        "contour_density": contour_density,
        "max_contour_area_ratio": max_contour_area_ratio,
        "total_contour_area_ratio": total_contour_area_ratio,
        "missing_head": float(miss["head"]),
        "missing_arms": float(miss["arms"]),
        "missing_legs": float(miss["legs"]),
        "missing_torso": float(miss["torso"]),
        "total_missing_parts": float(total_missing),
        "face_happy": float(face["happy"]),
        "face_sad": float(face["sad"]),
        "face_angry": float(face["angry"]),
    }

    # Arrange in the order the model expects
    vector = np.array(
        [feat.get(name, 0.0) for name in feature_names],
        dtype=np.float64,
    ).reshape(1, -1)

    if verbose:
        print("\n-- Extracted Features -------------------------------------")
        for i, name in enumerate(feature_names):
            print(f"  [{i:2d}] {name:<28s} = {vector[0, i]:.4f}")
        print("-----------------------------------------------------------\n")

    return vector


# ── Prediction helpers ──────────────────────────────────────────────────────

def predict_ml(model, features, verbose=False):
    """Run ML prediction and return results dict."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = model.predict(features)[0]
        proba = model.predict_proba(features)[0]

    label = CLASS_LABELS.get(pred, f"Unknown({pred})")
    confidence = proba[pred] * 100

    result = {
        "predicted_class": int(pred),
        "predicted_mood": label,
        "confidence_pct": round(confidence, 2),
        "probabilities": {
            CLASS_LABELS[i]: round(float(p) * 100, 2)
            for i, p in enumerate(proba)
        },
    }
    return result


def predict_rule(image_path):
    """Run the rule-based analyzer from drawing.py."""
    try:
        from drawing import analyze_child_drawing
    except ImportError:
        print("ERROR: Cannot import drawing.py – make sure it is in the same directory.")
        sys.exit(1)

    return analyze_child_drawing(image_path)


# ── Pretty printers ─────────────────────────────────────────────────────────

def print_ml_results(ml):
    """Print ML prediction results."""
    print("\n" + "=" * 60)
    print("[ML]  ML MODEL PREDICTION")
    print("=" * 60)
    print(f"  Predicted mood : {ml['predicted_mood']}")
    print(f"  Confidence     : {ml['confidence_pct']:.1f}%")
    print()
    print("  Probability distribution:")
    for mood, pct in ml["probabilities"].items():
        bar = "#" * int(pct / 2) + "." * (50 - int(pct / 2))
        print(f"    {mood:<8s} {pct:5.1f}%  {bar}")
    print("=" * 60)


def print_rule_results(rule):
    """Print rule-based analysis results."""
    print("\n" + "=" * 60)
    print("[RULE]  RULE-BASED ANALYSIS  (drawing.py)")
    print("=" * 60)

    modes = rule.get("emotional_modes", [])
    print(f"  Emotional modes : {', '.join(modes) if modes else 'none detected'}")

    face = rule.get("facial_expression", {})
    print(f"  Facial expression: {face.get('primary', 'N/A')} "
          f"(conf {face.get('confidence', 0):.0%})")

    print(f"  Darkness score  : {rule.get('darkness_score', 0):.1f} / 100")
    print(f"  Figure size     : {rule.get('figure_area_percent', 0):.1f}% of image"
          f"  (small={rule.get('small_figure_flag', False)})")

    missing = rule.get("missing_features", [])
    print(f"  Missing parts   : {', '.join(missing) if missing else 'none'}")
    print("=" * 60)


def print_comparison(ml, rule):
    """Print side-by-side comparison of ML vs rule-based results."""
    print("\n" + "=" * 60)
    print("[COMPARE]  SIDE-BY-SIDE COMPARISON")
    print("=" * 60)

    # ML side
    print(f"  {'ML Model':<30s} | {'Rule-Based':<30s}")
    print(f"  {'-' * 30} | {'-' * 30}")

    ml_mood = ml["predicted_mood"]
    ml_conf = f"{ml['confidence_pct']:.1f}%"

    modes = rule.get("emotional_modes", [])
    rule_mood = ", ".join(modes) if modes else "none"
    face = rule.get("facial_expression", {})
    rule_face = f"{face.get('primary', 'N/A')} ({face.get('confidence', 0):.0%})"

    print(f"  {'Mood: ' + ml_mood:<30s} | {'Modes: ' + rule_mood:<30s}")
    print(f"  {'Confidence: ' + ml_conf:<30s} | {'Face: ' + rule_face:<30s}")

    # Probability breakdown
    print()
    print("  ML probability breakdown:")
    for mood, pct in ml["probabilities"].items():
        bar = "#" * int(pct / 2) + "." * (50 - int(pct / 2))
        print(f"    {mood:<8s} {pct:5.1f}%  {bar}")

    print()
    print("  Rule-based details:")
    print(f"    Darkness : {rule.get('darkness_score', 0):.1f}/100")
    print(f"    Figure   : {rule.get('figure_area_percent', 0):.1f}% "
          f"(small={rule.get('small_figure_flag', False)})")
    missing = rule.get("missing_features", [])
    print(f"    Missing  : {', '.join(missing) if missing else 'none'}")

    print("=" * 60)


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Nazar.ai - Integrated ML + Rule-based drawing analysis",
    )
    parser.add_argument("image_path", help="Path to the child's drawing image")
    parser.add_argument(
        "--method",
        choices=["ml", "rule", "both"],
        default="both",
        help="Prediction method (default: both)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Show extracted feature values and extra details",
    )
    args = parser.parse_args()

    # Validate image
    if not os.path.isfile(args.image_path):
        print(f"ERROR: File not found: {args.image_path}")
        sys.exit(1)

    print(f"\n[*] Analyzing: {args.image_path}")
    print(f"    Method  : {args.method}\n")

    ml_result = None
    rule_result = None

    # ── ML prediction ──
    if args.method in ("ml", "both"):
        try:
            model = load_model(MODEL_PATH)
            feature_names = get_feature_names(model)
            features = extract_features(args.image_path, feature_names, args.verbose)
            ml_result = predict_ml(model, features, args.verbose)
        except SystemExit:
            raise
        except Exception as exc:
            print(f"ERROR: ML prediction failed - {exc}")
            if args.method == "ml":
                sys.exit(1)

    # ── Rule-based prediction ──
    if args.method in ("rule", "both"):
        try:
            rule_result = predict_rule(args.image_path)
        except SystemExit:
            raise
        except Exception as exc:
            print(f"ERROR: Rule-based analysis failed - {exc}")
            if args.method == "rule":
                sys.exit(1)

    # ── Print results ──
    if args.method == "ml" and ml_result:
        print_ml_results(ml_result)
    elif args.method == "rule" and rule_result:
        print_rule_results(rule_result)
    elif args.method == "both":
        if ml_result and rule_result:
            print_comparison(ml_result, rule_result)
        elif ml_result:
            print_ml_results(ml_result)
        elif rule_result:
            print_rule_results(rule_result)
        else:
            print("ERROR: Both methods failed.")
            sys.exit(1)

    print("\nNote: This is a screening tool, not a clinical diagnosis.")
    print("      Consult a child psychologist for professional assessment.\n")


if __name__ == "__main__":
    main()
