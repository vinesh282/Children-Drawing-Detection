# import cv2
# import numpy as np
# from collections import Counter

# def analyze_child_drawing(image_path):
#     """
#     Analyzes a child's drawing for emotional and psychological signals.
    
#     Detects: dominant colors, darkness score, figure size, missing body parts,
#     and classifies emotion (happy, sad, angry) based on color + shape features.
    
#     Args:
#         image_path (str): Path to the child's drawing image
        
#     Returns:
#         dict: Analysis results including emotion classification
#     """
    
#     # ========== 1. LOAD IMAGE ==========
#     img = cv2.imread(image_path)
#     if img is None:
#         raise ValueError(f"Cannot load image: {image_path}")
    
#     h, w = img.shape[:2]
#     total_area = h * w
    
#     # Convert to RGB for color processing, keep BGR for OpenCV ops
#     img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#     img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
#     # ========== 2. DOMINANT COLORS USING OPENCV KMEANS ==========
#     def get_dominant_colors_kmeans(image_rgb, k=3):
#         """Extract top k dominant colors using OpenCV kmeans."""
#         # Reshape to list of pixels
#         pixels = image_rgb.reshape(-1, 3).astype(np.float32)
        
#         # Define criteria and apply kmeans
#         criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
#         _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
#         # Count pixels per cluster
#         label_counts = Counter(labels.flatten())
#         total = len(labels)
        
#         # Sort by proportion
#         colors_with_props = []
#         for i in range(k):
#             color = centers[i].astype(int)
#             proportion = label_counts[i] / total
#             colors_with_props.append({
#                 'rgb': color.tolist(),
#                 'proportion': round(proportion, 3)
#             })
        
#         # Sort descending by proportion
#         colors_with_props.sort(key=lambda x: x['proportion'], reverse=True)
#         return colors_with_props
    
#     dominant_colors = get_dominant_colors_kmeans(img_rgb, k=3)
    
#     # ========== 3. DARKNESS SCORE ==========
#     # V channel: 0-255 (OpenCV HSV). Dark if V < 50.
#     v_channel = img_hsv[:, :, 2]
#     dark_pixels = np.sum(v_channel < 50)
#     darkness_score = (dark_pixels / v_channel.size) * 100
#     darkness_score = min(100, darkness_score)
    
#     # ========== 4. PREPROCESSING FOR CONTOUR ANALYSIS ==========
#     # Convert to grayscale and threshold
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     # Adaptive threshold works better for uneven lighting (photo of drawing)
#     binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
#                                    cv2.THRESH_BINARY_INV, 11, 2)
#     # Clean up small noise
#     kernel = np.ones((2,2), np.uint8)
#     binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
#     binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
#     # Find contours
#     contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
#     # ========== 5. DETECT HUMAN FIGURE ==========
#     def is_human_like_contour(contour, img_area):
#         """Heuristics: aspect ratio, area, and shape complexity."""
#         area = cv2.contourArea(contour)
#         if area < img_area * 0.005:  # Too small (0.5% of image)
#             return False
        
#         # Bounding box aspect ratio
#         x, y, w_box, h_box = cv2.boundingRect(contour)
#         if min(w_box, h_box) == 0:
#             return False
#         aspect = max(w_box, h_box) / min(w_box, h_box)
#         if aspect > 3.0:  # Too elongated (maybe a line)
#             return False
        
#         # Solidarity (area / convex hull area)
#         hull = cv2.convexHull(contour)
#         hull_area = cv2.contourArea(hull)
#         if hull_area == 0:
#             return False
#         solidity = area / hull_area
#         # Human figures in children's drawings have solidity 0.3-0.9
#         if solidity < 0.2 or solidity > 0.95:
#             return False
        
#         # Perimeter-to-area ratio (compactness)
#         perimeter = cv2.arcLength(contour, True)
#         if perimeter == 0:
#             return False
#         compactness = (perimeter * perimeter) / area
#         # Human-like shapes are moderately compact (not too spiky, not a perfect circle)
#         if compactness < 10 or compactness > 40:
#             return False
        
#         return True
    
#     human_contours = []
#     for cnt in contours:
#         if is_human_like_contour(cnt, total_area):
#             human_contours.append(cnt)
    
#     # Select largest human-like contour as the main figure
#     main_figure = None
#     figure_area = 0
#     if human_contours:
#         main_figure = max(human_contours, key=cv2.contourArea)
#         figure_area = cv2.contourArea(main_figure)
    
#     figure_ratio = (figure_area / total_area) * 100 if figure_area > 0 else 0
#     small_figure_flag = figure_ratio < 10  # less than 10% of image area
    
#     # ========== 6. DETECT MISSING STRUCTURAL ELEMENTS ==========
#     def detect_missing_parts(figure_contour):
#         """
#         Detect missing head, arms, legs by analyzing convexity defects
#         and contour decomposition.
#         """
#         if figure_contour is None:
#             return ["head", "arms", "legs", "torso"]
        
#         missing = []
        
#         # Approximate contour to reduce points
#         epsilon = 0.02 * cv2.arcLength(figure_contour, True)
#         approx = cv2.approxPolyDP(figure_contour, epsilon, True)
        
#         # Get bounding box
#         x, y, bw, bh = cv2.boundingRect(figure_contour)
        
#         # Create mask of figure
#         mask = np.zeros((bw, bh), dtype=np.uint8)
#         # Shift contour to local coordinates
#         shifted = figure_contour - [x, y]
#         cv2.drawContours(mask, [shifted], -1, 255, thickness=cv2.FILLED)
        
#         # Divide into 3 vertical zones: head (top 30%), torso (middle 40%), legs (bottom 30%)
#         head_end = int(bh * 0.3)
#         torso_end = int(bh * 0.7)
        
#         # Head zone presence
#         head_zone = mask[0:head_end, :]
#         if np.sum(head_zone) < 50:  # very few pixels
#             missing.append("head")
        
#         # Leg zone presence (bottom 30%)
#         leg_zone = mask[torso_end:bh, :]
#         if np.sum(leg_zone) < 100:
#             missing.append("legs")
#         else:
#             # Check if two legs: look for two distinct blobs in leg zone
#             leg_mask = leg_zone.copy()
#             leg_contours, _ = cv2.findContours(leg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#             leg_blobs = [c for c in leg_contours if cv2.contourArea(c) > 50]
#             if len(leg_blobs) < 2:
#                 missing.append("legs (only one detected)")
        
#         # Arm detection: look for horizontal protrusions in middle zone
#         arm_zone = mask[head_end:torso_end, :]
#         # Find contours in arm zone
#         arm_contours, _ = cv2.findContours(arm_zone, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#         # Arms usually extend laterally; check left and right halves
#         left_half = arm_zone[:, :bw//2]
#         right_half = arm_zone[:, bw//2:]
#         left_has = np.sum(left_half) > 200
#         right_has = np.sum(right_half) > 200
#         if not (left_has and right_has):
#             missing.append("arms")
        
#         return missing
    
#     missing_features = detect_missing_parts(main_figure)
    
#     # ========== 7. EMOTION CLASSIFICATION ==========
#     def classify_emotion(dominant_colors, darkness_score, missing_features, small_figure_flag):
#         """
#         Rule-based emotion classification: happy, sad, angry.
#         Features used:
#         - Color: bright vs dark, presence of red/blue/yellow
#         - Darkness score
#         - Missing body parts (sad/angry often have omissions)
#         - Small figure (sad/low self-esteem)
#         """
#         # Extract top color (dominant)
#         top_color = dominant_colors[0]['rgb'] if dominant_colors else [128,128,128]
#         r, g, b = top_color
        
#         # Brightness of top color (rough)
#         brightness = (r + g + b) / 3
        
#         # Simple color emotion mapping
#         is_bright = brightness > 180
#         is_dark = brightness < 80
#         is_red_dominant = r > 150 and g < 100 and b < 100
#         is_blue_dominant = b > 150 and r < 100 and g < 100
#         is_yellow_dominant = r > 150 and g > 150 and b < 100
        
#         # Scoring
#         happy_score = 0
#         sad_score = 0
#         angry_score = 0
        
#         # Color contribution
#         if is_bright:
#             happy_score += 2
#         if is_dark:
#             sad_score += 1
#             angry_score += 1
#         if is_red_dominant:
#             angry_score += 3
#         if is_blue_dominant:
#             sad_score += 2
#         if is_yellow_dominant:
#             happy_score += 2
        
#         # Darkness score (0-100)
#         if darkness_score > 60:
#             sad_score += 2
#             angry_score += 1
#         elif darkness_score > 30:
#             sad_score += 1
        
#         # Missing features: many missing -> sad/angry
#         missing_count = len([f for f in missing_features if f not in ["legs (only one detected)"]])
#         if missing_count >= 3:
#             sad_score += 2
#             angry_score += 1
#         elif missing_count >= 2:
#             sad_score += 1
        
#         # Small figure -> sad or low confidence
#         if small_figure_flag:
#             sad_score += 2
        
#         # Determine emotion
#         scores = {'happy': happy_score, 'sad': sad_score, 'angry': angry_score}
#         emotion = max(scores, key=scores.get)
#         confidence = scores[emotion] / (sum(scores.values()) + 0.001)
        
#         return emotion, round(confidence, 2), scores
    
#     emotion, emotion_conf, emotion_scores = classify_emotion(
#         dominant_colors, darkness_score, missing_features, small_figure_flag
#     )
    
#     # ========== 8. PREPARE OUTPUT ==========
#     result = {
#         'dominant_colors': dominant_colors,
#         'darkness_score': round(darkness_score, 2),
#         'small_figure_flag': small_figure_flag,
#         'figure_area_percent': round(figure_ratio, 2),
#         'missing_features': missing_features,
#         'emotion': {
#             'primary': emotion,
#             'confidence': emotion_conf,
#             'scores': emotion_scores
#         },
#         'summary': f"Detected emotion: {emotion.upper()} (confidence {emotion_conf:.0%}). "
#                    f"Darkness: {darkness_score:.0f}%. "
#                    f"Figure size: {figure_ratio:.1f}% of image. "
#                    f"Missing: {', '.join(missing_features) if missing_features else 'none'}."
#     }
    
#     return result


# # ========== DEMO SCRIPT ==========
# if __name__ == "__main__":
#     import sys
#     import json
    
#     if len(sys.argv) < 2:
#         print("Usage: python nazar_core.py <image_path>")
#         sys.exit(1)
    
#     try:
#         result = analyze_child_drawing(sys.argv[1])
#         print("\n" + "="*60)
#         print("NAZAR.AI ANALYSIS REPORT")
#         print("="*60)
#         print(f"\n🎨 Dominant Colors:")
#         for c in result['dominant_colors']:
#             print(f"   RGB{c['rgb']} — {c['proportion']*100:.1f}%")
        
#         print(f"\n🌑 Darkness Score: {result['darkness_score']}/100")
#         print(f"👤 Small figure (<10% area): {result['small_figure_flag']} ({result['figure_area_percent']}%)")
#         print(f"🧩 Missing features: {result['missing_features'] if result['missing_features'] else 'None'}")
        
#         print(f"\n😊 EMOTION DETECTED: {result['emotion']['primary'].upper()} "
#               f"(confidence {result['emotion']['confidence']:.0%})")
#         print(f"   Scores: Happy={result['emotion']['scores']['happy']}, "
#               f"Sad={result['emotion']['scores']['sad']}, "
#               f"Angry={result['emotion']['scores']['angry']}")
        
#         print(f"\n📝 Summary: {result['summary']}")
#         print("="*60)
        
#         # Save JSON
#         out_file = sys.argv[1].rsplit('.',1)[0] + '_analysis.json'
#         with open(out_file, 'w') as f:
#             json.dump(result, f, indent=2)
#         print(f"\n💾 Full report saved to: {out_file}")
        
#     except Exception as e:
#         print(f"Error: {e}")


import cv2
import numpy as np
from collections import Counter

def analyze_child_drawing(image_path):
    """
    Analyzes a child's drawing for emotional signals, including facial expression.
    
    Returns:
        dict: Contains dominant colors, darkness score, figure info, missing parts,
              facial expression, and emotional modes.
    """
    # ---------- 1. Load image ----------
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot load image from: {image_path}")

    h, w = img.shape[:2]
    total_area = h * w
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # ---------- 2. Dominant colors using OpenCV kmeans ----------
    def get_dominant_colors(image_rgb, k=3):
        pixels = image_rgb.reshape(-1, 3).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        label_counts = Counter(labels.flatten())
        total = len(labels)
        colors = []
        for i in range(k):
            colors.append({
                'rgb': centers[i].astype(int).tolist(),
                'proportion': round(label_counts[i] / total, 3)
            })
        colors.sort(key=lambda x: x['proportion'], reverse=True)
        return colors

    dominant_colors = get_dominant_colors(img_rgb)

    # ---------- 3. Darkness score ----------
    v_channel = img_hsv[:, :, 2]
    dark_pixels = np.sum(v_channel < 50)
    darkness_score = (dark_pixels / v_channel.size) * 100

    # ---------- 4. Preprocess for contour analysis ----------
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    kernel = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # ---------- 5. Find human figure ----------
    def is_human_like(contour, img_area):
        area = cv2.contourArea(contour)
        if area < img_area * 0.005:
            return False
        x, y, bw, bh = cv2.boundingRect(contour)
        if min(bw, bh) == 0:
            return False
        aspect = max(bw, bh) / min(bw, bh)
        if aspect > 3.0:
            return False
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            return False
        solidity = area / hull_area
        if solidity < 0.2 or solidity > 0.95:
            return False
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            return False
        compactness = (perimeter * perimeter) / area
        if compactness < 10 or compactness > 40:
            return False
        return True

    human_contours = [cnt for cnt in contours if is_human_like(cnt, total_area)]
    main_figure = max(human_contours, key=cv2.contourArea) if human_contours else None
    figure_area = cv2.contourArea(main_figure) if main_figure is not None else 0
    figure_ratio = (figure_area / total_area) * 100 if figure_area > 0 else 0
    small_figure_flag = figure_ratio < 10

    # ---------- 6. Missing body parts ----------
    def detect_missing_parts(figure_contour):
        if figure_contour is None:
            return ["head", "arms", "legs", "torso"]
        missing = []
        x, y, bw, bh = cv2.boundingRect(figure_contour)
        mask = np.zeros((bh, bw), dtype=np.uint8)
        shifted = figure_contour - [x, y]
        cv2.drawContours(mask, [shifted], -1, 255, cv2.FILLED)

        head_end = int(bh * 0.3)
        torso_end = int(bh * 0.7)

        head_zone = mask[0:head_end, :]
        if np.sum(head_zone) < 50:
            missing.append("head")

        leg_zone = mask[torso_end:bh, :]
        if np.sum(leg_zone) < 100:
            missing.append("legs")
        else:
            leg_contours, _ = cv2.findContours(leg_zone, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            leg_blobs = [c for c in leg_contours if cv2.contourArea(c) > 50]
            if len(leg_blobs) < 2:
                missing.append("legs (only one)")

        arm_zone = mask[head_end:torso_end, :]
        left_half = arm_zone[:, :bw//2]
        right_half = arm_zone[:, bw//2:]
        if np.sum(left_half) < 200 or np.sum(right_half) < 200:
            missing.append("arms")
        return missing

    missing_features = detect_missing_parts(main_figure)

    # ---------- 7. Facial expression detection ----------
    def detect_facial_expression(figure_contour, original_img):
        """
        Extract head region, detect eyes and mouth, classify expression.
        Returns expression string and confidence.
        """
        if figure_contour is None:
            return "neutral", 0.0

        x, y, fw, fh = cv2.boundingRect(figure_contour)
        # Head: top 30% of figure, centered horizontally
        head_h = int(fh * 0.3)
        head_y = y
        head_x = x + int(fw * 0.2)
        head_w = int(fw * 0.6)
        if head_w <= 0 or head_h <= 0:
            return "neutral", 0.0

        head_roi = original_img[head_y:head_y+head_h, head_x:head_x+head_w]
        if head_roi.size == 0:
            return "neutral", 0.0

        gray_head = cv2.cvtColor(head_roi, cv2.COLOR_BGR2GRAY)
        _, head_binary = cv2.threshold(gray_head, 127, 255, cv2.THRESH_BINARY_INV)
        head_contours, _ = cv2.findContours(head_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        eye_candidates = []
        mouth_candidates = []
        head_h_local, head_w_local = head_binary.shape

        for cnt in head_contours:
            area = cv2.contourArea(cnt)
            if area < 10:
                continue
            xc, yc, wc, hc = cv2.boundingRect(cnt)
            aspect = wc / hc if hc > 0 else 0
            # Eyes: small, circular, in upper half
            if 0.5 <= aspect <= 2 and 20 <= area <= 200:
                if yc + hc < head_h_local // 2:
                    eye_candidates.append((cnt, xc, yc, wc, hc))
            # Mouth: wider than tall, in lower half
            elif aspect > 2 and area > 50 and yc > head_h_local // 2:
                mouth_candidates.append((cnt, xc, yc, wc, hc))

        # Group eyes
        eyes = []
        for e in eye_candidates:
            _, xc, yc, wc, hc = e
            eyes.append((xc + wc//2, yc + hc//2))
        eyes.sort(key=lambda p: p[0])
        left_eye = eyes[0] if len(eyes) > 0 else None
        right_eye = eyes[1] if len(eyes) > 1 else None
        has_two_eyes = left_eye is not None and right_eye is not None

        # Analyze mouth shape
        mouth_shape = "none"
        if mouth_candidates:
            mouth_cnt = max(mouth_candidates, key=lambda m: cv2.contourArea(m[0]))[0]
            xm, ym, wm, hm = cv2.boundingRect(mouth_cnt)

            # Approximate curve by sampling y at three x positions
            def get_y_at_x(contour, target_x):
                for point in contour:
                    px, py = point[0]
                    if abs(px - target_x) < 5:
                        return py
                return None

            mid_x = xm + wm//2
            left_x = xm + wm//4
            right_x = xm + 3*wm//4
            y_left = get_y_at_x(mouth_cnt, left_x)
            y_center = get_y_at_x(mouth_cnt, mid_x)
            y_right = get_y_at_x(mouth_cnt, right_x)

            if y_left is not None and y_center is not None and y_right is not None:
                if y_center > y_left and y_center > y_right:
                    mouth_shape = "upward"     # happy
                elif y_center < y_left and y_center < y_right:
                    mouth_shape = "downward"   # sad
                else:
                    mouth_shape = "straight"
            else:
                mouth_shape = "straight"

            # Open/wide mouth (anger/surprise)
            if wm > head_w_local * 0.4 and hm > head_h_local * 0.15:
                mouth_shape = "open"

        # Combine eyes and mouth
        expression = "neutral"
        conf = 0.5
        if has_two_eyes:
            if mouth_shape == "upward":
                expression = "happy"
                conf = 0.85
            elif mouth_shape == "downward":
                expression = "sad"
                conf = 0.85
            elif mouth_shape == "open":
                # Check if eyes are large (surprise) or normal (anger)
                large_eyes = any(cv2.contourArea(e[0]) > 80 for e in eye_candidates)
                expression = "surprised" if large_eyes else "angry"
                conf = 0.75
            else:
                expression = "neutral"
                conf = 0.6
        else:
            if mouth_shape == "upward":
                expression = "happy"
                conf = 0.6
            elif mouth_shape == "downward":
                expression = "sad"
                conf = 0.6
            else:
                expression = "neutral"
                conf = 0.5

        return expression, conf

    facial_expression, facial_conf = detect_facial_expression(main_figure, img)

    # ---------- 8. Holistic emotional modes ----------
    def holistic_modes(colors, darkness, missing, small_flag, face_expr, face_conf):
        modes = []
        # Add facial expression if confident
        if face_conf > 0.6:
            modes.append(face_expr)

        top_rgb = colors[0]['rgb'] if colors else [128,128,128]
        r, g, b = top_rgb
        brightness = (r+g+b)/3

        if darkness > 60:
            modes.append("dark_colors")
        if small_flag:
            modes.append("small_figure")
        if len(missing) >= 2:
            modes.append("incomplete_figure")
        if r > 150 and g < 100 and b < 100:
            modes.append("red_dominant")
        if brightness > 200 and face_expr == "happy":
            modes.append("very_happy")

        # Map to standard emotional modes
        emotional_modes = []
        for m in modes:
            if m in ["happy", "very_happy"]:
                emotional_modes.append("happy")
            elif m in ["sad", "dark_colors", "small_figure"]:
                emotional_modes.append("sad")
            elif m in ["angry", "red_dominant"]:
                emotional_modes.append("angry")
            elif m == "surprised":
                emotional_modes.append("surprised")
            elif m == "incomplete_figure":
                emotional_modes.append("withdrawn")
        # Remove duplicates and limit
        unique = []
        for em in emotional_modes:
            if em not in unique:
                unique.append(em)
        return unique[:3]

    emotional_modes = holistic_modes(dominant_colors, darkness_score,
                                     missing_features, small_figure_flag,
                                     facial_expression, facial_conf)

    # ---------- 9. Final output ----------
    result = {
        'dominant_colors': dominant_colors,
        'darkness_score': round(darkness_score, 2),
        'small_figure_flag': small_figure_flag,
        'figure_area_percent': round(figure_ratio, 2),
        'missing_features': missing_features,
        'facial_expression': {
            'primary': facial_expression,
            'confidence': round(facial_conf, 2)
        },
        'emotional_modes': emotional_modes,
        'summary': (f"Facial expression: {facial_expression}. Emotional modes: {', '.join(emotional_modes)}. "
                    f"Darkness: {darkness_score:.0f}%. Figure size: {figure_ratio:.1f}%. Missing: {missing_features if missing_features else 'none'}.")
    }
    return result


# ---------- Quick test when run directly ----------
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python nazar_core.py <image_path>")
        sys.exit(1)
    res = analyze_child_drawing(sys.argv[1])
    print(res)