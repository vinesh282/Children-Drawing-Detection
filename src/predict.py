"""
src/predict.py - Step 5: Prediction pipeline.
Loads saved model, extracts features, predicts mood, logs to DB.
"""

import os
import sys
import json
import warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.feature_extractor import extract_features, FEATURE_NAMES


MOOD_LABELS = {0: "Happy", 1: "Angry", 2: "Fearful", 3: "Sad"}
DEFAULT_MODEL = os.path.join("models", "classifier.pkl")


def predict_and_log(image_path, db, model_path=None, ground_truth_mood=None):
    """
    Full prediction pipeline:
      1. Load model
      2. Extract 33 features
      3. Predict mood + probabilities
      4. Save to DB (images + predictions tables)
      5. Return result dict

    Args:
        image_path:        Path to the drawing image.
        db:                DatabaseManager instance.
        model_path:        Path to .pkl model (default: models/classifier.pkl).
        ground_truth_mood: Optional ground truth label for evaluation.

    Returns:
        dict with predicted_mood, confidence, probabilities, image_id, prediction_id.
    """
    import joblib
    import cv2

    model_path = model_path or DEFAULT_MODEL

    # ── Validate inputs ─────────────────────────────────────────────────
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}. Run training first.")

    # ── Load model ──────────────────────────────────────────────────────
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = joblib.load(model_path)

    # ── Extract features ────────────────────────────────────────────────
    feat_dict = extract_features(image_path)
    X = np.array([[feat_dict.get(fn, 0.0) for fn in FEATURE_NAMES]],
                 dtype=np.float64)

    # ── Predict ─────────────────────────────────────────────────────────
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred_class = int(model.predict(X)[0])
        proba = model.predict_proba(X)[0]

    predicted_mood = MOOD_LABELS.get(pred_class, f"Unknown({pred_class})")
    confidence = float(proba[pred_class]) * 100
    prob_dict = {MOOD_LABELS[i]: round(float(p) * 100, 2)
                 for i, p in enumerate(proba)}

    # ── Save image to DB if new ─────────────────────────────────────────
    filename = os.path.basename(image_path)
    existing = db.get_image_by_filename(filename)
    if existing:
        image_id = existing["image_id"]
    else:
        img = cv2.imread(image_path)
        h, w = img.shape[:2] if img is not None else (0, 0)
        fsize = os.path.getsize(image_path)
        image_id = db.add_image(
            filename, image_path, w, h, fsize,
            original_mood=ground_truth_mood)

    # ── Save prediction ─────────────────────────────────────────────────
    prediction_id = db.save_prediction(
        image_id, "ml", predicted_mood, confidence,
        probabilities_dict=prob_dict)

    # ── Check correctness if ground truth provided ──────────────────────
    was_correct = None
    if ground_truth_mood:
        was_correct = predicted_mood.lower() == ground_truth_mood.lower()
        if prediction_id:
            db.update_was_correct(prediction_id, was_correct)

    result = {
        "image_path": image_path,
        "image_id": image_id,
        "prediction_id": prediction_id,
        "predicted_mood": predicted_mood,
        "confidence": round(confidence, 2),
        "probabilities": prob_dict,
        "ground_truth": ground_truth_mood,
        "was_correct": was_correct,
    }

    print(f"  Prediction: {predicted_mood} ({confidence:.1f}%)"
          + (f"  [GT: {ground_truth_mood}, correct={was_correct}]"
             if ground_truth_mood else ""))
    return result
