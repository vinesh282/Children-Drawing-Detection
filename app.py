"""
app.py - Streamlit web application for Child Drawing Mood Classifier.
Run with: streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
import os
import warnings

from db_manager import DatabaseManager

# ── Page config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Child Drawing Mood Classifier",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ───────────────────────────────────────────────────────────────

MODEL_33 = os.path.join("models", "classifier.pkl")
MODEL_31 = "classifier_augmented.pkl"
CLASS_LABELS = {0: "Happy", 1: "Angry", 2: "Fearful", 3: "Sad"}
MOOD_COLORS = {
    "Happy": "#4CAF50", "Angry": "#f44336",
    "Fearful": "#FF9800", "Sad": "#2196F3",
}


@st.cache_resource
def load_model():
    """Load the best available model. Returns (model, feature_count)."""
    import joblib
    # Prefer the 33-feature model if it exists
    if os.path.isfile(MODEL_33):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return joblib.load(MODEL_33), 33
    # Fall back to the original 31-feature model
    if os.path.isfile(MODEL_31):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return joblib.load(MODEL_31), 31
    return None, 0


@st.cache_resource
def get_db():
    return DatabaseManager()


# ── ML prediction ──────────────────────────────────────────────────────────

def run_ml(model, image_path, feature_count):
    """Predict using the appropriate feature extractor for the model."""
    if feature_count == 33:
        from src.feature_extractor import extract_features, FEATURE_NAMES
        feat_dict = extract_features(image_path)
        X = np.array([[feat_dict.get(fn, 0.0) for fn in FEATURE_NAMES]],
                     dtype=np.float64)
    else:
        # Use the 31-feature extractor from integrated_predict.py
        from integrated_predict import extract_features, get_feature_names
        fnames = get_feature_names(model)
        X = extract_features(image_path, fnames)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]

    label = CLASS_LABELS.get(pred, f"Unknown({pred})")
    conf = float(proba[pred]) * 100
    probs = {CLASS_LABELS[i]: round(float(p) * 100, 2) for i, p in enumerate(proba)}
    return {"predicted_mood": label, "confidence": round(conf, 2),
            "probabilities": probs}


def run_rule(image_path):
    """Run the rule-based analyzer from drawing.py."""
    from drawing import analyze_child_drawing
    return analyze_child_drawing(image_path)


# ── Custom CSS ──────────────────────────────────────────────────────────────

def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main-title {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        font-size: 2.4rem; font-weight: 700; margin-bottom: 0.2rem;
    }
    .sub-title { color: #888; font-size: 1rem; margin-bottom: 1.5rem; }
    .mood-card {
        border-radius: 16px; padding: 1.5rem; text-align: center;
        color: #fff; font-weight: 600; font-size: 1.3rem;
        box-shadow: 0 4px 20px rgba(0,0,0,.15);
    }
    .stat-box {
        background: linear-gradient(135deg, #1e1e2f, #2d2d44);
        border-radius: 12px; padding: 1.2rem; text-align: center;
        color: #fff; box-shadow: 0 2px 12px rgba(0,0,0,.2);
    }
    .stat-box h3 { margin: 0; font-size: 2rem; }
    .stat-box p  { margin: 0; font-size: 0.85rem; color: #aaa; }
    </style>
    """, unsafe_allow_html=True)


# ── Display helpers ─────────────────────────────────────────────────────────

def show_ml_results(ml_result):
    mood = ml_result["predicted_mood"]
    conf = ml_result["confidence"]
    color = MOOD_COLORS.get(mood, "#607D8B")
    st.markdown(
        f'<div class="mood-card" style="background:{color}">'
        f'{mood} - {conf:.1f}% confidence</div>',
        unsafe_allow_html=True)
    st.markdown("#### Probability Distribution")
    for m, p in ml_result["probabilities"].items():
        st.progress(p / 100, text=f"{m}: {p:.1f}%")


def show_rule_results(rule_result):
    modes = rule_result.get("emotional_modes", [])
    face = rule_result.get("facial_expression", {})
    dark = rule_result.get("darkness_score", 0)
    fig = rule_result.get("figure_area_percent", 0)
    small = rule_result.get("small_figure_flag", False)
    missing = rule_result.get("missing_features", [])

    c1, c2, c3 = st.columns(3)
    c1.metric("Emotional Modes", ", ".join(modes) if modes else "none")
    c2.metric("Facial Expression",
              f"{face.get('primary', 'N/A')} ({face.get('confidence', 0):.0%})")
    c3.metric("Darkness Score", f"{dark:.1f} / 100")
    c4, c5 = st.columns(2)
    c4.metric("Figure Size", f"{fig:.1f}%",
              delta="Small" if small else "Normal",
              delta_color="inverse" if small else "normal")
    c5.metric("Missing Parts", ", ".join(missing) if missing else "None")


# ── Main app ────────────────────────────────────────────────────────────────

def main():
    inject_css()
    st.markdown('<p class="main-title">Child Drawing Mood Classifier</p>',
                unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Upload a child\'s drawing to analyse '
                'emotional signals using ML and rule-based methods.</p>',
                unsafe_allow_html=True)

    # Sidebar
    st.sidebar.header("Settings")
    method = st.sidebar.radio("Prediction Method",
                              ["Both", "ML Model", "Rule-Based"], index=0)

    db = get_db()
    model, feat_count = load_model()

    if model and feat_count == 31 and method != "Rule-Based":
        st.sidebar.info("Using 31-feature model (classifier_augmented.pkl)")
    elif model and feat_count == 33 and method != "Rule-Based":
        st.sidebar.success("Using 33-feature model (models/classifier.pkl)")

    tab_predict, tab_history, tab_stats = st.tabs(
        ["Predict", "Prediction History", "Stats"])

    # ── Tab 1: Predict ──────────────────────────────────────────────────
    with tab_predict:
        uploaded = st.file_uploader("Upload a drawing",
                                    type=["jpg", "jpeg", "png", "bmp"])
        if uploaded is not None:
            file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if img_bgr is None:
                st.error("Could not decode image.")
                return

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            st.image(img_rgb, caption=uploaded.name, width=400)

            h, w = img_bgr.shape[:2]
            file_size = len(file_bytes)
            ml_result = None
            rule_result = None

            # Save temp file for extractors
            upload_dir = os.path.join(os.path.dirname(__file__), "uploads")
            os.makedirs(upload_dir, exist_ok=True)
            tmp_path = os.path.join(upload_dir, uploaded.name)
            cv2.imwrite(tmp_path, img_bgr)

            with st.spinner("Analysing drawing..."):
                if method in ("Both", "ML Model"):
                    if model is None:
                        st.error("No model found. Place classifier_augmented.pkl "
                                 "in project root or train with `python run.py all`.")
                    else:
                        try:
                            ml_result = run_ml(model, tmp_path, feat_count)
                        except Exception as e:
                            st.error(f"ML prediction failed: {e}")

                if method in ("Both", "Rule-Based"):
                    try:
                        rule_result = run_rule(tmp_path)
                    except Exception as e:
                        st.error(f"Rule-based analysis failed: {e}")

            # Display results
            st.markdown("---")
            if method == "Both" and ml_result and rule_result:
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("### ML Model")
                    show_ml_results(ml_result)
                with col2:
                    st.markdown("### Rule-Based")
                    show_rule_results(rule_result)
            elif ml_result:
                st.markdown("### ML Model Results")
                show_ml_results(ml_result)
            elif rule_result:
                st.markdown("### Rule-Based Results")
                show_rule_results(rule_result)

            # Save to database
            st.markdown("---")
            st.markdown("#### Save to Database")
            was_correct = st.radio("Was the prediction correct? (optional)",
                                   ["Skip", "Yes", "No"], horizontal=True)
            if st.button("Save Prediction", type="primary"):
                existing = db.get_image_by_filename(uploaded.name)
                if existing:
                    image_id = existing["image_id"]
                else:
                    image_id = db.add_image(uploaded.name, tmp_path, w, h,
                                            file_size)
                if image_id is None:
                    st.error("Failed to save image to database.")
                else:
                    correct_flag = (True if was_correct == "Yes"
                                    else False if was_correct == "No" else None)
                    saved = False
                    if ml_result:
                        pid = db.save_prediction(
                            image_id, "ml", ml_result["predicted_mood"],
                            ml_result["confidence"],
                            probabilities_dict=ml_result["probabilities"])
                        if pid and correct_flag is not None:
                            db.update_was_correct(pid, correct_flag)
                        saved = True
                    if rule_result:
                        modes = rule_result.get("emotional_modes", [])
                        rule_mood = modes[0].capitalize() if modes else "Unknown"
                        face = rule_result.get("facial_expression", {})
                        rule_conf = face.get("confidence", 0) * 100
                        pid = db.save_prediction(
                            image_id, "rule", rule_mood, rule_conf,
                            rule_details_dict=rule_result)
                        if pid and correct_flag is not None:
                            db.update_was_correct(pid, correct_flag)
                        saved = True
                    if saved:
                        st.success("Prediction saved to database!")

    # ── Tab 2: History ──────────────────────────────────────────────────
    with tab_history:
        st.markdown("### Prediction History")
        history = db.get_prediction_history(limit=100)
        if history:
            import pandas as pd
            df = pd.DataFrame(history)
            df.columns = ["ID", "Image", "Method", "Mood",
                          "Confidence (%)", "Timestamp", "Correct?"]
            st.dataframe(df, hide_index=True)
        else:
            st.info("No predictions recorded yet. Upload a drawing to get started!")

    # ── Tab 3: Stats ────────────────────────────────────────────────────
    with tab_stats:
        st.markdown("### Dashboard Statistics")
        stats = db.get_stats()
        c1, c2, c3 = st.columns(3)
        c1.markdown(f'<div class="stat-box"><h3>{stats["total_images"]}</h3>'
                    f'<p>Total Images</p></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="stat-box"><h3>{stats["total_predictions"]}</h3>'
                    f'<p>Total Predictions</p></div>', unsafe_allow_html=True)
        pm = stats["predictions_per_method"]
        c3.markdown(f'<div class="stat-box">'
                    f'<h3>{pm.get("ml",0)} / {pm.get("rule",0)}</h3>'
                    f'<p>ML / Rule Predictions</p></div>', unsafe_allow_html=True)
        md = stats["mood_distribution"]
        if md:
            st.markdown("#### Mood Distribution")
            import pandas as pd
            mdf = pd.DataFrame(list(md.items()), columns=["Mood", "Count"])
            st.bar_chart(mdf.set_index("Mood"))


if __name__ == "__main__":
    main()
