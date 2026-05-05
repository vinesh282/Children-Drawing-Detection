
"""
run.py - CLI orchestrator for the Child Drawing Mood Classifier.

Usage:
    python run.py ingest                  # Step 2a: ingest raw images
    python run.py preprocess              # Step 2b: preprocess images
    python run.py extract                 # Step 3:  extract 33 features
    python run.py train                   # Step 4:  train model
    python run.py predict <image_path>    # Step 5:  predict single image
    python run.py predict <image> --gt happy  # with ground truth
    python run.py stats                   # show database stats
    python run.py export <table>          # export table to CSV
    python run.py all                     # run full pipeline (ingest->train)
"""

import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")


def get_db():
    from db_manager import DatabaseManager
    return DatabaseManager()


def cmd_ingest(args):
    from src.preprocessing import ingest_images
    print("[Step 2a] Ingesting images ...")
    db = get_db()
    ingest_images(RAW_DIR, db)
    db.close()


def cmd_preprocess(args):
    from src.preprocessing import preprocess_all
    print("[Step 2b] Preprocessing images ...")
    db = get_db()
    preprocess_all(db, PROC_DIR)
    db.close()


def cmd_extract(args):
    from src.feature_extractor import extract_all
    print("[Step 3] Extracting 33 features ...")
    db = get_db()
    extract_all(db, PROC_DIR)
    db.close()


def cmd_train(args):
    from src.train import train
    print("[Step 4] Training model ...")
    db = get_db()
    train(db, model_dir=MODEL_DIR, reports_dir=REPORTS_DIR)
    db.close()


def cmd_predict(args):
    from src.predict import predict_and_log
    print("[Step 5] Predicting ...")
    db = get_db()
    result = predict_and_log(
        args.image_path, db,
        model_path=args.model or os.path.join(MODEL_DIR, "classifier.pkl"),
        ground_truth_mood=args.gt)
    db.close()
    return result


def cmd_stats(args):
    import json
    db = get_db()
    stats = db.get_stats()
    print(json.dumps(stats, indent=2))
    db.close()


def cmd_export(args):
    db = get_db()
    out = os.path.join(REPORTS_DIR, f"{args.table}.csv")
    db.export_to_csv(args.table, out)
    db.close()


def cmd_all(args):
    print("=" * 50)
    print("Running full pipeline")
    print("=" * 50)
    cmd_ingest(args)
    cmd_preprocess(args)
    cmd_extract(args)
    cmd_train(args)
    print("=" * 50)
    print("Pipeline complete!")


def main():
    parser = argparse.ArgumentParser(
        description="Child Drawing Mood Classifier - CLI Orchestrator")
    sub = parser.add_subparsers(dest="command", help="Available commands")

    sub.add_parser("ingest", help="Ingest raw images into DB")
    sub.add_parser("preprocess", help="Preprocess images (128x128, denoise, CLAHE)")
    sub.add_parser("extract", help="Extract 33 features from processed images")
    sub.add_parser("train", help="Train model with stratified CV")

    p_pred = sub.add_parser("predict", help="Predict mood for an image")
    p_pred.add_argument("image_path", help="Path to image")
    p_pred.add_argument("--gt", help="Ground truth mood label")
    p_pred.add_argument("--model", help="Path to model .pkl")

    sub.add_parser("stats", help="Show database statistics")

    p_exp = sub.add_parser("export", help="Export a DB table to CSV")
    p_exp.add_argument("table", help="Table name (images, features, predictions, etc.)")

    sub.add_parser("all", help="Run full pipeline: ingest -> preprocess -> extract -> train")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    dispatch = {
        "ingest": cmd_ingest, "preprocess": cmd_preprocess,
        "extract": cmd_extract, "train": cmd_train,
        "predict": cmd_predict, "stats": cmd_stats,
        "export": cmd_export, "all": cmd_all,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
