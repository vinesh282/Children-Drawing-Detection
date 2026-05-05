"""
db_manager.py - SQLite database manager (Step 1).
Tables: images, features, predictions, training_sessions, feature_importance.
"""

import sqlite3
import json
import csv
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "database", "drawings.db")


class DatabaseManager:

    def __init__(self, db_path=None):
        self.db_path = db_path or DB_PATH
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self._create_tables()

    # ------------------------------------------------------------------ #
    #  Schema                                                              #
    # ------------------------------------------------------------------ #

    def _create_tables(self):
        c = self.conn.cursor()

        c.execute("""
        CREATE TABLE IF NOT EXISTS images (
            image_id      INTEGER PRIMARY KEY AUTOINCREMENT,
            filename      TEXT    NOT NULL,
            filepath      TEXT    NOT NULL,
            original_mood TEXT,
            width         INTEGER,
            height        INTEGER,
            file_size     INTEGER,
            processed     BOOLEAN DEFAULT 0,
            date_added    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )""")

        c.execute("""
        CREATE TABLE IF NOT EXISTS features (
            feature_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id      INTEGER NOT NULL UNIQUE,
            features_json TEXT    NOT NULL,
            num_features  INTEGER NOT NULL,
            extracted_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (image_id) REFERENCES images(image_id)
        )""")

        c.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            prediction_id        INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id             INTEGER NOT NULL,
            method               TEXT    NOT NULL CHECK(method IN ('ml','rule')),
            predicted_mood       TEXT,
            confidence           REAL,
            probabilities_json   TEXT,
            rule_details_json    TEXT,
            prediction_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            was_correct          BOOLEAN,
            FOREIGN KEY (image_id) REFERENCES images(image_id)
        )""")

        c.execute("""
        CREATE TABLE IF NOT EXISTS training_sessions (
            session_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            model_path    TEXT,
            accuracy      REAL,
            f1_score      REAL,
            num_samples   INTEGER,
            num_features  INTEGER,
            cv_scores_json TEXT,
            params_json   TEXT,
            trained_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )""")

        c.execute("""
        CREATE TABLE IF NOT EXISTS feature_importance (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id    INTEGER NOT NULL,
            feature_name  TEXT    NOT NULL,
            importance    REAL    NOT NULL,
            rank          INTEGER,
            FOREIGN KEY (session_id) REFERENCES training_sessions(session_id)
        )""")

        # Indexes
        c.execute("CREATE INDEX IF NOT EXISTS idx_images_mood ON images(original_mood)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_features_image ON features(image_id)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_pred_image ON predictions(image_id)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_fi_session ON feature_importance(session_id)")

        self.conn.commit()

    # ------------------------------------------------------------------ #
    #  Images                                                              #
    # ------------------------------------------------------------------ #

    def add_image(self, filename, filepath, width, height, file_size,
                  original_mood=None):
        try:
            cur = self.conn.cursor()
            cur.execute("""
                INSERT INTO images
                    (filename, filepath, width, height, file_size, original_mood)
                VALUES (?,?,?,?,?,?)""",
                (filename, filepath, width, height, file_size, original_mood))
            self.conn.commit()
            return cur.lastrowid
        except sqlite3.Error as e:
            print(f"[DB] add_image error: {e}")
            return None

    def get_image_by_filename(self, filename):
        cur = self.conn.cursor()
        cur.execute("SELECT * FROM images WHERE filename=?", (filename,))
        return cur.fetchone()

    def mark_processed(self, image_id):
        self.conn.execute(
            "UPDATE images SET processed=1 WHERE image_id=?", (image_id,))
        self.conn.commit()

    def get_image_count(self):
        return self.conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]

    def get_unprocessed_images(self):
        cur = self.conn.execute(
            "SELECT * FROM images WHERE processed=0")
        return [dict(r) for r in cur.fetchall()]

    # ------------------------------------------------------------------ #
    #  Features                                                            #
    # ------------------------------------------------------------------ #

    def save_features(self, image_id, features_dict):
        try:
            j = json.dumps(features_dict)
            n = len(features_dict)
            self.conn.execute("""
                INSERT OR REPLACE INTO features
                    (image_id, features_json, num_features)
                VALUES (?,?,?)""", (image_id, j, n))
            self.conn.commit()
        except sqlite3.Error as e:
            print(f"[DB] save_features error: {e}")

    def get_features_for_training(self):
        """Return (X list-of-dicts, y list-of-str) for all images with
        both features and a ground-truth mood."""
        cur = self.conn.execute("""
            SELECT f.features_json, i.original_mood
            FROM features f
            JOIN images i ON f.image_id = i.image_id
            WHERE i.original_mood IS NOT NULL""")
        X, y = [], []
        for row in cur.fetchall():
            X.append(json.loads(row["features_json"]))
            y.append(row["original_mood"])
        return X, y

    # ------------------------------------------------------------------ #
    #  Predictions                                                         #
    # ------------------------------------------------------------------ #

    def save_prediction(self, image_id, method, predicted_mood, confidence,
                        probabilities_dict=None, rule_details_dict=None):
        try:
            pj = json.dumps(probabilities_dict) if probabilities_dict else None
            rj = json.dumps(rule_details_dict, default=str) if rule_details_dict else None
            cur = self.conn.cursor()
            cur.execute("""
                INSERT INTO predictions
                    (image_id, method, predicted_mood, confidence,
                     probabilities_json, rule_details_json)
                VALUES (?,?,?,?,?,?)""",
                (image_id, method, predicted_mood, confidence, pj, rj))
            self.conn.commit()
            return cur.lastrowid
        except sqlite3.Error as e:
            print(f"[DB] save_prediction error: {e}")
            return None

    def update_was_correct(self, prediction_id, was_correct):
        self.conn.execute(
            "UPDATE predictions SET was_correct=? WHERE prediction_id=?",
            (was_correct, prediction_id))
        self.conn.commit()

    def get_prediction_history(self, limit=50):
        cur = self.conn.execute("""
            SELECT p.prediction_id, i.filename, p.method,
                   p.predicted_mood, p.confidence,
                   p.prediction_timestamp, p.was_correct
            FROM predictions p
            JOIN images i ON p.image_id = i.image_id
            ORDER BY p.prediction_timestamp DESC
            LIMIT ?""", (limit,))
        return [dict(r) for r in cur.fetchall()]

    def get_prediction_count(self):
        return self.conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]

    def get_predictions_per_method(self):
        cur = self.conn.execute(
            "SELECT method, COUNT(*) AS cnt FROM predictions GROUP BY method")
        return {r["method"]: r["cnt"] for r in cur.fetchall()}

    def get_mood_distribution(self):
        cur = self.conn.execute(
            "SELECT predicted_mood, COUNT(*) AS cnt "
            "FROM predictions GROUP BY predicted_mood")
        return {r["predicted_mood"]: r["cnt"] for r in cur.fetchall()}

    # ------------------------------------------------------------------ #
    #  Training sessions & feature importance                              #
    # ------------------------------------------------------------------ #

    def log_training_session(self, model_path, accuracy, f1_score,
                             num_samples, num_features,
                             cv_scores=None, params=None):
        cur = self.conn.cursor()
        cur.execute("""
            INSERT INTO training_sessions
                (model_path, accuracy, f1_score, num_samples, num_features,
                 cv_scores_json, params_json)
            VALUES (?,?,?,?,?,?,?)""",
            (model_path, accuracy, f1_score, num_samples, num_features,
             json.dumps(cv_scores) if cv_scores else None,
             json.dumps(params, default=str) if params else None))
        self.conn.commit()
        return cur.lastrowid

    def save_feature_importance(self, session_id, importances):
        """importances: list of (feature_name, importance_value)."""
        ranked = sorted(importances, key=lambda x: x[1], reverse=True)
        rows = [(session_id, name, imp, rank+1)
                for rank, (name, imp) in enumerate(ranked)]
        self.conn.executemany("""
            INSERT INTO feature_importance
                (session_id, feature_name, importance, rank)
            VALUES (?,?,?,?)""", rows)
        self.conn.commit()

    # ------------------------------------------------------------------ #
    #  Stats & export                                                      #
    # ------------------------------------------------------------------ #

    def get_stats(self):
        s = {}
        s["total_images"] = self.get_image_count()
        s["total_predictions"] = self.get_prediction_count()
        s["predictions_per_method"] = self.get_predictions_per_method()
        s["mood_distribution"] = self.get_mood_distribution()
        s["total_features_rows"] = self.conn.execute(
            "SELECT COUNT(*) FROM features").fetchone()[0]
        s["total_training_sessions"] = self.conn.execute(
            "SELECT COUNT(*) FROM training_sessions").fetchone()[0]
        return s

    def export_to_csv(self, table_name, output_path):
        cur = self.conn.execute(f"SELECT * FROM {table_name}")
        rows = cur.fetchall()
        if not rows:
            print(f"[DB] No data in '{table_name}' to export.")
            return
        cols = [desc[0] for desc in cur.description]
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for r in rows:
                w.writerow(list(r))
        print(f"[DB] Exported {len(rows)} rows from '{table_name}' to {output_path}")

    # ------------------------------------------------------------------ #
    #  Housekeeping                                                        #
    # ------------------------------------------------------------------ #

    def close(self):
        if self.conn:
            self.conn.close()
            self.conn = None


# ── Self-test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_path = os.path.join("database", "test_db.db")
    db = DatabaseManager(test_path)

    img_id = db.add_image("t.png", "/t.png", 128, 128, 999, original_mood="happy")
    print(f"image_id={img_id}")

    db.save_features(img_id, {"hue_mean": 0.5, "sat_mean": 0.3})
    X, y = db.get_features_for_training()
    print(f"Training data: {len(X)} rows, labels={y}")

    sid = db.log_training_session("models/c.pkl", 0.85, 0.83, 100, 33)
    db.save_feature_importance(sid, [("hue_mean", 0.12), ("sat_mean", 0.09)])

    pid = db.save_prediction(img_id, "ml", "Happy", 87.5,
                             probabilities_dict={"Happy": 87.5})
    print(f"prediction_id={pid}")

    print(f"Stats: {db.get_stats()}")
    db.export_to_csv("images", "reports/test_export.csv")

    db.close()
    os.remove(test_path)
    if os.path.exists("reports/test_export.csv"):
        os.remove("reports/test_export.csv")
    print("Self-test PASSED.")
