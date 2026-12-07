"""
SQLite Scan History, Field Log, and Farmer Feedback storage for CropGuard AI.

Stores completed crop leaf diagnoses locally in `instance/cropguard.db`
so farmers can review past scans, submit accuracy feedback, track field health
trends, and export PDF advisory reports.
"""

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
IS_VERCEL = bool(os.environ.get("VERCEL"))
INSTANCE_DIR = Path("/tmp") if IS_VERCEL else (BASE_DIR / "instance")
DB_PATH = INSTANCE_DIR / "cropguard.db"


def _get_conn(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the scans table and migrate new columns if needed."""
    with _get_conn(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source_name TEXT NOT NULL,
                image_filename TEXT NOT NULL,
                gradcam_filename TEXT,
                raw_label TEXT NOT NULL,
                crop TEXT NOT NULL,
                disease_name TEXT NOT NULL,
                confidence REAL NOT NULL,
                severity TEXT NOT NULL,
                is_healthy INTEGER NOT NULL,
                is_uncertain INTEGER NOT NULL,
                leaf_likelihood REAL NOT NULL,
                top_predictions_json TEXT NOT NULL,
                image_meta_json TEXT NOT NULL,
                feedback_accurate INTEGER,
                corrected_label TEXT
            )
            """
        )
        # Lightweight forward migration for existing databases
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(scans)").fetchall()
        }
        if "feedback_accurate" not in existing_cols:
            conn.execute("ALTER TABLE scans ADD COLUMN feedback_accurate INTEGER")
        if "corrected_label" not in existing_cols:
            conn.execute("ALTER TABLE scans ADD COLUMN corrected_label TEXT")
        conn.commit()


def save_scan(record: Dict[str, Any], db_path: Path = DB_PATH) -> int:
    """Insert a scan record and return its integer ID."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with _get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO scans (
                created_at, source_name, image_filename, gradcam_filename,
                raw_label, crop, disease_name, confidence, severity,
                is_healthy, is_uncertain, leaf_likelihood,
                top_predictions_json, image_meta_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                record["source_name"],
                record["image_filename"],
                record.get("gradcam_filename") or "",
                record["raw_label"],
                record["crop"],
                record["disease_name"],
                float(record["confidence"]),
                record["severity"],
                1 if record["is_healthy"] else 0,
                1 if record["is_uncertain"] else 0,
                float(record.get("leaf_likelihood", 1.0)),
                json.dumps(record.get("top_predictions", [])),
                json.dumps(record.get("image_meta", {})),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def save_feedback(
    scan_id: int,
    is_accurate: bool,
    corrected_label: str = "",
    db_path: Path = DB_PATH,
) -> bool:
    """Record farmer feedback (accurate or corrected class label) for a scan."""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE scans
            SET feedback_accurate = ?, corrected_label = ?
            WHERE id = ?
            """,
            (1 if is_accurate else 0, corrected_label.strip(), scan_id),
        )
        conn.commit()
        return cur.rowcount > 0


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    data = dict(row)
    data["is_healthy"] = bool(data["is_healthy"])
    data["is_uncertain"] = bool(data["is_uncertain"])
    data["top_predictions"] = json.loads(data.pop("top_predictions_json") or "[]")
    data["image_meta"] = json.loads(data.pop("image_meta_json") or "{}")
    return data


def list_scans(limit: int = 100, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Return recent scans ordered newest-first."""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM scans ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_scan(scan_id: int, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    """Fetch a single scan by ID, or None if not found."""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
    return _row_to_dict(row) if row else None


def delete_scan(scan_id: int, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    """Delete a scan by ID and return the deleted row (for image cleanup)."""
    existing = get_scan(scan_id, db_path)
    if not existing:
        return None
    with _get_conn(db_path) as conn:
        conn.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
        conn.commit()
    return existing


def clear_scans(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Delete all scan rows and return them so caller can remove upload files."""
    existing = list_scans(limit=1000, db_path=db_path)
    with _get_conn(db_path) as conn:
        conn.execute("DELETE FROM scans")
        conn.commit()
    return existing


def get_scan_stats(db_path: Path = DB_PATH) -> Dict[str, int]:
    """Compute simple aggregate counts for the scan history dashboard."""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN is_healthy = 1 THEN 1 ELSE 0 END) AS healthy,
                SUM(CASE WHEN is_healthy = 0 AND is_uncertain = 0 THEN 1 ELSE 0 END) AS diseased,
                SUM(CASE WHEN is_uncertain = 1 THEN 1 ELSE 0 END) AS uncertain,
                SUM(CASE WHEN feedback_accurate IS NOT NULL THEN 1 ELSE 0 END) AS feedback_count
            FROM scans
            """
        ).fetchone()
    return {
        "total": int(row["total"] or 0),
        "healthy": int(row["healthy"] or 0),
        "diseased": int(row["diseased"] or 0),
        "uncertain": int(row["uncertain"] or 0),
        "feedback_count": int(row["feedback_count"] or 0),
    }


def get_referenced_filenames(db_path: Path = DB_PATH) -> set:
    """Return all upload and gradcam filenames currently referenced in scan history."""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT image_filename, gradcam_filename FROM scans"
        ).fetchall()
    refs = set()
    for row in rows:
        if row["image_filename"]:
            refs.add(row["image_filename"])
        if row["gradcam_filename"]:
            refs.add(row["gradcam_filename"])
    return refs
