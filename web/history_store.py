"""Private, local-only SQLite record storage for SteelSight.

The database is located in web/data; no internet services or accounts are used.
We only write a record after the user presses a detection button.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

DATA_DIR = Path(__file__).resolve().parent / "data"
DB_PATH = DATA_DIR / "steel_history.sqlite3"
IMAGE_DIR = DATA_DIR / "images"


def _connect():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def initialize():
    with _connect() as con:
        con.execute("""
        CREATE TABLE IF NOT EXISTS inspections (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            batch_id TEXT,
            filename TEXT NOT NULL,
            digest TEXT NOT NULL,
            source TEXT NOT NULL,
            category_code TEXT NOT NULL,
            category_name TEXT NOT NULL,
            confidence REAL NOT NULL,
            probabilities_json TEXT NOT NULL,
            image_width INTEGER NOT NULL,
            image_height INTEGER NOT NULL,
            inference_ms REAL NOT NULL,
            model_signature TEXT NOT NULL,
            image_relpath TEXT
        )
        """)
        con.execute("CREATE INDEX IF NOT EXISTS idx_inspections_created ON inspections(created_at DESC)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_inspections_category ON inspections(category_code)")


def _thumbnail_bytes(image: Image.Image) -> bytes:
    from io import BytesIO
    rgb = image.convert("RGB")
    rgb.thumbnail((1024, 1024))
    bio = BytesIO()
    rgb.save(bio, "JPEG", quality=84, optimize=True)
    return bio.getvalue()


def add_record(filename: str, image: Image.Image, raw_bytes: bytes, prediction: dict[str, Any],
               model_signature: str, source: str = "上传", batch_id: str | None = None,
               save_image: bool = True) -> str:
    """Atomic database record, with an optional compressed on-disk preview."""
    identifier = uuid.uuid4().hex
    relpath = None
    if save_image:
        IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        relpath = f"images/{identifier}.jpg"
        (DATA_DIR / relpath).write_bytes(_thumbnail_bytes(image))
    try:
        with _connect() as con:
            con.execute("""INSERT INTO inspections (
                id, created_at, batch_id, filename, digest, source,
                category_code, category_name, confidence, probabilities_json,
                image_width, image_height, inference_ms, model_signature, image_relpath
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", (
                identifier, datetime.now().astimezone().isoformat(timespec="seconds"),
                batch_id, Path(filename).name, hashlib.sha256(raw_bytes).hexdigest(), source,
                prediction["code"], prediction["name"], float(prediction["confidence"]),
                json.dumps(prediction["probabilities"], ensure_ascii=False),
                int(prediction["image_size"][0]), int(prediction["image_size"][1]),
                float(prediction["inference_ms"]), model_signature, relpath,
            ))
    except Exception:
        if relpath:
            (DATA_DIR / relpath).unlink(missing_ok=True)
        raise
    return identifier


def list_records(limit: int = 2000, category: str | None = None, text: str = "") -> list[dict]:
    clauses = []
    params: list[Any] = []
    if category:
        clauses.append("category_code = ?")
        params.append(category)
    if text.strip():
        clauses.append("filename LIKE ? ESCAPE '\\'")
        escaped = text.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        params.append("%" + escaped + "%")
    where = "WHERE " + " AND ".join(clauses) if clauses else ""
    with _connect() as con:
        rows = con.execute(f"SELECT * FROM inspections {where} ORDER BY created_at DESC, id DESC LIMIT ?",
                           (*params, max(1, min(int(limit), 5000)))).fetchall()
    return [dict(row) for row in rows]


def overview_stats() -> dict[str, Any]:
    with _connect() as con:
        count = con.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
        avg = con.execute("SELECT AVG(confidence) FROM inspections").fetchone()[0]
        dates = con.execute("SELECT COUNT(DISTINCT substr(created_at,1,10)) FROM inspections").fetchone()[0]
        counts = con.execute("SELECT category_code, COUNT(*) AS n FROM inspections GROUP BY category_code").fetchall()
    return {"total": count, "average_confidence": avg, "active_days": dates,
            "categories": {r["category_code"]: r["n"] for r in counts}}


def get_record(identifier: str) -> dict | None:
    with _connect() as con:
        row = con.execute("SELECT * FROM inspections WHERE id=?", (identifier,)).fetchone()
    return dict(row) if row else None


def read_record_image(record: dict) -> bytes | None:
    rel = record.get("image_relpath")
    if not rel:
        return None
    filename = DATA_DIR / "images" / f"{record['id']}.jpg"
    if filename.is_file() and filename.resolve().is_relative_to(IMAGE_DIR.resolve()):
        return filename.read_bytes()
    return None


def delete_records(ids: list[str]) -> int:
    if not ids:
        return 0
    selected = list(dict.fromkeys(ids))
    with _connect() as con:
        rows = con.execute(f"SELECT id,image_relpath FROM inspections WHERE id IN ({','.join('?' for _ in selected)})",
                           selected).fetchall()
        con.executemany("DELETE FROM inspections WHERE id=?", [(r["id"],) for r in rows])
    for row in rows:
        if row["image_relpath"]:
            (IMAGE_DIR / f"{row['id']}.jpg").unlink(missing_ok=True)
    return len(rows)


def clear_all() -> int:
    with _connect() as con:
        rows = con.execute("SELECT id,image_relpath FROM inspections").fetchall()
        con.execute("DELETE FROM inspections")
    for row in rows:
        if row["image_relpath"]:
            (IMAGE_DIR / f"{row['id']}.jpg").unlink(missing_ok=True)
    return len(rows)


def as_export_rows(records: list[dict]) -> list[dict]:
    result = []
    for rec in records:
        item = {"记录ID": rec["id"], "时间": rec["created_at"], "文件": rec["filename"],
                "来源": rec["source"], "类别代号": rec["category_code"],
                "预测类别": rec["category_name"], "最高预测概率(%)": round(rec["confidence"] * 100, 2),
                "耗时(ms)": round(rec["inference_ms"], 1), "模型标识": rec["model_signature"]}
        for code, prob in json.loads(rec["probabilities_json"]).items():
            item[f"{code}(%)"] = round(float(prob) * 100, 2)
        result.append(item)
    return result
