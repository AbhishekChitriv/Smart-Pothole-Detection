import sqlite3
import json
import os
import threading
from pathlib import Path
from datetime import datetime

DB_PATH = Path("/tmp/roadvision.db") if os.environ.get("VERCEL") else (Path(__file__).parent / "roadvision.db")
_db_lock = threading.Lock()

def get_db_connection():
    """Create a thread-safe connection to SQLite database."""
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize database tables for sessions, media, and reports."""
    with _db_lock:
        conn = get_db_connection()
        cursor = conn.cursor()

        # Sessions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                session_type TEXT NOT NULL, /* 'live_monitoring' or 'upload' */
                name TEXT,
                status TEXT NOT NULL, /* 'active', 'completed', 'stopped' */
                start_time TEXT NOT NULL,
                end_time TEXT,
                duration_sec INTEGER DEFAULT 0,
                images_count INTEGER DEFAULT 0,
                videos_count INTEGER DEFAULT 0,
                total_potholes INTEGER DEFAULT 0,
                total_cracks INTEGER DEFAULT 0,
                total_defects INTEGER DEFAULT 0,
                hazard_level TEXT DEFAULT 'SAFE',
                report_id TEXT,
                created_at TEXT NOT NULL
            )
        """)

        # Media records table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS media_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                media_type TEXT NOT NULL, /* 'image' or 'video' */
                original_filename TEXT,
                file_path TEXT NOT NULL,
                annotated_path TEXT,
                timestamp TEXT NOT NULL,
                potholes_count INTEGER DEFAULT 0,
                cracks_count INTEGER DEFAULT 0,
                total_defects INTEGER DEFAULT 0,
                detections_json TEXT,
                processed INTEGER DEFAULT 1,
                FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE CASCADE
            )
        """)

        # Reports table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS reports (
                report_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                title TEXT,
                report_type TEXT NOT NULL,
                generated_at TEXT NOT NULL,
                summary_text TEXT,
                pdf_path TEXT,
                metrics_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE CASCADE
            )
        """)

        conn.commit()
        conn.close()

def create_session(session_id: str, session_type: str, name: str = None, start_time: str = None) -> dict:
    """Create a new session record."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    start_time = start_time or now_str
    name = name or (f"Live Survey {datetime.now().strftime('%b %d, %H:%M')}" if session_type == 'live_monitoring' else f"Upload Analysis {datetime.now().strftime('%b %d, %H:%M')}")
    
    with _db_lock:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO sessions (
                session_id, session_type, name, status, start_time, end_time,
                duration_sec, images_count, videos_count, total_potholes, total_cracks,
                total_defects, hazard_level, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session_id, session_type, name, 'active', start_time, None,
            0, 0, 0, 0, 0, 0, 'OPTIMAL', now_str
        ))
        conn.commit()
        conn.close()
        
    return get_session(session_id)

def get_session(session_id: str) -> dict:
    """Retrieve session by ID."""
    with _db_lock:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,))
        row = cursor.fetchone()
        conn.close()
        return dict(row) if row else None

def update_session(session_id: str, **kwargs) -> dict:
    """Update session fields dynamically."""
    if not kwargs:
        return get_session(session_id)
        
    set_clause = ", ".join([f"{k} = ?" for k in kwargs.keys()])
    values = list(kwargs.values()) + [session_id]
    
    with _db_lock:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(f"UPDATE sessions SET {set_clause} WHERE session_id = ?", values)
        conn.commit()
        conn.close()
        
    return get_session(session_id)

def add_media_record(
    session_id: str,
    media_type: str,
    original_filename: str,
    file_path: str,
    annotated_path: str = None,
    timestamp: str = None,
    potholes_count: int = 0,
    cracks_count: int = 0,
    total_defects: int = 0,
    detections: list = None
) -> dict:
    """Add a media record and update session totals."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    timestamp = timestamp or now_str
    detections_json = json.dumps(detections or [])
    
    with _db_lock:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO media_records (
                session_id, media_type, original_filename, file_path, annotated_path,
                timestamp, potholes_count, cracks_count, total_defects, detections_json, processed
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
        """, (
            session_id, media_type, original_filename, file_path, annotated_path,
            timestamp, potholes_count, cracks_count, total_defects, detections_json
        ))
        media_id = cursor.lastrowid
        
        # Increment session counts
        if media_type == 'image':
            cursor.execute("""
                UPDATE sessions SET 
                    images_count = images_count + 1,
                    total_potholes = total_potholes + ?,
                    total_cracks = total_cracks + ?,
                    total_defects = total_defects + ?
                WHERE session_id = ?
            """, (potholes_count, cracks_count, total_defects, session_id))
        else:
            cursor.execute("""
                UPDATE sessions SET 
                    videos_count = videos_count + 1,
                    total_potholes = total_potholes + ?,
                    total_cracks = total_cracks + ?,
                    total_defects = total_defects + ?
                WHERE session_id = ?
            """, (potholes_count, cracks_count, total_defects, session_id))
            
        # Re-evaluate session hazard level
        cursor.execute("SELECT total_potholes, total_cracks, total_defects FROM sessions WHERE session_id = ?", (session_id,))
        s_row = cursor.fetchone()
        if s_row:
            p = s_row['total_potholes']
            c = s_row['total_cracks']
            t = s_row['total_defects']
            if p >= 2 or (p > 0 and t >= 3):
                hazard = "HIGH HAZARD"
            elif p > 0 or c >= 2:
                hazard = "MODERATE RISK"
            elif c > 0:
                hazard = "LOW RISK"
            else:
                hazard = "OPTIMAL"
            cursor.execute("UPDATE sessions SET hazard_level = ? WHERE session_id = ?", (hazard, session_id))
            
        conn.commit()
        conn.close()
        
    return {
        "id": media_id,
        "session_id": session_id,
        "media_type": media_type,
        "file_path": file_path,
        "annotated_path": annotated_path,
        "timestamp": timestamp,
        "potholes_count": potholes_count,
        "cracks_count": cracks_count,
        "total_defects": total_defects,
        "detections": detections or []
    }

def get_session_media(session_id: str) -> list:
    """Retrieve all media records for a given session."""
    with _db_lock:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM media_records WHERE session_id = ? ORDER BY id ASC", (session_id,))
        rows = cursor.fetchall()
        conn.close()
        
        result = []
        for r in rows:
            d = dict(r)
            try:
                d['detections'] = json.loads(d['detections_json']) if d.get('detections_json') else []
            except Exception:
                d['detections'] = []
            result.append(d)
        return result

def save_report(
    report_id: str,
    session_id: str,
    title: str,
    report_type: str,
    summary_text: str,
    pdf_path: str,
    metrics: dict
) -> dict:
    """Create or update a report record."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    metrics_json = json.dumps(metrics or {})
    
    with _db_lock:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT report_id FROM reports WHERE report_id = ?", (report_id,))
        exists = cursor.fetchone()
        
        if exists:
            cursor.execute("""
                UPDATE reports SET 
                    title = ?, summary_text = ?, pdf_path = ?, metrics_json = ?, generated_at = ?
                WHERE report_id = ?
            """, (title, summary_text, pdf_path, metrics_json, now_str, report_id))
        else:
            cursor.execute("""
                INSERT INTO reports (
                    report_id, session_id, title, report_type, generated_at,
                    summary_text, pdf_path, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                report_id, session_id, title, report_type, now_str,
                summary_text, pdf_path, metrics_json, now_str
            ))
            
        cursor.execute("UPDATE sessions SET report_id = ? WHERE session_id = ?", (report_id, session_id))
        conn.commit()
        conn.close()
        
    return get_report(report_id)

def get_report(report_id: str) -> dict:
    """Get report by ID."""
    with _db_lock:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM reports WHERE report_id = ?", (report_id,))
        row = cursor.fetchone()
        conn.close()
        
        if not row:
            return None
        d = dict(row)
        try:
            d['metrics'] = json.loads(d['metrics_json']) if d.get('metrics_json') else {}
        except Exception:
            d['metrics'] = {}
        return d

def get_report_by_session(session_id: str) -> dict:
    """Get report for a given session."""
    with _db_lock:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM reports WHERE session_id = ? ORDER BY generated_at DESC LIMIT 1", (session_id,))
        row = cursor.fetchone()
        conn.close()
        
        if not row:
            return None
        d = dict(row)
        try:
            d['metrics'] = json.loads(d['metrics_json']) if d.get('metrics_json') else {}
        except Exception:
            d['metrics'] = {}
        return d

def get_all_history(filter_type: str = None) -> list:
    """Get all sessions ordered by creation date descending."""
    with _db_lock:
        conn = get_db_connection()
        cursor = conn.cursor()
        if filter_type and filter_type in ('live_monitoring', 'upload'):
            cursor.execute("SELECT * FROM sessions WHERE session_type = ? ORDER BY created_at DESC", (filter_type,))
        else:
            cursor.execute("SELECT * FROM sessions ORDER BY created_at DESC")
        rows = cursor.fetchall()
        conn.close()
        return [dict(r) for r in rows]

def delete_session(session_id: str) -> bool:
    """Delete a session, its media records, and report from the database."""
    with _db_lock:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM media_records WHERE session_id = ?", (session_id,))
        cursor.execute("DELETE FROM reports WHERE session_id = ?", (session_id,))
        cursor.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        conn.commit()
        conn.close()
    return True

# Initialize database tables immediately on import
init_db()
