"""Persistence: JSON document store + SQLite transcript repository."""
from __future__ import annotations
import json, os, sqlite3, time, uuid

class JsonStore:
    def __init__(self, path: str):
        self.path = path
        self._data = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f: self._data = json.load(f)
    def save(self):
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f: json.dump(self._data, f, indent=2)
        os.replace(tmp, self.path)
    def put(self, key: str, value): self._data[key] = value; self.save()
    def get(self, key: str, default=None): return self._data.get(key, default)
    def delete(self, key: str) -> bool:
        if key in self._data: del self._data[key]; self.save(); return True
        return False
    def keys(self): return sorted(self._data)
    def __len__(self): return len(self._data)
    def __contains__(self, key): return key in self._data

class TranscriptRepository:
    """SQLite-backed store for recognition results."""
    def __init__(self, db_path: str = ":memory:"):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("""CREATE TABLE IF NOT EXISTS transcripts(
            id TEXT PRIMARY KEY, audio_path TEXT, text TEXT, language TEXT,
            confidence REAL, duration_s REAL, created_at REAL, metadata TEXT)""")
        self.conn.commit()
    def add(self, text: str, audio_path: str = "", language: str = "en",
            confidence: float = 1.0, duration_s: float = 0.0, metadata=None) -> str:
        rid = uuid.uuid4().hex[:16]
        self.conn.execute("INSERT INTO transcripts VALUES (?,?,?,?,?,?,?,?)",
                          (rid, audio_path, text, language, confidence, duration_s,
                           time.time(), json.dumps(metadata or {})))
        self.conn.commit(); return rid
    def get(self, rid: str):
        row = self.conn.execute("SELECT * FROM transcripts WHERE id=?", (rid,)).fetchone()
        return dict(row) if row else None
    def list_all(self, limit: int = 100):
        rows = self.conn.execute("SELECT * FROM transcripts ORDER BY created_at DESC LIMIT ?",
                                 (limit,)).fetchall()
        return [dict(r) for r in rows]
    def search(self, query: str):
        rows = self.conn.execute("SELECT * FROM transcripts WHERE text LIKE ?",
                                 (f"%{query}%",)).fetchall()
        return [dict(r) for r in rows]
    def delete(self, rid: str) -> bool:
        cur = self.conn.execute("DELETE FROM transcripts WHERE id=?", (rid,))
        self.conn.commit(); return cur.rowcount > 0
    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0]
    def average_confidence(self) -> float:
        row = self.conn.execute("SELECT AVG(confidence) FROM transcripts").fetchone()
        return row[0] or 0.0
    def close(self): self.conn.close()
