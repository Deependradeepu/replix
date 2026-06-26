"""
SQLite Memory Implementation.
"""

import sqlite3
import uuid
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Any

from replix.memory.base import ConversationMemory, Conversation, Message

class SQLiteMemory(ConversationMemory):
    """
    SQLite-based conversation memory.
    """
    
    def __init__(self, db_path: str = "replix_memory.db", timeout: float = 20.0):
        self.db_path = db_path
        self.timeout = timeout
        self._init_db()
        
    def _get_connection(self):
        """Get database connection with timeout and row factory."""
        conn = sqlite3.connect(self.db_path, timeout=self.timeout)
        conn.row_factory = sqlite3.Row
        return conn
        
    def _init_db(self):
        """Initialize database schema."""
        conn = self._get_connection()
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            cursor = conn.cursor()
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT,
                    created_at TEXT,
                    updated_at TEXT,
                    model TEXT,
                    system_prompt TEXT,
                    metadata TEXT
                )
            """)
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT,
                    role TEXT,
                    content TEXT,
                    tool_calls INTEGER DEFAULT 0,
                    created_at TEXT,
                    metadata TEXT,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
                )
            """)
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT,
                    event_type TEXT,
                    data TEXT,
                    created_at TEXT,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
                )
            """)
            conn.commit()
        finally:
            conn.close()

    def create_conversation(self, model: str, system_prompt: str, title: str = "New Conversation") -> str:
        conv_id = str(uuid.uuid4())
        now = datetime.now().isoformat()
        
        conn = self._get_connection()
        try:
            conn.execute(
                "INSERT INTO conversations (id, title, created_at, updated_at, model, system_prompt, metadata) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (conv_id, title, now, now, model, system_prompt, "{}")
            )
            conn.commit()
            return conv_id
        finally:
            conn.close()
            
    def add_message(self, conversation_id: str, role: str, content: str, tool_calls: int = 0) -> None:
        now = datetime.now().isoformat()
        conn = self._get_connection()
        try:
            conn.execute(
                "INSERT INTO messages (conversation_id, role, content, tool_calls, created_at, metadata) VALUES (?, ?, ?, ?, ?, ?)",
                (conversation_id, role, content, tool_calls, now, "{}")
            )
            
            # Update conversation timestamp
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
            
            # Auto-title logic
            if role == "user":
                cursor = conn.execute("SELECT title FROM conversations WHERE id = ?", (conversation_id,))
                row = cursor.fetchone()
                if row and row["title"] == "New Conversation":
                    new_title = content[:30] + "..." if len(content) > 30 else content
                    conn.execute("UPDATE conversations SET title = ? WHERE id = ?", (new_title, conversation_id))
            
            conn.commit()
        finally:
            conn.close()
            
    def get_messages(self, conversation_id: str) -> List[dict[str, Any]]:
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC", 
                (conversation_id,)
            )
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()
            
    def list_conversations(self, limit: int = 20) -> List[Conversation]:
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                "SELECT * FROM conversations ORDER BY updated_at DESC LIMIT ?", 
                (limit,)
            )
            result = []
            for row in cursor.fetchall():
                data = dict(row)
                meta = {}
                try:
                    meta = json.loads(data.pop("metadata", "{}"))
                except:
                    pass
                try:
                    result.append(Conversation(**data, metadata=meta))
                except Exception:
                    pass # Skip invalid
            return result
        finally:
            conn.close()

    def get_conversation(self, conversation_id: str) -> Optional[Conversation]:
        conn = self._get_connection()
        try:
            cursor = conn.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,))
            row = cursor.fetchone()
            if not row:
                return None
            data = dict(row)
            meta = {}
            try:
                meta = json.loads(data.pop("metadata", "{}"))
            except:
                pass
            return Conversation(**data, metadata=meta)
        finally:
            conn.close()

    def update_conversation(self, conversation_id: str, **kwargs) -> None:
        if not kwargs:
            return
            
        columns = []
        values = []
        for k, v in kwargs.items():
            if k in ["title", "model", "system_prompt"]:
                columns.append(f"{k} = ?")
                values.append(v)
        
        if not columns:
            return
            
        values.append(conversation_id)
        query = f"UPDATE conversations SET {', '.join(columns)} WHERE id = ?"
        
        conn = self._get_connection()
        try:
            conn.execute(query, values)
            conn.commit()
        finally:
            conn.close()

    def add_event(self, conversation_id: str, event_type: str, data: dict) -> None:
        now = datetime.now().isoformat()
        conn = self._get_connection()
        try:
            conn.execute(
                "INSERT INTO events (conversation_id, event_type, data, created_at) VALUES (?, ?, ?, ?)",
                (conversation_id, event_type, json.dumps(data), now)
            )
            conn.commit()
        finally:
            conn.close()
            
    def get_events(self, conversation_id: str) -> List[dict[str, Any]]:
        conn = self._get_connection()
        try:
            cursor = conn.execute("SELECT * FROM events WHERE conversation_id = ? ORDER BY id ASC", (conversation_id,))
            events = []
            for row in cursor.fetchall():
                evt = dict(row)
                try:
                    evt["data"] = json.loads(evt["data"])
                except:
                    pass
                events.append(evt)
            return events
        finally:
            conn.close()
