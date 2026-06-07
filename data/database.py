"""SQLite 数据库基础操作"""

import sqlite3
import os
from pathlib import Path
from typing import Optional
from utils.logger import get_logger


class Database:
    """SQLite 数据库管理器"""

    def __init__(self, db_path: str = "data/database.db"):
        self.db_path = db_path
        self._log = get_logger("Database")
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    def _init_db(self):
        """初始化数据库文件和表结构"""
        # 确保目录存在
        db_dir = Path(self.db_path).parent
        db_dir.mkdir(parents=True, exist_ok=True)

        try:
            self._conn = sqlite3.connect(self.db_path)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._create_tables()
            self._log.info("数据库已初始化: %s", self.db_path)
        except Exception as e:
            self._log.exception("数据库初始化失败: %s", e)

    def _create_tables(self):
        """创建表结构"""
        cursor = self._conn.cursor()

        cursor.executescript("""
            -- 操作员表
            CREATE TABLE IF NOT EXISTS operators (
                operator_id TEXT PRIMARY KEY,
                name        TEXT NOT NULL,
                created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            -- 扳手信息库
            CREATE TABLE IF NOT EXISTS wrenches (
                wrench_id      TEXT PRIMARY KEY,
                standard_value REAL NOT NULL,
                tolerance      REAL NOT NULL,
                model          TEXT,
                min_torque     REAL,
                max_torque     REAL,
                cert_date      DATE,
                cert_due_date  DATE,
                notes          TEXT,
                created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            -- 校验主记录
            CREATE TABLE IF NOT EXISTS calibration_sessions (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                wrench_id      TEXT NOT NULL,
                operator_id    TEXT NOT NULL,
                test_round     INTEGER DEFAULT 0,
                final_result   TEXT,
                total_peaks    INTEGER DEFAULT 5,
                fail_count     INTEGER DEFAULT 0,
                standard_value REAL,
                tolerance      REAL,
                min_limit      REAL,
                max_limit      REAL,
                created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (wrench_id) REFERENCES wrenches(wrench_id),
                FOREIGN KEY (operator_id) REFERENCES operators(operator_id)
            );

            -- 每次峰值记录
            CREATE TABLE IF NOT EXISTS calibration_peaks (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  INTEGER NOT NULL,
                seq         INTEGER NOT NULL,
                peak_value  REAL,
                result      TEXT,
                screenshot  TEXT,
                created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES calibration_sessions(id)
            );

            -- 索引
            CREATE INDEX IF NOT EXISTS idx_sessions_wrench
                ON calibration_sessions(wrench_id);
            CREATE INDEX IF NOT EXISTS idx_sessions_date
                ON calibration_sessions(created_at);
            CREATE INDEX IF NOT EXISTS idx_peaks_session
                ON calibration_peaks(session_id);
        """)

        self._conn.commit()

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._init_db()
        return self._conn

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        """执行 SQL（自动重试一次）"""
        try:
            return self.conn.execute(sql, params)
        except sqlite3.OperationalError as e:
            self._log.warning("数据库操作异常，重试中: %s", e)
            self._conn = None
            self._init_db()
            return self.conn.execute(sql, params)

    def executemany(self, sql: str, params_list: list):
        return self.conn.executemany(sql, params_list)

    def commit(self):
        self.conn.commit()

    def close(self):
        if self._conn:
            self._conn.close()
            self._conn = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
