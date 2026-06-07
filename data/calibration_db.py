"""校验记录 — 写入/查询校验结果"""

from typing import Optional
from utils.logger import get_logger
from .database import Database


class CalibrationDB:
    """校验记录数据库操作"""

    def __init__(self, db: Database):
        self.db = db
        self._log = get_logger("CalibrationDB")

    def create_session(self, wrench_id: str, operator_id: str,
                       test_round: int = 0, standard_value: float = None,
                       tolerance: float = None) -> Optional[int]:
        """创建一次校验主记录，返回 session_id"""
        try:
            min_limit = None
            max_limit = None
            if standard_value is not None and tolerance is not None:
                min_limit = round(standard_value * (1 - tolerance / 100), 1)
                max_limit = round(standard_value * (1 + tolerance / 100), 1)

            cursor = self.db.execute("""
                INSERT INTO calibration_sessions
                    (wrench_id, operator_id, test_round,
                     standard_value, tolerance, min_limit, max_limit)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (wrench_id, operator_id, test_round,
                  standard_value, tolerance, min_limit, max_limit))
            self.db.commit()
            session_id = cursor.lastrowid
            self._log.info("校验记录已创建: session_id=%d, wrench=%s",
                           session_id, wrench_id)
            return session_id
        except Exception as e:
            self._log.exception("创建校验记录失败: %s", e)
            return None

    def add_peak(self, session_id: int, seq: int,
                 peak_value: float = None, result: str = None,
                 screenshot: str = None) -> bool:
        """添加一次峰值记录"""
        try:
            self.db.execute("""
                INSERT INTO calibration_peaks
                    (session_id, seq, peak_value, result, screenshot)
                VALUES (?, ?, ?, ?, ?)
            """, (session_id, seq, peak_value, result, screenshot))
            self.db.commit()
            return True
        except Exception as e:
            self._log.exception("添加峰值记录失败: %s", e)
            return False

    def update_session_result(self, session_id: int, final_result: str,
                               fail_count: int) -> bool:
        """更新校验主记录的判定结果"""
        try:
            self.db.execute("""
                UPDATE calibration_sessions
                SET final_result = ?, fail_count = ?
                WHERE id = ?
            """, (final_result, fail_count, session_id))
            self.db.commit()
            return True
        except Exception as e:
            self._log.exception("更新校验结果失败: %s", e)
            return False

    def get_session(self, session_id: int) -> Optional[dict]:
        """查询单个校验记录"""
        cursor = self.db.execute("""
            SELECT cs.*, o.name as operator_name
            FROM calibration_sessions cs
            LEFT JOIN operators o ON cs.operator_id = o.operator_id
            WHERE cs.id = ?
        """, (session_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        columns = [desc[0] for desc in cursor.description]
        return dict(zip(columns, row))

    def get_peaks(self, session_id: int) -> list[dict]:
        """查询某次校验的所有峰值记录"""
        cursor = self.db.execute("""
            SELECT * FROM calibration_peaks
            WHERE session_id = ?
            ORDER BY seq
        """, (session_id,))
        columns = [desc[0] for desc in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    def get_history(self, start_date: str = None, end_date: str = None,
                    wrench_id: str = None, operator_id: str = None,
                    limit: int = 100) -> list[dict]:
        """查询校验历史

        Args:
            start_date: 起始日期 "YYYY-MM-DD"
            end_date: 结束日期 "YYYY-MM-DD"
            wrench_id: 扳手 ID 筛选
            operator_id: 操作员筛选
            limit: 最大返回条数
        """
        sql = """
            SELECT cs.*, o.name as operator_name,
                   GROUP_CONCAT(cp.peak_value, ',') as peaks
            FROM calibration_sessions cs
            LEFT JOIN operators o ON cs.operator_id = o.operator_id
            LEFT JOIN calibration_peaks cp ON cs.id = cp.session_id
            WHERE 1=1
        """
        params = []

        if start_date:
            sql += " AND cs.created_at >= ?"
            params.append(start_date)
        if end_date:
            sql += " AND cs.created_at <= ?"
            params.append(end_date + " 23:59:59")
        if wrench_id:
            sql += " AND cs.wrench_id = ?"
            params.append(wrench_id)
        if operator_id:
            sql += " AND cs.operator_id = ?"
            params.append(operator_id)

        sql += " GROUP BY cs.id ORDER BY cs.created_at DESC LIMIT ?"
        params.append(limit)

        cursor = self.db.execute(sql, tuple(params))
        columns = [desc[0] for desc in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    def get_operator(self, operator_id: str) -> Optional[dict]:
        """查询操作员"""
        cursor = self.db.execute(
            "SELECT * FROM operators WHERE operator_id = ?",
            (operator_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        columns = [desc[0] for desc in cursor.description]
        return dict(zip(columns, row))

    def upsert_operator(self, operator_id: str, name: str) -> bool:
        """新增/更新操作员"""
        try:
            self.db.execute("""
                INSERT INTO operators (operator_id, name)
                VALUES (?, ?)
                ON CONFLICT(operator_id) DO UPDATE SET name = excluded.name
            """, (operator_id, name))
            self.db.commit()
            return True
        except Exception as e:
            self._log.exception("操作员保存失败: %s", e)
            return False

    def get_all_operators(self) -> list[dict]:
        """获取所有操作员"""
        cursor = self.db.execute(
            "SELECT * FROM operators ORDER BY operator_id"
        )
        columns = [desc[0] for desc in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]
