"""扳手信息库 — 查询/新增/更新扳手数据"""

from typing import Optional
from utils.logger import get_logger
from .database import Database


class WrenchDB:
    """扳手信息库操作"""

    def __init__(self, db: Database):
        self.db = db
        self._log = get_logger("WrenchDB")

    def get(self, wrench_id: str) -> Optional[dict]:
        """按 ID 查询扳手信息"""
        cursor = self.db.execute(
            "SELECT * FROM wrenches WHERE wrench_id = ?",
            (wrench_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        columns = [desc[0] for desc in cursor.description]
        return dict(zip(columns, row))

    def get_all(self) -> list[dict]:
        """获取所有扳手"""
        cursor = self.db.execute("SELECT * FROM wrenches ORDER BY wrench_id")
        columns = [desc[0] for desc in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    def upsert(self, wrench_id: str, standard_value: float, tolerance: float,
               model: str = None, min_torque: float = None,
               max_torque: float = None, notes: str = None) -> bool:
        """新增或更新扳手信息"""
        try:
            self.db.execute("""
                INSERT INTO wrenches (wrench_id, standard_value, tolerance,
                                      model, min_torque, max_torque, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(wrench_id) DO UPDATE SET
                    standard_value = excluded.standard_value,
                    tolerance = excluded.tolerance,
                    model = excluded.model,
                    min_torque = excluded.min_torque,
                    max_torque = excluded.max_torque,
                    notes = excluded.notes,
                    updated_at = CURRENT_TIMESTAMP
            """, (wrench_id, standard_value, tolerance,
                  model, min_torque, max_torque, notes))
            self.db.commit()
            return True
        except Exception as e:
            self._log.exception("扳手信息保存失败: %s", e)
            return False

    def delete(self, wrench_id: str) -> bool:
        """删除扳手信息"""
        try:
            self.db.execute("DELETE FROM wrenches WHERE wrench_id = ?",
                            (wrench_id,))
            self.db.commit()
            return True
        except Exception as e:
            self._log.exception("删除扳手信息失败: %s", e)
            return False

    def search(self, keyword: str) -> list[dict]:
        """搜索扳手（按 ID 或型号模糊匹配）"""
        cursor = self.db.execute("""
            SELECT * FROM wrenches
            WHERE wrench_id LIKE ? OR model LIKE ?
            ORDER BY wrench_id
        """, (f"%{keyword}%", f"%{keyword}%"))
        columns = [desc[0] for desc in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]
