"""截图管理 — 峰值锁定时的画面保存"""

import cv2
import numpy as np
import os
import shutil
from pathlib import Path
from datetime import datetime
from typing import Optional
from utils.logger import get_logger


class ScreenshotManager:
    """峰值截图管理器"""

    def __init__(self, base_dir: str = "data/screenshots", enabled: bool = True,
                 min_disk_mb: int = 100):
        self.base_dir = Path(base_dir)
        self.enabled = enabled
        self.min_disk_mb = min_disk_mb
        self._log = get_logger("ScreenshotManager")
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save(self, wrench_id: str, seq: int, frame: Optional[np.ndarray]) -> Optional[str]:
        """保存当前帧到截图，返回相对路径

        Args:
            wrench_id: 扳手 ID
            seq: 第几次峰值
            frame: 原始帧（BGR）

        Returns:
            截图相对路径，失败或未启用返回 None
        """
        if not self.enabled or frame is None:
            return None

        if not self.check_disk_space():
            self._log.warning("磁盘空间不足，已禁用截图")
            self.enabled = False
            return None

        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            filename = f"{wrench_id}_{timestamp}_{seq}.png"
            filepath = self.base_dir / filename

            # 保存为 PNG（无损）
            cv2.imwrite(str(filepath), frame)

            relative_path = str(filepath)
            self._log.debug("截图已保存: %s", relative_path)
            return relative_path
        except Exception as e:
            self._log.exception("截图保存失败: %s", e)
            return None

    def check_disk_space(self) -> bool:
        """检查磁盘空间是否充足"""
        try:
            stat = shutil.disk_usage(self.base_dir)
            free_mb = stat.free / (1024 * 1024)
            return free_mb >= self.min_disk_mb
        except Exception:
            return True

    def clean_old(self, days: int = 30):
        """清理超过指定天数的截图"""
        try:
            now = datetime.now().timestamp()
            for f in self.base_dir.iterdir():
                if f.is_file() and f.suffix.lower() in (".png", ".jpg"):
                    file_age = (now - f.stat().st_mtime) / 86400
                    if file_age > days:
                        f.unlink()
                        self._log.debug("已清理过期截图: %s", f.name)
        except Exception as e:
            self._log.exception("清理截图失败: %s", e)
