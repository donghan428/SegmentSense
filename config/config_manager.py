"""配置管理器 — 加载/保存 YAML 配置"""

import os
import yaml
from pathlib import Path
from typing import Any

# 默认配置（与 config.yaml 一致）
DEFAULT_CONFIG = {
    "frame_source": {
        "type": "video",
        "video_path": "data/test_calibration.mp4",
        "video_loop": True,
        "camera": {
            "device_id": 0,
            "width": 1280,
            "height": 720,
            "fps": 30,
            "manual_exposure": -5,
        },
    },
    "roi": {
        "mode": "manual",
        "manual_rect": [200, 150, 400, 120],
        "auto_retry_interval": 2.0,
        "display_overlay": True,
    },
    "ocr": {
        "method": "dual",
        "red_hsv_lower1": [0, 50, 50],
        "red_hsv_upper1": [10, 255, 255],
        "red_hsv_lower2": [170, 50, 50],
        "red_hsv_upper2": [180, 255, 255],
        "antiflicker_frames": 4,
        "format_regex": "^\\d+\\.?\\d*$",
        "binary_threshold": 0,
        "segment_threshold": 0.3,
    },
    "peak_detection": {
        "history_size": 15,
        "min_valid_torque": 5.0,
        "rise_frames": 3,
        "noise_threshold": 0.2,
        "decline_ratio": 0.98,
        "decline_confirm_frames": 2,
        "timeout": 20.0,
        "lock_cooldown": 1.0,
        "fast_decline_threshold": 5.0,
    },
    "calibration": {
        "test_count": 5,
        "fail_threshold": 2,
        "tolerance_relax_count": 1,
    },
    "audio": {
        "enabled": True,
        "volume": 80,
        "rate": 0,
    },
    "save": {
        "screenshots": True,
        "screenshot_dir": "data/screenshots",
        "database_path": "data/database.db",
        "log_dir": "logs",
        "log_level": "DEBUG",
    },
}


class ConfigManager:
    """配置管理器（单例模式）"""

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config_path: str = None):
        if hasattr(self, "_initialized") and self._initialized:
            return
        self._initialized = True

        # 查找配置文件
        if config_path is None:
            # 从项目根目录查找
            search_paths = [
                Path.cwd() / "config.yaml",
                Path(__file__).parent.parent / "config.yaml",
            ]
            for p in search_paths:
                if p.exists():
                    config_path = str(p)
                    break

        self.config_path = config_path or "config.yaml"
        self._config = None
        self.load()

    def load(self):
        """加载配置文件，失败则使用默认配置"""
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    loaded = yaml.safe_load(f)
                    self._config = self._merge(DEFAULT_CONFIG, loaded or {})
                return
            except Exception:
                pass
        self._config = dict(DEFAULT_CONFIG)

    def save(self):
        """保存当前配置到文件"""
        with open(self.config_path, "w", encoding="utf-8") as f:
            yaml.dump(self._config, f, allow_unicode=True, default_flow_style=False)

    def get(self, *keys: str, default: Any = None) -> Any:
        """按路径获取配置值，如 cfg.get('ocr', 'method')"""
        val = self._config
        for k in keys:
            if isinstance(val, dict):
                val = val.get(k)
                if val is None:
                    return default
            else:
                return default
        return val if val is not None else default

    def set(self, value: Any, *keys: str):
        """按路径设置配置值"""
        d = self._config
        for k in keys[:-1]:
            if k not in d:
                d[k] = {}
            d = d[k]
        d[keys[-1]] = value

    def get_all(self) -> dict:
        """获取完整配置字典"""
        return dict(self._config)

    @staticmethod
    def _merge(base: dict, override: dict) -> dict:
        """递归合并配置"""
        result = dict(base)
        for k, v in override.items():
            if k in result and isinstance(result[k], dict) and isinstance(v, dict):
                result[k] = ConfigManager._merge(result[k], v)
            else:
                result[k] = v
        return result
