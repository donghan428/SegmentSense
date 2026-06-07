"""日志系统 - RotatingFileHandler + StreamHandler"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


_loggers = {}


def setup_logging(log_dir: str = "logs", level: str = "DEBUG") -> logging.Logger:
    """初始化根日志系统"""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("SegmentSense")
    logger.setLevel(getattr(logging, level.upper(), logging.DEBUG))

    # 避免重复添加 handler
    if logger.handlers:
        return logger

    # 文件日志（轮转：每文件 5MB，保留 3 个备份）
    file_handler = RotatingFileHandler(
        log_dir / "segmentsense.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)

    # 控制台日志
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # 格式：时间 [线程名] 级别 模块:行号 消息
    formatter = logging.Formatter(
        "%(asctime)s [%(threadName)s] %(levelname)s "
        "%(name)s(%(filename)s:%(lineno)d): %(message)s"
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def get_logger(name: str = None) -> logging.Logger:
    """获取子模块 logger"""
    if name not in _loggers:
        _loggers[name] = logging.getLogger(
            f"SegmentSense.{name}" if name else "SegmentSense"
        )
    return _loggers[name]
