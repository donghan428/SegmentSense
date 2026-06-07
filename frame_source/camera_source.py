"""USB/笔记本内置摄像头帧源 — MSMF 优先 + 自动降级 + OpenCV 警告抑制

关键修复:
1. MSMF 优先 (笔记本内置摄像头通常使用 Media Foundation 而非 DShow)
2. 降级策略: 1280×720 → 640×480 → 320×240 (Windows 摄像头常见限制)
3. 自动忽略 obsensor 错误 (Intel RealSense 无关模块)
4. probe_all_cameras 静默探测时不打印 OpenCV 警告到 stderr
"""

import os
import sys
import cv2
import numpy as np
from contextlib import contextmanager
from .base import FrameSource
from utils.logger import get_logger


# OpenCV 后端枚举值 (Windows)
# cv2.CAP_ANY=0, cv2.CAP_DSHOW=700, cv2.CAP_MSMF=1400, cv2.CAP_FFMPEG=1900
_BACKENDS = [
    ("MSMF",   1400),
    ("ANY",    0),
    ("DSHOW",  700),
]

_RESOLUTIONS = [(1280, 720), (640, 480), (320, 240)]


@contextmanager
def _silent_opencv():
    """临时屏蔽 OpenCV 的 stderr 日志输出（如 DShow 警告、obsensor 错误）"""
    devnull = os.devnull
    try:
        err_fd = os.dup(2)
        null_fd = os.open(devnull, os.O_WRONLY)
        os.dup2(null_fd, 2)
        os.close(null_fd)
        yield
        os.dup2(err_fd, 2)
        os.close(err_fd)
    except Exception:
        yield


def probe_all_cameras(max_id: int = 8) -> list[dict]:
    """暴力探测 摄像头ID(0~max_id) × 所有后端 × 所有分辨率

    静默执行（不输出 OpenCV 警告到 stderr）。
    返回按 后端优先级 × 分辨率降序 排列的可用组合列表。
    """
    results = []
    with _silent_opencv():
        for dev_id in range(max_id + 1):
            for bname, bval in _BACKENDS:
                for w, h in _RESOLUTIONS:
                    try:
                        cap = cv2.VideoCapture(dev_id) if bval == 0 else cv2.VideoCapture(dev_id, bval)
                        if cap is None or not cap.isOpened():
                            continue
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                        for _ in range(6):
                            ret, frame = cap.read()
                            if ret and frame is not None and frame.size > 0:
                                aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                                ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                                results.append({
                                    "device_id": dev_id,
                                    "backend": bname,
                                    "width": max(aw, w),
                                    "height": max(ah, h),
                                })
                                break
                        cap.release()
                    except Exception:
                        continue

    # 排序: MSMF > ANY > DShow, 高分辨率优先
    priority = {b[0]: i for i, b in enumerate(_BACKENDS)}
    results.sort(key=lambda r: (priority.get(r["backend"], 99), -r["width"]))
    # 去重 (相同 device_id + backend 只保留一个最高分辨率)
    seen = set()
    unique = []
    for r in results:
        key = (r["device_id"], r["backend"])
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


class CameraSource(FrameSource):
    """摄像头帧源

    打开策略（按优先级）:
      1. MSMF 后端 + 目标分辨率
      2. MSMF 后端 + 640×480 (降级)
      3. ANY 后端 + 降级
      4. 暴力探测所有组合
    """

    def __init__(self, device_id: int = 0, width: int = 1280,
                 height: int = 720, fps: int = 30, exposure: int = -5):
        self.device_id = device_id
        self.target_width = width
        self.target_height = height
        self.target_fps = fps
        self.exposure = exposure
        self._cap = None
        self._backend_name = "Unknown"
        self._actual_w = 0
        self._actual_h = 0
        self._log = get_logger("CameraSource")

    def open(self) -> bool:
        log = self._log
        log.info("打开摄像头 dev=%d, target=%dx%d",
                 self.device_id, self.target_width, self.target_height)

        # ---- Phase 1: 依次尝试后端 × 分辨率降级 ----
        for bname, bval in _BACKENDS:
            for w, h in _RESOLUTIONS:
                # 如果目标分辨率 <= 当前等级, 用目标; 否则用降级
                tw = min(w, self.target_width) if self.target_width else w
                th = min(h, self.target_height) if self.target_height else h
                if self._try_open(self.device_id, bname, bval, tw, th):
                    return True

        # ---- Phase 2: 暴力探测 ----
        log.warning("指定设备 %d 失败，全面探测...", self.device_id)
        available = probe_all_cameras(8)
        log.info("探测到 %d 个可用组合", len(available))

        for cam in available:
            if self._try_open(cam["device_id"], cam["backend"],
                              [b[1] for b in _BACKENDS if b[0] == cam["backend"]][0],
                              cam["width"], cam["height"]):
                self.device_id = cam["device_id"]
                log.info("✓ 切换到摄像头 ID=%d backend=%s %dx%d",
                         self.device_id, self._backend_name,
                         self._actual_w, self._actual_h)
                return True

        log.error("所有摄像头尝试均失败")
        return False

    def _try_open(self, dev_id: int, bname: str, bval: int,
                  width: int, height: int) -> bool:
        """尝试用指定参数打开摄像头并验证可读帧"""
        try:
            with _silent_opencv():
                cap = cv2.VideoCapture(dev_id) if bval == 0 else cv2.VideoCapture(dev_id, bval)

            if cap is None or not cap.isOpened():
                return False

            # 设置分辨率 — 先设高，读回实际值，若差距过大则降级
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if self.target_fps > 0:
                cap.set(cv2.CAP_PROP_FPS, self.target_fps)

            # 检查实际分辨率是否与请求值匹配
            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            # 允许 20% 偏差，超过则认为该分辨率不受支持，跳过
            if (abs(actual_w - width) / max(width, 1) > 0.2 or
                abs(actual_h - height) / max(height, 1) > 0.2):
                self._log.debug("[%s] dev=%d: 请求 %dx%d, 实际 %dx%d → 跳过",
                                bname, dev_id, width, height, actual_w, actual_h)
                cap.release()
                return False

            # 曝光(非关键)
            if self.exposure != 0:
                try:
                    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                    cap.set(cv2.CAP_PROP_EXPOSURE, self.exposure)
                except Exception:
                    pass

            # 验证帧 (最多 5 次)
            for _ in range(5):
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    self._cap = cap
                    self._backend_name = bname
                    self._actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    self._actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    afps = cap.get(cv2.CAP_PROP_FPS)
                    self._log.info("✓ 摄像头: dev=%d %s %dx%d @%.0ffps",
                                   dev_id, bname, self._actual_w, self._actual_h, afps)
                    return True

            cap.release()
            return False

        except Exception as e:
            self._log.debug("[%s] dev=%d 失败: %s", bname, dev_id, e)
            return False

    def read(self) -> tuple:
        if self._cap is None:
            return False, None
        try:
            ret, frame = self._cap.read()
            if ret:
                return True, frame
        except Exception:
            pass
        return False, None

    def release(self):
        if self._cap:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    @property
    def fps(self) -> float:
        if self._cap:
            return self._cap.get(cv2.CAP_PROP_FPS) or self.target_fps
        return self.target_fps

    @property
    def frame_count(self) -> int:
        return 0

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def frame_size(self) -> tuple:
        if self._cap:
            return (self._actual_w, self._actual_h)
        return (self.target_width, self.target_height)

    @property
    def backend_name(self) -> str:
        return self._backend_name
