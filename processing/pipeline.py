"""图像处理流水线 V2 — 集成自动ROI跟踪、增强、识别

处理流程:
  帧输入 → 自动 ROI 检测/跟踪 → 红色增强 → 抗频闪 →
  7段码识别 V2 → 峰值检测(升-降沿) → 结果
"""

import cv2
import numpy as np
from typing import Optional
from dataclasses import dataclass
from collections import deque
from utils.logger import get_logger

from .red_enhance import RedEnhancer
from .anti_flicker import AntiFlicker
from .seven_segment import SevenSegmentDecoder


@dataclass
class RecognitionResult:
    torque: Optional[float]
    confidence: float
    method: str
    raw_text: str


class ImagePipeline:
    """图像处理流水线 V2

    功能:
    - 自动 ROI 跟踪 (每帧检测，定时全局重搜索)
    - 红色增强 (HSV 红色掩膜 + CLAHE)
    - 抗频闪 (多帧最大值合成)
    - 7 段码识别 V2 (多策略二值化 + 模糊匹配 + 时序投票)
    - 峰值检测 (升-降沿触发)
    """

    # 峰值检测状态
    STATE_WAITING = 0       # 等待开始
    STATE_RISING = 1        # 数值上升中
    STATE_PEAKED = 2        # 已捕获峰值，等待确认

    def __init__(self, config: dict = None):
        self._log = get_logger("ImagePipeline")

        if config is None:
            from config.config_manager import ConfigManager
            config = ConfigManager().get_all()

        ocr_cfg = config.get("ocr", {})
        peak_cfg = config.get("peak_detection", {})

        self.enhancer = RedEnhancer(
            hsv_lower1=ocr_cfg.get("red_hsv_lower1", [0, 50, 50]),
            hsv_upper1=ocr_cfg.get("red_hsv_upper1", [10, 255, 255]),
            hsv_lower2=ocr_cfg.get("red_hsv_lower2", [170, 50, 50]),
            hsv_upper2=ocr_cfg.get("red_hsv_upper2", [180, 255, 255]),
        )

        self.anti_flicker = AntiFlicker(
            buffer_size=ocr_cfg.get("antiflicker_frames", 4)
        )

        self.seven_segment = SevenSegmentDecoder(
            segment_threshold=ocr_cfg.get("segment_threshold", 0.30),
            temporal_buffer=5,
        )

        # 导入 ROIFinder (为了性能，lazy import)
        from .roi_finder import ROIFinder
        self.roi_finder = ROIFinder()
        
        # 固定 ROI（一旦设置，process_frame 直接使用，不再调用 roi_finder.find）
        self._fixed_roi = None

        # ---------- 峰值检测状态 ----------
        self._peak_state = self.STATE_WAITING
        self._values = deque(maxlen=30)          # 数值历史 (升序时间轴)
        self._peak_candidate = 0.0               # 当前峰值候选
        self._locked_peak = None                 # 最终锁定的峰值
        self._locked_ts = None                   # 锁定时间戳
        self._lock_cooldown = 1.0                # 锁定后冷却期(秒)
        self._max_rise_frames = 30               # 最长上升帧数
        self._rise_count = 0
        self._min_valid_torque = peak_cfg.get("min_valid_torque", 5.0)
        self._decline_threshold = peak_cfg.get("decline_ratio", 0.97)  # 下降比例触发

        # 识别统计
        self._consecutive_failures = 0

    # ============================================================
    # 主入口
    # ============================================================
    def process_frame(self, frame: np.ndarray,
                      timestamp: float = 0.0) -> tuple:
        """处理单帧

        Args:
            frame: BGR 原始帧
            timestamp: 当前时间戳

        Returns:
            (RecognitionResult, 峰值事件dict 或 None)
            峰值事件: {"type": "rising"/"peak_locked"/"reset",
                       "value": float, "timestamp": float}
        """
        if frame is None or frame.size == 0:
            return RecognitionResult(None, 0.0, "none", ""), None

        # ---- 1. 获取 ROI（优先使用固定ROI，否则自动检测） ----
        if self._fixed_roi is not None:
            roi = self._fixed_roi
        else:
            roi = self.roi_finder.find(frame)
        if roi is None:
            return RecognitionResult(None, 0.0, "none", ""), None

        x, y, w, h = roi
        roi_frame = frame[y:y + h, x:x + w]
        if roi_frame.size == 0:
            return RecognitionResult(None, 0.0, "none", ""), None

        # ---- 2. 红色增强 ----
        enhanced_gray = self.enhancer.process(roi_frame)

        # ---- 3. 抗频闪 ----
        fused = self.anti_flicker.process(enhanced_gray)

        # ---- 4. 自动校准 ----
        self.seven_segment.calibrate(fused)

        # ---- 5. 识别 ----
        decode = self.seven_segment.decode(fused)

        if decode.value is not None:
            self._consecutive_failures = 0
            result = RecognitionResult(
                decode.value, decode.confidence,
                "seven_segment", decode.raw_text)

            # ---- 6. 峰值检测 ----
            event = self._peak_detect(decode.value, timestamp)
            return result, event
        else:
            self._consecutive_failures += 1
            return RecognitionResult(None, 0.0, "seven_segment", ""), None

    # ============================================================
    # 峰值检测 (升-降沿)
    # ============================================================
    def _peak_detect(self, value: float, timestamp: float) -> Optional[dict]:
        """升-降沿峰值检测

        算法:
        - STATE_WAITING: 值 > min_valid 后进入 RISING
        - STATE_RISING:  跟踪最大值, 值下降 > 阈值 或 超时后锁定
        - 锁定后产生 peak_locked 事件
        """
        self._values.append((value, timestamp))

        # 事件返回值
        event = None

        if self._peak_state == self.STATE_WAITING:
            # 等待扭矩上升到有效值
            if value >= self._min_valid_torque:
                self._peak_state = self.STATE_RISING
                self._peak_candidate = value
                self._rise_count = 0
                event = {"type": "rising", "value": value,
                         "timestamp": timestamp}

        elif self._peak_state == self.STATE_RISING:
            self._rise_count += 1

            # 更新峰值候选
            if value > self._peak_candidate:
                self._peak_candidate = value
                self._rise_count = 0  # 重置上升计时

            # 检查下降条件:
            # 条件1: 当前值比峰值下降超过阈值
            # 条件2: 上升超时 (即使没下降也强制锁定)
            declined = (self._peak_candidate > self._min_valid_torque and
                        value < self._peak_candidate * self._decline_threshold)
            timeout = self._rise_count > self._max_rise_frames

            if (declined or timeout) and self._peak_candidate >= self._min_valid_torque:
                # 锁定峰值!
                self._peak_state = self.STATE_PEAKED
                self._locked_peak = self._peak_candidate
                self._locked_ts = timestamp
                event = {"type": "peak_locked",
                         "value": self._peak_candidate,
                         "timestamp": timestamp}

        # 如果已锁定, 返回峰值但不改变状态(由外部调用 reset_peak 重置)
        elif self._peak_state == self.STATE_PEAKED:
            pass  # 等待外部重置

        return event

    # ============================================================
    # 公共接口
    # ============================================================
    def auto_find_roi(self, frame: np.ndarray) -> Optional[tuple]:
        """强制全局搜索 ROI"""
        return self.roi_finder.find(frame, force_global=True)

    def get_roi(self) -> Optional[tuple]:
        return self.roi_finder.get_roi()

    def set_roi(self, roi: tuple):
        """设置固定 ROI（process_frame 直接使用，不再自动检测）"""
        self._fixed_roi = roi

    def is_roi_ready(self) -> bool:
        return self._fixed_roi is not None or self.roi_finder.get_roi() is not None
    
    def clear_fixed_roi(self):
        """清除固定 ROI，恢复自动检测"""
        self._fixed_roi = None

    def reset_peak(self):
        """重置峰值检测状态 (在每次峰值锁定后调用)"""
        self._peak_state = self.STATE_WAITING
        self._peak_candidate = 0.0
        self._locked_peak = None
        self._locked_ts = None
        self._rise_count = 0
        self._values.clear()

    def get_peak_state(self) -> int:
        return self._peak_state

    def get_peak_candidate(self) -> float:
        return self._peak_candidate

    def get_locked_peak(self) -> Optional[float]:
        return self._locked_peak

    def get_consecutive_failures(self) -> int:
        return self._consecutive_failures

    def reset_anti_flicker(self):
        self.anti_flicker.reset()

    def reset_all(self):
        """完全重置 (新测试)"""
        self.reset_peak()
        self.reset_anti_flicker()
        self.roi_finder.reset()
        self.seven_segment.reset_temporal()
        self._consecutive_failures = 0
