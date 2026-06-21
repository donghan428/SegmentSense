"""软件峰值捕获算法 — 不依赖硬件峰值保持功能

状态机: IDLE → RISING → PEAK_CONFIRM → DECLINING → LOCKED → IDLE
"""

from collections import deque
import time
from enum import Enum
from dataclasses import dataclass
from typing import Optional
from utils.logger import get_logger


class DetectorState(Enum):
    IDLE = "IDLE"
    RISING = "RISING"
    PEAK_CONFIRM = "PEAK_CONFIRM"
    DECLINING = "DECLINING"
    LOCKED = "LOCKED"


@dataclass
class DetectionResult:
    """峰值检测结果"""
    peak: float = 0.0          # 锁定峰值
    locked: bool = False       # 是否已锁定
    timestamp: float = 0.0     # 锁定时间戳
    state: DetectorState = DetectorState.IDLE
    current_value: float = 0.0  # 当前扭矩值


class PeakDetector:
    """峰值捕获算法

    算法逻辑：
    1. 实时识别当前帧扭矩值
    2. 维护历史值队列
    3. 上升检测：连续 N 帧递增 → 标记上升趋势
    4. 峰值候选：出现下降趋势 → 取最近窗口内的最大值
    5. 确认下降：连续 M 帧低于峰值的 98% → 锁定峰值
    6. 超时保护：超过 T 秒未下降 → 强制锁定
    7. 抗干扰：过滤低于最小有效扭矩的假性峰值
    """

    def __init__(self, config: dict = None):
        self._log = get_logger("PeakDetector")

        if config is None:
            from config.config_manager import ConfigManager
            cfg = ConfigManager().get_all()
            config = cfg.get("peak_detection", {})

        self.history_size = config.get("history_size", 15)
        self.min_valid_torque = config.get("min_valid_torque", 5.0)
        self.rise_frames = config.get("rise_frames", 3)
        self.noise_threshold = config.get("noise_threshold", 0.2)
        self.decline_ratio = config.get("decline_ratio", 0.98)
        self.decline_confirm_frames = config.get("decline_confirm_frames", 2)
        self.timeout = config.get("timeout", 20.0)
        self.lock_cooldown = config.get("lock_cooldown", 1.0)
        self.fast_decline_threshold = config.get("fast_decline_threshold", 5.0)

        # 运行时状态
        self.history = deque(maxlen=self.history_size)
        self.state = DetectorState.IDLE
        self.rise_count = 0
        self.decline_count = 0
        self.peak_candidate = 0.0
        self.lock_until = 0.0
        self.last_valid_torque = 0.0
        self.rise_start_time = 0.0
        self.consecutive_failures = 0
        self.raw_peak = 0.0  # 锁定前的原始峰值（未过滤）

    def reset(self):
        """重置检测器状态（新一次测试前调用）"""
        self.history.clear()
        self.state = DetectorState.IDLE
        self.rise_count = 0
        self.decline_count = 0
        self.peak_candidate = 0.0
        self.lock_until = 0.0
        self.last_valid_torque = 0.0
        self.rise_start_time = 0.0
        self.consecutive_failures = 0
        self.raw_peak = 0.0
        self._log.debug("峰值检测器已重置")

    def feed(self, torque: Optional[float], timestamp: float) -> DetectionResult:
        """输入当前帧扭矩值，运行峰值检测

        Args:
            torque: 当前帧扭矩值（None=识别失败）
            timestamp: 当前时间戳

        Returns:
            DetectionResult
        """
        # === 处理识别失败 ===
        if torque is None:
            self.consecutive_failures += 1
            if self.consecutive_failures > 10:
                self._log.warning("连续 %d 帧识别失败", self.consecutive_failures)
            # 用上一帧有效值填充
            torque = self.last_valid_torque
        else:
            self.consecutive_failures = 0
            self.last_valid_torque = torque

        # === 去锁检查 ===
        if self.state == DetectorState.LOCKED:
            if timestamp - self.lock_until < self.lock_cooldown:
                return DetectionResult(
                    peak=self.peak_candidate, locked=True,
                    timestamp=self.lock_until, state=self.state,
                    current_value=torque,
                )
            else:
                # 冷却结束，回到 IDLE
                self.state = DetectorState.IDLE
                self.peak_candidate = 0.0
                self.rise_count = 0
                self.decline_count = 0

        # === 过滤无效值 ===
        if torque < self.min_valid_torque:
            if self.state in (DetectorState.RISING, DetectorState.PEAK_CONFIRM):
                pass  # 可能正在下降，继续检测
            else:
                self.history.append(torque)
                return DetectionResult(
                    peak=0.0, locked=False,
                    timestamp=timestamp, state=self.state,
                    current_value=torque,
                )

        self.history.append(torque)

        # === 状态机 ===
        if self.state == DetectorState.IDLE:
            if self._is_rising():
                self.rise_count = 1
                self.rise_start_time = timestamp
                self.peak_candidate = torque
                self.state = DetectorState.RISING
                self._log.debug("↑ 上升趋势开始: %.1f N·m", torque)

        elif self.state == DetectorState.RISING:
            self.peak_candidate = max(self.peak_candidate, torque)

            if self._is_rising():
                self.rise_count += 1
            elif self._is_falling(torque):
                # 出现下降 → 进入候选确认
                self.state = DetectorState.PEAK_CONFIRM
                self.decline_count = 1
                self._log.debug("  → 峰值候选: %.1f N·m", self.peak_candidate)
            else:
                # 平顶或波动
                if torque >= self.peak_candidate * 0.99:
                    # 在峰值附近平顶，可能是峰值保持
                    pass
                else:
                    self.rise_count = 0

        elif self.state == DetectorState.PEAK_CONFIRM:
            # 取最近 10 帧的最大值
            recent = list(self.history)[-10:]
            self.peak_candidate = max(recent)

            # 快速下降检测：单帧降幅超过阈值
            if len(self.history) >= 2:
                drop = list(self.history)[-2] - torque
                if drop > self.fast_decline_threshold:
                    self._log.debug("⚡ 快速下降检测: %.1f N·m", drop)
                    return self._lock_peak(timestamp)

            if self._is_falling(torque):
                self.decline_count += 1
                if self.decline_count >= self.decline_confirm_frames:
                    state = self.state
                    result = self._lock_peak(timestamp)
                    self.state = DetectorState.DECLINING
                    return result
            elif self._is_rising():
                # 重新上升 → 回到上升状态
                self.state = DetectorState.RISING
                self.decline_count = 0
                self.rise_count = 1
                self._log.debug("↻ 重新上升: %.1f N·m", torque)
            else:
                # 平顶：保持确认状态
                pass

        elif self.state == DetectorState.DECLINING:
            # 已经锁定，等待下一帧
            pass

        # === 超时检测 ===
        if self.state in (DetectorState.RISING, DetectorState.PEAK_CONFIRM):
            if self.rise_start_time > 0:
                elapsed = timestamp - self.rise_start_time
                if elapsed > self.timeout:
                    self._log.warning("⏰ 超时 %d 秒，强制锁定", self.timeout)
                    self.peak_candidate = max(list(self.history))
                    return self._lock_peak(timestamp)

        return DetectionResult(
            peak=self.peak_candidate, locked=False,
            timestamp=timestamp, state=self.state,
            current_value=torque,
        )

    def _is_rising(self) -> bool:
        """检查是否在上升趋势（连续 N 帧递增，相对阈值适应不同量程）"""
        if len(self.history) < 3:
            return False
        recent = list(self.history)[-3:]
        base = max(abs(recent[0]), 0.1)
        threshold = max(self.noise_threshold, base * 0.02)
        return (recent[2] - recent[1] > threshold and
                recent[1] - recent[0] > threshold)

    def _is_falling(self, current: float) -> bool:
        """检查是否在下降（当前值 < 峰值的阈值）"""
        return current < (self.peak_candidate * self.decline_ratio)

    def _lock_peak(self, timestamp: float) -> DetectionResult:
        """锁定峰值"""
        self.state = DetectorState.LOCKED
        self.lock_until = timestamp
        self.raw_peak = self.peak_candidate
        self._log.info("🔒 峰值锁定: %.1f N·m", self.peak_candidate)
        return DetectionResult(
            peak=self.peak_candidate, locked=True,
            timestamp=timestamp, state=self.state,
            current_value=self.last_valid_torque,
        )
