"""图像处理流水线 — 串联增强、抗频闪、识别、双模融合"""

import cv2
import numpy as np
from typing import Optional
from dataclasses import dataclass
from utils.logger import get_logger

from .red_enhance import RedEnhancer
from .anti_flicker import AntiFlicker
from .seven_segment import SevenSegmentDecoder
from .template_matcher import TemplateMatcher


@dataclass
class RecognitionResult:
    """单帧识别结果"""
    torque: Optional[float]  # 扭矩值，识别失败为 None
    confidence: float        # 置信度
    method: str             # "seven_segment" / "template" / "dual"
    raw_text: str           # 原始文字


class ImagePipeline:
    """图像处理流水线

    串联:
    ROI裁剪 → 红色增强 → 抗频闪合成 → 二值化 →
    7段码解码(主路) → 模板匹配(辅路) → 双模融合
    """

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
            binary_threshold=ocr_cfg.get("binary_threshold", 0),
            segment_threshold=ocr_cfg.get("segment_threshold", 0.3),
        )

        self.template_matcher = TemplateMatcher()

        self.ocr_method = ocr_cfg.get("method", "dual")
        self.roi = None  # 当前 ROI 坐标

    def set_roi(self, roi: tuple):
        """设置 ROI 区域 (x, y, w, h)"""
        self.roi = roi

    def process_frame(self, frame: np.ndarray,
                      apply_roi: bool = True) -> tuple:
        """处理单帧

        Args:
            frame: BGR 原始帧
            apply_roi: 是否裁剪 ROI

        Returns:
            (RecognitionResult, 处理后的灰度ROI图像)
        """
        if frame is None:
            return RecognitionResult(None, 0.0, "none", ""), None

        # 1. 裁剪 ROI
        if apply_roi and self.roi is not None:
            x, y, w, h = self.roi
            roi_frame = frame[y:y + h, x:x + w]
        else:
            roi_frame = frame

        if roi_frame.size == 0:
            return RecognitionResult(None, 0.0, "none", ""), None

        # 2. 红色增强
        enhanced_gray = self.enhancer.process(roi_frame)

        # 3. 抗频闪合成
        fused = self.anti_flicker.process(enhanced_gray)

        # 4. 识别
        result = self._decode(fused)

        return result, fused

    def _decode(self, gray: np.ndarray) -> RecognitionResult:
        """双模识别解码"""
        # 主路：7 段码解码
        seg_result = self.seven_segment.decode(gray)

        if self.ocr_method == "seven_segment":
            # 仅用主路
            if seg_result.value is not None:
                return RecognitionResult(
                    seg_result.value, seg_result.confidence,
                    "seven_segment", seg_result.raw_text
                )
            return RecognitionResult(None, 0.0, "seven_segment", "")

        # 辅路：模板匹配（当主路置信度低时启用）
        if self.ocr_method in ("template", "dual"):
            binary = self.seven_segment._binarize(gray) if not hasattr(
                self.seven_segment, '_binarize') else self.seven_segment._binarize(gray)
            if binary is not None:
                tmpl_value = self.template_matcher.match_number(binary)
            else:
                tmpl_value = None

        if self.ocr_method == "template":
            if tmpl_value is not None:
                return RecognitionResult(tmpl_value, 0.7, "template", str(tmpl_value))
            return RecognitionResult(None, 0.0, "template", "")

        # Dual 模式：融合
        if self.ocr_method == "dual":
            seg_ok = seg_result.value is not None
            tmpl_ok = tmpl_value is not None if self.ocr_method == "dual" else False

            # 如果两者都存在，取 7 段码结果（更精确）
            if seg_ok and seg_result.confidence >= 0.5:
                return RecognitionResult(
                    seg_result.value, seg_result.confidence,
                    "dual", seg_result.raw_text
                )

            # 只有模板匹配成功
            if tmpl_ok and not seg_ok:
                return RecognitionResult(tmpl_value, 0.6, "template", str(tmpl_value))

            # 两者都不成功
            return RecognitionResult(None, 0.0, "dual", "")

        return RecognitionResult(None, 0.0, "unknown", "")

    def reset_anti_flicker(self):
        """重置抗频闪缓存（切换测试时调用）"""
        self.anti_flicker.reset()
