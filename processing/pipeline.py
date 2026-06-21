"""图像处理流水线 V4 — 图像质量门控 + 形态学修复 + 格式校验

处理流程:
   帧输入 → 清晰度评估 → 红色增强 → 形态学修复 → 抗频闪 → 7段码识别 → 格式校验 → 结果

设计原则:
   - ROI 用颜色定位一次后锁定, 识别过程不做跟踪
   - 所有 CPU 算力用于识别, 不浪费在 ROI 跟踪上
   - process_frame 是纯识别路径, 无 ROI 搜索开销
   - 模糊帧跳过, 减少无效识别
"""

import re
import cv2
import numpy as np
from typing import Optional
from dataclasses import dataclass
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
    """图像处理流水线 V4 — 锁定ROI → 质量门控 → 形态学修复 → 格式校验"""

    def __init__(self, config: dict = None):
        self._log = get_logger("ImagePipeline")

        if config is None:
            from config.config_manager import ConfigManager
            config = ConfigManager().get_all()

        ocr_cfg = config.get("ocr", {})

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

        from .roi_finder import ROIFinder
        self.roi_finder = ROIFinder()

        # 固定 ROI
        self._fixed_roi = None

        self._consecutive_failures = 0

        # 清晰度阈值 (拉普拉斯方差)
        self._clarity_threshold = ocr_cfg.get("clarity_threshold", 50)

        # 预期输出格式: 两位整数 + 小数点 + 一位小数 (XX.X)
        self._expected_pattern = re.compile(r"^\d{2}\.\d$")

    # ============================================================
    # 主入口 — 纯识别路径
    # ============================================================
    def process_frame(self, frame: np.ndarray,
                      timestamp: float = 0.0) -> RecognitionResult:
        """处理单帧 — 质量门控 + 形态学修复 + 识别 + 格式校验

        Args:
            frame: BGR 原始帧
            timestamp: 当前时间戳

        Returns:
            RecognitionResult
        """
        if frame is None or frame.size == 0:
            return RecognitionResult(None, 0.0, "none", "")

        # 使用固定 ROI（必须在外部先设置）
        roi = self._fixed_roi
        if roi is None:
            return RecognitionResult(None, 0.0, "none", "")

        x, y, w, h = roi
        roi_frame = frame[y:y + h, x:x + w]
        if roi_frame.size == 0:
            return RecognitionResult(None, 0.0, "none", "")

        # 清晰度评估: 跳过模糊帧
        if not self._is_sharp(roi_frame):
            self._consecutive_failures += 1
            return RecognitionResult(None, 0.0, "blurry", "")

        # 红色增强
        enhanced_gray = self.enhancer.process(roi_frame)

        # 形态学修复: 去噪 + 补断点 + 分离粘连
        enhanced_gray = self._morphological_cleanup(enhanced_gray)

        # 抗频闪
        fused = self.anti_flicker.process(enhanced_gray)

        # 自动校准
        self.seven_segment.calibrate(fused)

        # 识别
        decode = self.seven_segment.decode(fused)

        if decode.value is None:
            self._consecutive_failures += 1
            return RecognitionResult(None, 0.0, "seven_segment", "")

        # 格式校验
        raw_text = decode.raw_text
        value_str = self._validate_format(decode)
        if value_str is None:
            self._log.debug("格式校验失败: raw=%s", raw_text)
            self._consecutive_failures += 1
            return RecognitionResult(None, 0.0, "format_error", raw_text)

        self._consecutive_failures = 0
        return RecognitionResult(
            float(value_str), decode.confidence,
            "seven_segment", raw_text)

    # ============================================================
    # 清晰度评估
    # ============================================================
    def _is_sharp(self, gray: np.ndarray) -> bool:
        """用拉普拉斯方差评估图像清晰度, 模糊帧跳过"""
        if gray is None or gray.size == 0:
            return False
        if len(gray.shape) == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        return laplacian_var >= self._clarity_threshold

    # ============================================================
    # 图像修复: 形态学去噪 + 补断点 + 分离小数点粘连 + 去光晕
    # ============================================================
    def _morphological_cleanup(self, gray: np.ndarray) -> np.ndarray:
        """完整形态学修复流程

        1. OTSU 二值化（前景=白色, 背景=黑色）
        2. 开运算去孤立噪点
        3. 闭运算补笔画内部断点
        4. 垂直开运算切断小数点与数字的粘连 (7.→7 .)
        5. 腐蚀缩小光晕膨胀的笔画
        6. 轮廓筛选去大块文字/按钮残留
        7. 恢复灰度信息
        """
        if gray is None or gray.size == 0:
            return gray

        _, binary = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY | cv2.THRESH_OTSU)

        # 取前景 (数字为亮色)
        if np.mean(binary > 0) > 0.5:
            fg = binary
        else:
            fg = 255 - binary

        h, w = fg.shape

        # 1. 开运算去孤立噪点
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel_open)

        # 2. 闭运算补笔画断点
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel_close)

        # 3. 垂直开运算: 切断小数点与数字的水平粘连 (7. → 7 + .)
        #    小数点通常在数字右下角, 用细高核断开横向连接
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel_v)

        # 4. 腐蚀去除红色光晕 (缩小笔画到正常宽度)
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        fg = cv2.erode(fg, kernel_erode, iterations=1)

        # 5. 膨胀恢复笔画 (但不回到光晕宽度)
        fg = cv2.dilate(fg, kernel_erode, iterations=1)

        # 6. 轮廓筛选: 面积/宽高比过滤噪点
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            fg, connectivity=8)

        mask = np.zeros_like(fg)
        for i in range(1, num_labels):
            x, y, cw, ch, area = stats[i]
            if area < max(h * w * 0.001, 15):
                continue
            if area > h * w * 0.8:
                continue
            if cw < 2 or ch < 4:
                continue
            if cw > w * 0.7 or ch > h * 0.95:
                continue
            aspect = cw / max(ch, 1)
            if aspect < 0.15 or aspect > 2.5:
                continue
            component = (labels == i).astype(np.uint8) * 255
            mask = cv2.bitwise_or(mask, component)

        # 7. 保留原始灰度信息
        result = cv2.bitwise_and(gray, gray, mask=mask)
        return result

    # ============================================================
    # 格式校验: 强制输出 XX.X 格式
    # ============================================================
    def _validate_format(self, decode) -> Optional[str]:
        """校验识别结果是否符合预期格式 (两位整数 + 小数点 + 一位小数)

        如果 digits 是 3 位, 尝试在中间插入小数点
        如果 digits 是 4 位, 尝试在倒数第二位前插入小数点
        如果都不匹配, 返回 None
        """
        digits = decode.digits
        if len(digits) < 2:
            return None

        # 构造候选数值字符串
        values = [str(d.value) if d.value >= 0 else "?" for d in digits]
        if "?" in values:
            return None

        raw = "".join(values)

        candidates = []
        if len(raw) == 3:
            # XX.X → 第 2 位后加小数点
            candidates.append(raw[:2] + "." + raw[2:])
        elif len(raw) == 4:
            # X.XX 或 XX.X
            candidates.append(raw[:1] + "." + raw[1:])
            candidates.append(raw[:2] + "." + raw[2:])
        else:
            candidates.append(raw)

        for c in candidates:
            if self._expected_pattern.match(c):
                return c

        # 最后尝试: 如果小数点在 decode 中已定位
        if decode.decimal_pos > 0 and decode.decimal_pos < len(raw):
            formatted = (raw[:-decode.decimal_pos] + "." +
                         raw[-decode.decimal_pos:])
            if self._expected_pattern.match(formatted):
                return formatted

        return None

    # ============================================================
    # ROI 控制 — 定位一次, 锁定使用
    # ============================================================
    def set_roi(self, roi: tuple):
        """设置并锁定 ROI（识别过程中不再改变）"""
        self._fixed_roi = roi
        self._log.info("ROI 已锁定: %s", roi)

    def get_roi(self) -> Optional[tuple]:
        return self._fixed_roi

    def is_roi_ready(self) -> bool:
        return self._fixed_roi is not None

    def clear_fixed_roi(self):
        """清除固定 ROI, 允许重新检测"""
        self._fixed_roi = None
        self._log.info("固定 ROI 已清除")

    def auto_find_roi(self, frame: np.ndarray) -> Optional[tuple]:
        """用红色掩膜自动定位 ROI, 找到后自动锁定"""
        roi = self.roi_finder.find(frame)
        if roi:
            self.set_roi(roi)
        return roi

    # ============================================================
    # 重置
    # ============================================================
    def get_consecutive_failures(self) -> int:
        return self._consecutive_failures

    def reset_anti_flicker(self):
        self.anti_flicker.reset()

    def reset_all(self):
        """完全重置 (新测试前调用) — 保留固定 ROI"""
        self.reset_anti_flicker()
        self.seven_segment.reset_temporal()
        self._consecutive_failures = 0
