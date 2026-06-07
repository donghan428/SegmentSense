"""7 段码解码器 — 红色数码管专用识别引擎

检测流程:
  二值图 → 水平投影定位数字行 → 垂直投影切割字符 →
  每字符提取 7 段灯位 → 查表映射 → 小数点检测 → 组装数值
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional
from utils.logger import get_logger

# ============================================================
# 7 段码 → 数字映射表
# 顺序: [a, b, c, d, e, f, g]
# ============================================================
SEGMENT_MAP: dict[tuple, int] = {
    (1, 1, 1, 1, 1, 1, 0): 0,
    (0, 1, 1, 0, 0, 0, 0): 1,
    (1, 1, 0, 1, 1, 0, 1): 2,
    (1, 1, 1, 1, 0, 0, 1): 3,
    (0, 1, 1, 0, 0, 1, 1): 4,
    (1, 0, 1, 1, 0, 1, 1): 5,
    (1, 0, 1, 1, 1, 1, 1): 6,
    (1, 1, 1, 0, 0, 0, 0): 7,
    (1, 1, 1, 1, 1, 1, 1): 8,
    (1, 1, 1, 1, 0, 1, 1): 9,
}

# 允许的字符数范围
MIN_DIGITS = 2
MAX_DIGITS = 5


@dataclass
class DigitResult:
    """单数字识别结果"""
    value: int           # 0-9
    segments: tuple      # 7 段灯位状态
    confidence: float    # 置信度 0-1


@dataclass
class DecodeResult:
    """整行数字识别结果"""
    value: Optional[float]  # 识别出的数值，失败为 None
    confidence: float       # 综合置信度
    digits: list            # 每个数字的识别结果
    decimal_pos: int        # 小数点从右数位置，0=无小数点
    raw_text: str           # 原始识别文本


class SevenSegmentDecoder:
    """7 段数码管解码器"""

    def __init__(self, binary_threshold: int = 0,
                 segment_threshold: float = 0.3):
        """
        Args:
            binary_threshold: 二值化阈值 (0=OTSU 自动)
            segment_threshold: 段码点亮判定阈值（像素比例）
        """
        self.binary_threshold = binary_threshold
        self.segment_threshold = segment_threshold
        self._log = get_logger("SevenSegmentDecoder")

    def decode(self, gray_roi: np.ndarray) -> DecodeResult:
        """解码灰度 ROI 中的 7 段数字

        Args:
            gray_roi: 灰度图像（已做过红色增强）

        Returns:
            DecodeResult
        """
        # 1. 二值化
        binary = self._binarize(gray_roi)
        if binary is None:
            return DecodeResult(None, 0.0, [], 0, "")

        # 2. 水平投影定位数字行
        digit_row = self._find_digit_row(binary)
        if digit_row is None:
            return DecodeResult(None, 0.0, [], 0, "")

        y_start, y_end = digit_row
        row_binary = binary[y_start:y_end, :]

        # 3. 垂直投影切割字符
        char_rects = self._segment_chars(row_binary)
        if len(char_rects) < MIN_DIGITS:
            return DecodeResult(None, 0.0, [], 0, "")

        # 4. 识别每个字符
        digits = []
        for rect in char_rects:
            x, y, w, h = rect
            char_img = row_binary[y:y + h, x:x + w]
            result = self._decode_digit(char_img)
            digits.append(result)

        # 5. 检测小数点
        decimal_pos = self._detect_decimal_point(char_rects, row_binary)

        # 6. 组装数值
        return self._assemble_value(digits, decimal_pos)

    def _binarize(self, gray: np.ndarray) -> Optional[np.ndarray]:
        """二值化"""
        if gray is None or gray.size == 0:
            return None

        if self.binary_threshold > 0:
            _, binary = cv2.threshold(gray, self.binary_threshold, 255, cv2.THRESH_BINARY)
        else:
            # OTSU 自动阈值
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 31, 5
            )
        return binary

    def _find_digit_row(self, binary: np.ndarray) -> Optional[tuple]:
        """水平投影定位数字行

        数码管数字区域在水平投影上表现为连续的高密度行。
        返回 (y_start, y_end) 或 None。
        """
        h, w = binary.shape
        # 水平投影：每行白色像素计数
        horizontal_proj = np.sum(binary > 0, axis=1) / w

        # 找高于阈值的连续行区域
        threshold = 0.15  # 至少 15% 像素为白色
        in_digit = False
        rows = []

        for y in range(h):
            if horizontal_proj[y] > threshold:
                if not in_digit:
                    rows.append([y, y])
                    in_digit = True
                else:
                    rows[-1][1] = y
            else:
                in_digit = False

        if not rows:
            return None

        # 取最长的连续区域（可能多个数字行，取最高密度的）
        digit_rows = [r for r in rows if (r[1] - r[0]) > 10]

        if not digit_rows:
            return None

        # 按区域高度排序取最长的
        digit_rows.sort(key=lambda r: r[1] - r[0], reverse=True)
        y_start, y_end = digit_rows[0]

        # 高度不能太大（避免包含背景）
        max_height = h * 0.6
        if y_end - y_start > max_height:
            y_end = y_start + int(max_height)

        # 上下各扩展 2 像素确保完整包含
        y_start = max(0, y_start - 2)
        y_end = min(h, y_end + 2)

        return (y_start, y_end)

    def _segment_chars(self, binary: np.ndarray) -> list:
        """垂直投影切割字符

        通过垂直投影的波谷位置切割每个数字字符。
        返回 [(x, y, w, h), ...] 列表。
        """
        h, w = binary.shape

        # 垂直投影：每列白色像素计数
        vertical_proj = np.sum(binary > 0, axis=0) / h

        # 找连续的白列区间
        threshold = 0.1
        in_char = False
        chars = []

        # 先收集所有可能的字符区间
        for x in range(w):
            if vertical_proj[x] > threshold:
                if not in_char:
                    chars.append([x, x])
                    in_char = True
                else:
                    chars[-1][1] = x
            else:
                in_char = False

        # 过滤太窄或太宽的区间
        valid_chars = []
        for start, end in chars:
            cw = end - start
            if cw < 3:
                continue  # 噪声
            if cw > w * 0.4:
                continue  # 太宽（可能是两字连在一起）
            valid_chars.append((start, end))

        # 如果没有有效字符，尝试形态学操作后重新切割
        if len(valid_chars) < MIN_DIGITS:
            # 腐蚀分离连字
            kernel = np.ones((1, 3), np.uint8)
            eroded = cv2.erode(binary, kernel, iterations=1)
            vertical_proj = np.sum(eroded > 0, axis=0) / h
            in_char = False
            chars = []
            for x in range(w):
                if vertical_proj[x] > threshold:
                    if not in_char:
                        chars.append([x, x])
                        in_char = True
                    else:
                        chars[-1][1] = x
                else:
                    in_char = False
            valid_chars = []
            for start, end in chars:
                cw = end - start
                if 3 <= cw <= w * 0.4:
                    valid_chars.append((start, end))

        if not valid_chars:
            return []

        # 处理间隙：如果两个字符区间之间有较小的间隙（连字导致的），合并
        merged = [list(valid_chars[0])]
        for start, end in valid_chars[1:]:
            gap = start - merged[-1][1]
            if gap < max(3, (merged[-1][1] - merged[-1][0]) * 0.3):
                merged[-1][1] = end
            else:
                merged.append([start, end])

        # 生成最终矩形列表
        rects = []
        for start, end in merged:
            cw = end - start
            # 扩展到包含完整高度
            rects.append((max(0, start - 1), 0, cw + 2, h))

        return rects

    def _decode_digit(self, char_img: np.ndarray) -> DigitResult:
        """识别单个 7 段数字字符

        在字符区域内检测 7 个段位（a, b, c, d, e, f, g）的点亮状态。
        """
        h, w = char_img.shape

        if h < 5 or w < 3:
            return DigitResult(0, (0, 0, 0, 0, 0, 0, 0), 0.0)

        # 确保宽高比合理（7段字通常宽 < 高）
        # 如果太宽，可能是两个字连在一起，尝试只取左半
        if w > h * 1.2:
            # 只取左半边
            char_img = char_img[:, :w // 2]
            h, w = char_img.shape

        # 定义 7 段检测区域（相对坐标比例）
        segments = {
            'a': (0.15, 0.05, 0.70, 0.20),   # 上横
            'b': (0.78, 0.05, 0.20, 0.45),   # 右上竖
            'c': (0.78, 0.55, 0.20, 0.40),   # 右下竖
            'd': (0.15, 0.75, 0.70, 0.20),   # 下横
            'e': (0.02, 0.55, 0.20, 0.40),   # 左下竖
            'f': (0.02, 0.05, 0.20, 0.45),   # 左上竖
            'g': (0.15, 0.45, 0.70, 0.10),   # 中横
        }

        segment_states = []
        total_confidence = 1.0

        for seg_name, (rx, ry, rw, rh) in segments.items():
            # 计算检测区域像素坐标
            sx = int(w * rx)
            sy = int(h * ry)
            sw = max(1, int(w * rw))
            sh = max(1, int(h * rh))

            # 取该区域的二值像素值
            region = char_img[sy:sy + sh, sx:sx + sw]

            if region.size == 0:
                segment_states.append(0)
                continue

            # 计算该区域内白色（点亮）像素的比例
            white_ratio = np.sum(region > 0) / region.size

            state = 1 if white_ratio > self.segment_threshold else 0
            segment_states.append(state)

            # 置信度：离阈值越远越确定
            if state == 1:
                conf = min(1.0, (white_ratio - self.segment_threshold) / 0.3)
            else:
                conf = min(1.0, (self.segment_threshold - white_ratio) / 0.3)
            total_confidence *= max(0.5, conf)

        segments_tuple = tuple(segment_states)
        value = SEGMENT_MAP.get(segments_tuple, -1)

        return DigitResult(value, segments_tuple, total_confidence)

    def _detect_decimal_point(self, digit_rects: list,
                              row_binary: np.ndarray) -> int:
        """检测小数点位置

        在两个数字之间的底部区域查找小圆形白色区域。
        返回从右数的位数位置（0 = 无小数点）。

        Example:
            888.8  →  1（右起第 1 位之后）
            88.88  →  2（右起第 2 位之后）
        """
        num_digits = len(digit_rects)
        if num_digits < 2:
            return 0

        for i in range(num_digits - 1):
            x1 = digit_rects[i][0] + digit_rects[i][2]  # 前数字右边界
            x2 = digit_rects[i + 1][0]                   # 后数字左边界

            # 间隙不能太大也不能太小
            gap_w = x2 - x1
            if gap_w < 2 or gap_w > 30:
                continue

            # 取间隙底部 1/3 区域
            h = row_binary.shape[0]
            bottom_region = row_binary[int(h * 0.65):, max(0, x1 - 2):min(row_binary.shape[1], x2 + 2)]

            if bottom_region.size == 0:
                continue

            # 查找圆形轮廓
            contours, _ = cv2.findContours(
                bottom_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if 2 < area < 40:  # 小数点面积范围
                    (cx, cy), radius = cv2.minEnclosingCircle(cnt)
                    if 1.5 < radius < 5:
                        # 小数点在第 i 个数字之后
                        # 从右数 = num_digits - 1 - i
                        return num_digits - 1 - i

        return 0  # 未检测到小数点

    def _assemble_value(self, digits: list, decimal_pos: int) -> DecodeResult:
        """组装最终的数值"""
        if not digits:
            return DecodeResult(None, 0.0, [], 0, "")

        raw_chars = []
        confidences = []

        for d in digits:
            if d.value >= 0:
                raw_chars.append(str(d.value))
            else:
                raw_chars.append("?")
            confidences.append(d.confidence)

        raw_text = "".join(raw_chars)

        # 检查是否所有字符都识别成功
        if "?" in raw_chars:
            # 尝试部分识别
            valid = [c for c in raw_chars if c != "?"]
            if len(valid) < MIN_DIGITS:
                return DecodeResult(None, 0.0, digits, decimal_pos, raw_text)

        # 组装数值
        value_str = "".join(raw_chars).replace("?", "0")
        if decimal_pos > 0 and decimal_pos < len(value_str):
            value_str = value_str[:-decimal_pos] + "." + value_str[-decimal_pos:]

        try:
            value = float(value_str)
        except ValueError:
            return DecodeResult(None, 0.0, digits, decimal_pos, raw_text)

        # 综合置信度：各数字置信度的调和平均值
        avg_conf = np.mean(confidences) if confidences else 0.0

        return DecodeResult(value, avg_conf, digits, decimal_pos, raw_text)
