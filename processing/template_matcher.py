"""模板匹配辅路 — 对残缺数字的容错识别

当 7 段码解码置信度低时，用预生成的标准数字模板做 NCC 匹配作为辅路。
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional
from utils.logger import get_logger


DIGIT_TEMPLATE_SIZE = (20, 30)  # 标准数字模板尺寸


def _generate_digit_templates() -> dict:
    """预生成 0-9 的标准 7 段码模板

    用固定尺寸的二值化 7 段数字图像作为匹配模板。
    每个模板在白色背景上绘制黑色数字图案。
    """
    w, h = DIGIT_TEMPLATE_SIZE
    templates = {}

    # 7 段数字的标准像素坐标（相对比例）
    # 定义 7 条线段
    segments_def = {
        'a': ((0.2, 0.08), (0.8, 0.25)),    # 上横
        'b': ((0.78, 0.08), (0.95, 0.45)),   # 右上竖
        'c': ((0.78, 0.55), (0.95, 0.92)),   # 右下竖
        'd': ((0.2, 0.75), (0.8, 0.92)),     # 下横
        'e': ((0.05, 0.55), (0.22, 0.92)),   # 左下竖
        'f': ((0.05, 0.08), (0.22, 0.45)),   # 左上竖
        'g': ((0.2, 0.45), (0.8, 0.55)),     # 中横
    }

    # 数字→点亮段码
    digit_segments = {
        0: ('a', 'b', 'c', 'd', 'e', 'f'),
        1: ('b', 'c'),
        2: ('a', 'b', 'd', 'e', 'g'),
        3: ('a', 'b', 'c', 'd', 'g'),
        4: ('b', 'c', 'f', 'g'),
        5: ('a', 'c', 'd', 'f', 'g'),
        6: ('a', 'c', 'd', 'e', 'f', 'g'),
        7: ('a', 'b', 'c'),
        8: ('a', 'b', 'c', 'd', 'e', 'f', 'g'),
        9: ('a', 'b', 'c', 'd', 'f', 'g'),
    }

    for digit, segs in digit_segments.items():
        img = np.ones((h, w), dtype=np.uint8) * 255
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), 255, -1)  # 白色背景

        # 绘制红色（用黑色表示激活段）
        for seg_name in segs:
            p1_rel, p2_rel = segments_def[seg_name]
            p1 = (int(p1_rel[0] * w), int(p1_rel[1] * h))
            p2 = (int(p2_rel[0] * w), int(p2_rel[1] * h))
            cv2.rectangle(img, p1, p2, 0, -1)  # 黑色填充

        # 高斯模糊使模板更鲁棒
        img = cv2.GaussianBlur(img, (3, 3), 0.5)
        templates[digit] = img

    return templates


# 全局模板缓存
_TEMPLATES = None


def _get_templates():
    global _TEMPLATES
    if _TEMPLATES is None:
        _TEMPLATES = _generate_digit_templates()
    return _TEMPLATES


class TemplateMatcher:
    """数字模板匹配器（辅路）"""

    def __init__(self, min_match_score: float = 0.5):
        self.min_match_score = min_match_score
        self.templates = _get_templates()
        self._log = get_logger("TemplateMatcher")

    def match_digit(self, char_img: np.ndarray) -> tuple:
        """对单个字符做模板匹配

        Args:
            char_img: 二值化单字符图像

        Returns:
            (digit, confidence) 失败返回 (-1, 0.0)
        """
        if char_img.size == 0 or char_img.shape[0] < 5 or char_img.shape[1] < 3:
            return (-1, 0.0)

        # 缩放到模板尺寸
        try:
            resized = cv2.resize(char_img, DIGIT_TEMPLATE_SIZE, interpolation=cv2.INTER_AREA)
        except Exception:
            return (-1, 0.0)

        best_digit = -1
        best_score = 0.0

        for digit, template in self.templates.items():
            # NCC 匹配
            result = cv2.matchTemplate(resized, template, cv2.TM_CCOEFF_NORMED)
            score = result[0, 0]

            if score > best_score:
                best_score = score
                best_digit = digit

        if best_score < self.min_match_score:
            return (-1, 0.0)

        return (best_digit, float(best_score))

    def match_number(self, roi_binary: np.ndarray) -> Optional[float]:
        """对整个 ROI 做数字行匹配（适合高度残缺场景）

        Args:
            roi_binary: 二值化 ROI 图像

        Returns:
            识别出的数值，失败为 None
        """
        # 用与 7 段码解码相同的方式切割字符
        h, w = roi_binary.shape

        # 垂直投影
        vertical_proj = np.sum(roi_binary > 0, axis=0) / h
        threshold = 0.1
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

        # 过滤
        valid = [(s, e) for s, e in chars if 3 <= (e - s) <= w * 0.4]
        if len(valid) < 2:
            return None

        # 匹配每个字符
        digits = []
        for start, end in valid:
            char_img = roi_binary[:, start:end + 1]
            d, conf = self.match_digit(char_img)
            if d >= 0:
                digits.append(str(d))

        if len(digits) < 2:
            return None

        value_str = "".join(digits)
        try:
            return float(value_str)
        except ValueError:
            return None
