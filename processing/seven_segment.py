"""7 段码解码器 V3 — 连通域分割 + 自适应段码检测 + 强容错匹配

核心改进:
1. 连通域分析 (CCA) 直接提取每个数字区域 → 彻底解决字符粘连/断裂
2. 自适应的段码检测区域：根据每个字符的实际尺寸精确计算 7 段位置
3. 改进的模糊匹配：汉明距离 ≤2 + 加权置信度
4. 多帧时序投票抗闪烁（剔除离群值 + 众数判定）
5. 自适应二值化（OTSU / 自适应 / 均值 自动择优）
6. 小数点检测基于连通域尺寸和位置分析
"""

import cv2
import numpy as np
from collections import deque, Counter
from dataclasses import dataclass
from typing import Optional
from utils.logger import get_logger


# ============================================================
# 7 段码 → 数字映射表
# 顺序: [a上横, b右上竖, c右下竖, d下横, e左下竖, f左上竖, g中横]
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

# 7 段检测区域的相对坐标 (相对于字符宽高)
# 每个段用 (x_rel, y_rel, w_rel, h_rel) 表示
SEGMENT_DEFS = {
    'a': (0.15, 0.02, 0.70, 0.18),   # 上横
    'b': (0.80, 0.02, 0.18, 0.46),   # 右上竖
    'c': (0.80, 0.54, 0.18, 0.44),   # 右下竖
    'd': (0.15, 0.80, 0.70, 0.18),   # 下横
    'e': (0.02, 0.54, 0.18, 0.44),   # 左下竖
    'f': (0.02, 0.02, 0.18, 0.46),   # 左上竖
    'g': (0.15, 0.44, 0.70, 0.12),   # 中横
}
SEGMENT_NAMES = ['a', 'b', 'c', 'd', 'e', 'f', 'g']


def hamming_dist(a: tuple, b: tuple) -> int:
    return sum(1 for i in range(7) if a[i] != b[i])


def fuzzy_match(segments: tuple) -> list[tuple]:
    """汉明距离 ≤2 的模糊匹配"""
    candidates = []
    for pat, digit in SEGMENT_MAP.items():
        d = hamming_dist(segments, pat)
        if d <= 2:
            candidates.append((digit, d))
    candidates.sort(key=lambda x: x[1])
    return candidates


@dataclass
class DigitResult:
    value: int
    segments: tuple
    confidence: float
    raw_pattern: str


@dataclass
class DecodeResult:
    value: Optional[float]
    confidence: float
    digits: list
    decimal_pos: int
    raw_text: str


class SevenSegmentDecoder:
    """7 段数码管解码器 V3 — 连通域分割 + 自适应段码检测"""

    def __init__(self, segment_threshold: float = 0.30,
                 temporal_buffer: int = 5):
        self.segment_threshold = segment_threshold
        self._log = get_logger("SevenSegmentDecoder")
        self._temporal_buf = deque(maxlen=temporal_buffer)
        self._calibrated_thresh = None

    # ---------------------------------------------------------------
    # 主入口
    # ---------------------------------------------------------------
    def decode(self, gray_roi: np.ndarray) -> DecodeResult:
        if gray_roi is None or gray_roi.size == 0:
            return DecodeResult(None, 0.0, [], 0, "")

        # 1. 二值化
        binary = self._best_binarize(gray_roi)
        if binary is None:
            return DecodeResult(None, 0.0, [], 0, "")

        # 2. 连通域提取每个数字字符
        char_images = self._extract_chars_cca(binary)
        if len(char_images) < 2:
            return DecodeResult(None, 0.0, [], 0, "")

        # 3. 识别每个字符
        digits: list[DigitResult] = []
        for img in char_images:
            d = self._decode_digit(img)
            digits.append(d)

        if len(digits) < 2:
            return DecodeResult(None, 0.0, [], 0, "")

        # 4. 小数点检测
        decimal_pos = self._detect_decimal_point(gray_roi, binary,
                                                  char_images)

        # 5. 组装 + 时序投票
        return self._assemble_value(digits, decimal_pos)

    # ---------------------------------------------------------------
    # 二值化
    # ---------------------------------------------------------------
    def _best_binarize(self, gray: np.ndarray) -> Optional[np.ndarray]:
        """多策略二值化择优 - 改进版"""
        candidates = []

        # OTSU
        try:
            _, otsu = cv2.threshold(gray, 0, 255,
                                    cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            candidates.append(self._rate_binary(otsu))
        except Exception:
            pass

        # 自适应高斯（多种参数）
        for block_size in [15, 25, 35]:
            try:
                adapt = cv2.adaptiveThreshold(
                    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY, block_size, 4)
                candidates.append(self._rate_binary(adapt))
            except Exception:
                pass

        # 均值
        try:
            m = np.mean(gray)
            for factor in [0.75, 0.85, 0.95]:
                _, mean_bin = cv2.threshold(
                    gray, max(30, m * factor), 255, cv2.THRESH_BINARY)
                candidates.append(self._rate_binary(mean_bin))
        except Exception:
            pass

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[1], reverse=True)
        binary = candidates[0][0]

        # 形态学清理 - 改进版
        kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small)
        
        # 轻度闭运算连接断裂的段
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)
        
        return binary

    def _rate_binary(self, binary: np.ndarray) -> tuple:
        """评估二值化质量: 返回 (binary, score)"""
        h, w = binary.shape
        total = h * w
        white = np.sum(binary > 0)
        ratio = white / max(total, 1)
        if ratio < 0.03 or ratio > 0.70:
            return (binary, 0.0)
        score = 1.0 - abs(ratio - 0.30) / 0.5
        return (binary, max(0, score))

    # ---------------------------------------------------------------
    # 连通域字符提取 (CCA — Connected Component Analysis)
    # ---------------------------------------------------------------
    def _extract_chars_cca(self, binary: np.ndarray) -> list:
        """基于连通域分析提取每个数字字符 - 改进版

        相比投影法的优势:
          - 天然处理字符间有间隙/粘连的情况
          - 不受倾斜影响
          - 自动分离每个字符
        """
        h, w = binary.shape

        # 取反（假设数字是白色前景）
        if np.mean(binary > 0) > 0.5:
            fg = binary
        else:
            fg = 255 - binary

        # 连通域分析
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            fg, connectivity=8)

        chars = []
        img_area = h * w

        for i in range(1, num_labels):  # 0 是背景
            x, y, cw, ch, area = stats[i]
            # 过滤噪声 - 放宽条件
            if area < max(img_area * 0.001, 15):
                continue
            if cw < 2 or ch < 4:
                continue
            if cw > w * 0.7 or ch > h * 0.95:
                continue  # 太大可能是整个数字行
            # 宽高比: 放宽限制
            if cw > ch * 2.0:
                continue

            # 提取字符图像
            char_img = fg[y:y + ch, x:x + cw]
            chars.append((x, char_img))  # 用 x 坐标排序

        # 按 x 坐标从左到右排序
        chars.sort(key=lambda c: c[0])

        # 合并同一数字分裂的连通域（比如数字 8 可能断成上下两半）
        merged = []
        i = 0
        while i < len(chars):
            x1, img1 = chars[i]
            if i + 1 < len(chars):
                x2, img2 = chars[i + 1]
                h1, w1 = img1.shape
                h2, w2 = img2.shape
                # 如果垂直重叠度高且水平间距小 → 合并
                overlap_y = min(h1, h2) / max(h1, h2) if max(h1, h2) > 0 else 0
                gap = x2 - (x1 + w1)
                if overlap_y > 0.4 and gap < max(w1, 1) * 0.8:
                    # 合并
                    nh = max(h1, h2)
                    nw = max(x1 + w1, x2 + w2) - x1
                    merged_img = np.zeros((nh, nw), dtype=np.uint8)
                    merged_img[:h1, :w1] = img1
                    merged_img[:h2, (x2 - x1):(x2 - x1 + w2)] = img2
                    merged.append((x1, merged_img))
                    i += 2
                    continue
            merged.append((x1, img1))
            i += 1

        # 返回图像，不带坐标
        return [img for _, img in merged]

    # ---------------------------------------------------------------
    # 单字符 7 段码识别
    # ---------------------------------------------------------------
    def _decode_digit(self, char_img: np.ndarray) -> DigitResult:
        """识别单个 7 段数字字符 - 改进版"""
        h, w = char_img.shape
        if h < 5 or w < 3:
            return DigitResult(-1, (0,) * 7, 0.0, "")

        # 统一缩放到标准高度 36px，保持宽高比
        std_h = 36
        std_w = max(8, int(w * std_h / max(h, 1)))
        # 限制宽度避免畸形
        std_w = min(std_w, 28)
        try:
            norm = cv2.resize(char_img, (std_w, std_h),
                              interpolation=cv2.INTER_NEAREST)
        except Exception:
            return DigitResult(-1, (0,) * 7, 0.0, "")

        ch, cw = norm.shape
        threshold = self._calibrated_thresh or self.segment_threshold

        states = []
        confs = []

        for seg in SEGMENT_NAMES:
            rx, ry, rw, rh = SEGMENT_DEFS[seg]
            sx = max(0, int(cw * rx))
            sy = max(0, int(ch * ry))
            ex = min(cw, int(cw * (rx + rw)))
            ey = min(ch, int(ch * (ry + rh)))

            region = norm[sy:ey, sx:ex]
            if region.size == 0:
                states.append(0)
                confs.append(0.5)
                continue

            white_ratio = np.sum(region > 0) / region.size
            state = 1 if white_ratio > threshold else 0
            states.append(state)

            # 改进置信度计算
            if state == 1:
                conf = min(1.0, (white_ratio - threshold) / 0.25 + 0.5)
            else:
                conf = min(1.0, (threshold - white_ratio) / 0.25 + 0.5)
            confs.append(conf)

        segments = tuple(states)

        # 精确匹配
        if segments in SEGMENT_MAP:
            avg_conf = float(np.mean(confs))
            return DigitResult(SEGMENT_MAP[segments], segments, avg_conf,
                               "".join(str(s) for s in segments))

        # 模糊匹配 (汉明距离 ≤2)
        candidates = fuzzy_match(segments)
        if candidates:
            best_digit, best_dist = candidates[0]
            penalty = 1.0 - best_dist * 0.20  # 降低惩罚
            avg_conf = float(np.mean(confs)) * max(0.6, penalty)
            return DigitResult(best_digit, segments, avg_conf,
                               "".join(str(s) for s in segments))

        return DigitResult(-1, segments, 0.0,
                           "".join(str(s) for s in segments))

    # ---------------------------------------------------------------
    # 小数点检测
    # ---------------------------------------------------------------
    def _detect_decimal_point(self, gray: np.ndarray, binary: np.ndarray,
                              char_images: list) -> int:
        """在字符间隙或底部检测小数点"""
        n = len(char_images)
        if n < 2:
            return 0

        h = binary.shape
        if isinstance(h, tuple):
            h = h[0]
        # 使用灰度图的底部区域
        bottom = gray[int(h * 0.70):, :]
        if bottom.size == 0:
            return 0

        # 找小圆形连通域
        _, bottom_bin = cv2.threshold(bottom, 0, 255,
                                      cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            bottom_bin, connectivity=8)

        dot_x_positions = []
        for i in range(1, num_labels):
            x, y, cw, ch, area = stats[i]
            if 3 < area < 50 and 1 <= cw <= 8 and 1 <= ch <= 8:
                # 小圆形 → 疑似小数点
                dot_x_positions.append(x + cw // 2)

        if not dot_x_positions:
            return 0

        # 用字符图像的中心位置判断小数点在哪个间隙
        char_centers = []
        for img in char_images:
            char_centers.append(img.shape[1] // 2)

        # 累计各字符后的间隙中出现的点数
        gaps = [0] * (n - 1)
        for dx in dot_x_positions:
            # 找到最近的字符间隙
            for i in range(n - 1):
                left_edge = char_centers[i]
                right_edge = char_centers[i + 1]
                if left_edge < dx < right_edge:
                    gaps[i] += 1

        # 取点数最多的间隙
        if max(gaps) > 0:
            best_gap = gaps.index(max(gaps))
            return n - 1 - best_gap

        # 回退: 点在最右边数字之后
        if dot_x_positions and dot_x_positions[-1] > char_centers[-1]:
            return 1

        return 0

    # ---------------------------------------------------------------
    # 组装 + 时序投票
    # ---------------------------------------------------------------
    def _assemble_value(self, digits: list, decimal_pos: int) -> DecodeResult:
        if not digits:
            return DecodeResult(None, 0.0, [], 0, "")

        chars = []
        confs = []
        for d in digits:
            chars.append(str(d.value) if d.value >= 0 else "?")
            confs.append(d.confidence)

        raw_text = "".join(chars)

        # 尝试模糊匹配挽救 '?'
        valid = [c for c in chars if c != "?"]
        if len(valid) < 2:
            for i, d in enumerate(digits):
                if d.value < 0 and d.confidence > 0.1:
                    cand = fuzzy_match(d.segments)
                    if cand:
                        chars[i] = str(cand[0][0])
            valid = [c for c in chars if c != "?"]
            if len(valid) < 2:
                return DecodeResult(None, 0.0, digits, decimal_pos, raw_text)

        # 组装
        value_str = "".join(c.replace("?", "0") for c in chars)
        if decimal_pos > 0 and decimal_pos < len(value_str):
            value_str = (value_str[:-decimal_pos] + "." +
                         value_str[-decimal_pos:])

        try:
            current_value = float(value_str)
        except ValueError:
            return DecodeResult(None, 0.0, digits, decimal_pos, raw_text)

        avg_conf = float(np.mean(confs)) if confs else 0.0

        # 时序投票
        self._temporal_buf.append(current_value)
        if len(self._temporal_buf) >= 3:
            recent = list(self._temporal_buf)[-3:]
            median = float(np.median(recent))
            filtered = [v for v in recent if abs(v - median) < 10.0]
            if len(filtered) >= 2:
                counter = Counter(round(v, 1) for v in filtered)
                best_val, count = counter.most_common(1)[0]
                if count >= 2:
                    return DecodeResult(best_val, avg_conf, digits,
                                       decimal_pos, raw_text)

        if avg_conf < 0.3 and len(self._temporal_buf) < 3:
            return DecodeResult(None, 0.0, digits, decimal_pos, raw_text)

        return DecodeResult(current_value, avg_conf, digits,
                           decimal_pos, raw_text)

    # ---------------------------------------------------------------
    # 校准与重置
    # ---------------------------------------------------------------
    def calibrate(self, gray_roi: np.ndarray):
        if gray_roi is None or gray_roi.size == 0:
            return
        m = np.mean(gray_roi)
        self._calibrated_thresh = max(0.15, min(0.50,
                                                0.40 - (m - 128) / 512))

    def reset_temporal(self):
        self._temporal_buf.clear()

    def set_segment_threshold(self, threshold: float):
        self.segment_threshold = threshold
