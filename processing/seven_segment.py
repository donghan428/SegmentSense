"""7段码解码器 V6 — 投影切分 + 右对齐扩展 + 段码检测

核心算法:
1. OTSU 二值化 (单策略, 不用多策略评分)
2. 垂直投影切分数字 (主), CCA 聚类 (后备)
3. 右边界对齐扩展至完整数字宽度, 保留段相对位置
4. 固定相对坐标区段码检测 (7个预设区域)
5. 模板匹配 (NCC) 后备, 段码模糊时使用
6. 自适应当前数字亮度的段阈值
"""

import cv2
import numpy as np
from collections import deque, Counter
from dataclasses import dataclass
from statistics import median
from typing import Optional
from utils.logger import get_logger

SEGMENT_NAMES = ['a', 'b', 'c', 'd', 'e', 'f', 'g']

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

# 7段码相对坐标区域 (0-1相对坐标)
# 每个区域必须紧缩在段内部, 不覆盖相邻段, 同时保留足够覆盖面积
SEGMENT_ZONES = {
    'a': (0.30, 0.07, 0.40, 0.11),
    'b': (0.80, 0.08, 0.13, 0.34),
    'c': (0.80, 0.58, 0.13, 0.34),
    'd': (0.30, 0.82, 0.40, 0.11),
    'e': (0.07, 0.58, 0.13, 0.34),
    'f': (0.07, 0.08, 0.13, 0.34),
    'g': (0.30, 0.46, 0.40, 0.08),
}

# 模板生成区域 (更厚实的段, 贴近真实七段数码管比例)
TEMPLATE_ZONES = {
    'a': (0.20, 0.05, 0.60, 0.15),
    'b': (0.78, 0.05, 0.17, 0.40),
    'c': (0.78, 0.55, 0.17, 0.40),
    'd': (0.20, 0.80, 0.60, 0.15),
    'e': (0.05, 0.55, 0.17, 0.40),
    'f': (0.05, 0.05, 0.17, 0.40),
    'g': (0.22, 0.45, 0.56, 0.10),
}

_STD_H = 40
_STD_W = 24

_template_cache = {}


def _generate_templates() -> dict:
    """生成0-9的合成7段码模板 (40x24)"""
    if _template_cache:
        return _template_cache

    for pattern, digit in SEGMENT_MAP.items():
        img = np.zeros((_STD_H, _STD_W), dtype=np.uint8)
        for (name, state), (rx, ry, rw, rh) in zip(
                zip(SEGMENT_NAMES, pattern), TEMPLATE_ZONES.values()):
            if state == 0:
                continue
            sx = max(0, int(_STD_W * rx))
            sy = max(0, int(_STD_H * ry))
            ex = min(_STD_W, int(_STD_W * (rx + rw)))
            ey = min(_STD_H, int(_STD_H * (ry + rh)))
            img[sy:ey, sx:ex] = 255
        _template_cache[digit] = img

    return _template_cache


def hamming_dist(a: tuple, b: tuple) -> int:
    return sum(1 for i in range(7) if a[i] != b[i])


def fuzzy_match(segments: tuple) -> list[tuple]:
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
    """7段数码管解码器 V6 — 投影切分 + 右对齐扩展 + 段码检测"""

    def __init__(self, segment_threshold: float = 0.30,
                 temporal_buffer: int = 5):
        self.segment_threshold = segment_threshold
        self._log = get_logger("SevenSegmentDecoder")
        self._temporal_buf = deque(maxlen=temporal_buffer)
        self._calibrated_thresh = None
        self._templates = _generate_templates()

    # ---------------------------------------------------------------
    # 主入口
    # ---------------------------------------------------------------
    def decode(self, gray_roi: np.ndarray) -> DecodeResult:
        if gray_roi is None or gray_roi.size == 0:
            return DecodeResult(None, 0.0, [], 0, "")

        binary = self._binarize(gray_roi)
        if binary is None:
            return DecodeResult(None, 0.0, [], 0, "")

        digits = self._extract_digits(binary)
        if len(digits) < 2:
            self._log.debug("提取到 %d 个数字 (需要>=2)", len(digits))
            return DecodeResult(None, 0.0, digits, 0, "")

        decimal_pos = self._detect_decimal_point(gray_roi, binary, len(digits))

        return self._assemble_value(digits, decimal_pos)

    # ---------------------------------------------------------------
    # 二值化 (单策略: OTSU)
    # ---------------------------------------------------------------
    def _binarize(self, gray: np.ndarray) -> Optional[np.ndarray]:
        if gray is None or gray.size == 0:
            return None
        try:
            _, binary = cv2.threshold(gray, 0, 255,
                                      cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        except Exception:
            return None

        # OTSU 结果评估: 前景占比过低或过高时, 用自适应阈值回退
        fg_ratio = np.mean(binary > 0)
        if fg_ratio < 0.05 or fg_ratio > 0.80:
            try:
                binary = cv2.adaptiveThreshold(
                    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY, 15, 3)
            except Exception:
                pass

        return binary

    # ---------------------------------------------------------------
    # 数字提取: 投影切分(主) + CCA聚类(后备)
    # ---------------------------------------------------------------
    def _extract_digits(self, binary: np.ndarray) -> list:
        chars = self._digits_by_projection(binary)
        if len(chars) >= 2:
            return chars
        chars = self._digits_by_cca(binary)
        return chars

    def _digits_by_cca(self, binary: np.ndarray) -> list:
        """连通域分析法提取数字 — 用x位置聚类合并断裂段"""
        h, w = binary.shape
        # CCA 标记非零像素连通域; 使数字始终为亮色(非零)
        if np.mean(binary > 0) > 0.5:
            fg = 255 - binary  # 背景为主时反转, 使数字变亮
        else:
            fg = binary         # 数字已是亮色, 无需反转

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            fg, connectivity=8)

        candidates = []
        img_area = h * w
        for i in range(1, num_labels):
            x, y, cw, ch, area = stats[i]
            if area < max(img_area * 0.001, 15):
                continue
            if cw < 2 or ch < 4:
                continue
            if cw > w * 0.85 or ch > h * 0.95:
                continue
            if area > img_area * 0.8:
                continue
            aspect = max(cw, 1) / max(ch, 1)
            if aspect > 2.5:
                continue
            char_img = fg[y:y + ch, x:x + cw].copy()
            candidates.append((x, y, cw, ch, char_img))

        return self._cluster_to_digits(candidates, w)

    def _cluster_to_digits(self, candidates: list, img_w: int) -> list:
        """对提取到的连通域按x位置聚类, 同一数字的碎片合并为一个数字"""
        if not candidates:
            return []
        candidates.sort(key=lambda c: c[0])

        max_gap = max(img_w * 0.03, 3)

        # 用x范围(最小x到最大x+宽度)做重叠判断, 处理同x不同y的碎片
        clusters = []
        cluster_bounds = []  # [(min_x, max_x), ...]
        for c in candidates:
            x, y, cw, ch, _ = c
            cx1, cx2 = x, x + cw
            best = -1
            for i, (cmn, cmx) in enumerate(cluster_bounds):
                if cx1 <= cmx + max_gap and cx2 >= cmn - max_gap:
                    best = i
                    break
            if best >= 0:
                clusters[best].append(c)
                cluster_bounds[best] = (min(cmn, cx1), max(cmx, cx2))
            else:
                clusters.append([c])
                cluster_bounds.append((cx1, cx2))

        result = []
        for cluster in clusters:
            merged = self._merge_cluster(cluster)
            if merged is not None:
                d = self._recognize_digit(merged)
                if d.value >= 0 or d.confidence > 0.3:
                    result.append(d)
        return result

    def _merge_cluster(self, cluster: list) -> Optional[np.ndarray]:
        """将同一数字的多个连通域碎片合并为一个图像"""
        if not cluster:
            return None
        if len(cluster) == 1:
            merged = cluster[0][4]
        else:
            min_x = min(c[0] for c in cluster)
            max_x = max(c[0] + c[2] for c in cluster)
            min_y = min(c[1] for c in cluster)
            max_y = max(c[1] + c[3] for c in cluster)

            h = max_y - min_y
            w = max_x - min_x
            if h < 5 or w < 3:
                return None

            result = np.zeros((h, w), dtype=np.uint8)
            for x, y, cw, ch, img in cluster:
                result[y - min_y:y - min_y + ch, x - min_x:x - min_x + cw] = img
            merged = result

        return merged

    def _digits_by_projection(self, binary: np.ndarray) -> list:
        """垂直投影切分数字 — 右边界对齐扩展 (保留段相对位置)"""
        h, w = binary.shape
        if np.mean(binary > 0) > 0.5:
            fg = 255 - binary
        else:
            fg = binary

        v_proj = np.sum(fg > 0, axis=0)
        thresh = h * 0.06

        in_digit = False
        regions = []
        start = 0
        for x in range(w):
            if v_proj[x] > thresh:
                if not in_digit:
                    start = x
                    in_digit = True
            else:
                if in_digit:
                    regions.append((start, x))
                    in_digit = False
        if in_digit:
            regions.append((start, w - 1))

        if len(regions) < 2:
            return []

        valid = []
        for sx, ex in regions:
            cw = ex - sx
            if cw < 3:
                continue
            if cw > w * 0.6:
                continue
            valid.append((sx, ex))

        if len(valid) < 2:
            return []

        # 估算数字完整宽度
        widths = [e - s for s, e in valid]
        max_w = max(widths)

        # 方法1: 从宽区域取中位数 (>max*0.5 视为宽区域)
        wide = [x for x in widths if x > max_w * 0.5]
        region_w = int(median(wide)) if wide else 0

        # 方法2: 从间距估算 (适用于全窄数字如 "111")
        centers = [(s + e) // 2 for s, e in valid]
        if len(valid) >= 2:
            pitch = (centers[-1] - centers[0]) / (len(valid) - 1)
            pitch_w = int(pitch * 0.85)
        else:
            pitch_w = 0

        full_w = max(region_w, pitch_w, int(median(widths)) + 4)

        # 垂直裁剪 (加少量余量)
        h_proj = np.sum(fg > 0, axis=1)
        ht = h * 0.05
        top = 0
        bottom = h
        for y in range(h):
            if h_proj[y] > ht:
                top = y
                break
        for y in range(h - 1, -1, -1):
            if h_proj[y] > ht:
                bottom = y
                break
        if bottom - top < 5:
            return []
        margin_y = max(1, int(h * 0.02))
        top = max(0, top - margin_y)
        bottom = min(h, bottom + margin_y)

        digits = []
        for sx, ex in valid:
            # 右对齐扩展: 以右边缘为基准向左扩至 full_w
            left = max(0, ex - full_w)
            dw = ex - left
            if dw < 5:
                continue
            char_img = fg[top:bottom, left:ex]
            d = self._recognize_digit(char_img)
            digits.append(d)

        return digits

    # ---------------------------------------------------------------
    # 识别单个数字: 模板匹配 (主) + 段码检测 (后备)
    # ---------------------------------------------------------------
    def _recognize_digit(self, char_img: np.ndarray) -> DigitResult:
        h, w = char_img.shape
        if h < 5 or w < 3:
            return DigitResult(-1, (0,) * 7, 0.0, "")

        # 方法1: 模板匹配 (归一化后与合成模板做NCC)
        norm_padded = self._normalize_digit(char_img, _STD_W, _STD_H)
        if norm_padded is not None:
            tm_digit, tm_conf = self._template_match(norm_padded)
            if tm_digit >= 0 and tm_conf >= self._tm_threshold():
                return DigitResult(tm_digit, tuple([0]*7), tm_conf, "template")

        # 方法2: 段码检测 (原尺寸图用相对坐标区域)
        segments, seg_conf = self._detect_segments(char_img)

        if segments in SEGMENT_MAP:
            digit = SEGMENT_MAP[segments]
            return DigitResult(digit, segments, seg_conf,
                               "".join(str(s) for s in segments))

        candidates = fuzzy_match(segments)
        if candidates:
            best_digit, best_dist = candidates[0]
            penalty = 1.0 - best_dist * 0.20
            return DigitResult(best_digit, segments,
                               seg_conf * max(0.6, penalty),
                               "".join(str(s) for s in segments))

        return DigitResult(-1, segments, seg_conf * 0.5,
                           "".join(str(s) for s in segments))

    def _tm_threshold(self):
        """模板匹配的置信度阈值, 必要时可调低"""
        return 0.6

    def _detect_segments(self, char_img: np.ndarray) -> tuple:
        """自适应阈值段码检测 — 按当前数字的7个区域比值自动确定 ON/OFF 分界

        对每个数字:
          1. 计算 7 个段区域的亮像素比值
          2. 排序后找最大间隙, 确认是真实 ON/OFF 分界:
             - 下聚类均值 < 0.30 (OFF 段足够暗)
             - 上聚类均值 > 0.50 (ON 段足够亮)
          3. 否则用原始预设阈值
        """
        h, w = char_img.shape

        # 1. 计算 7 个区域的亮像素比值
        ratios = []
        for name in SEGMENT_NAMES:
            rx, ry, rw, rh = SEGMENT_ZONES[name]
            sx = max(0, int(w * rx))
            sy = max(0, int(h * ry))
            ex = min(w, int(w * (rx + rw)))
            ey = min(h, int(h * (ry + rh)))
            if sx >= ex or sy >= ey:
                ratios.append(0.0)
                continue
            region = char_img[sy:ey, sx:ex]
            if region.size == 0:
                ratios.append(0.0)
                continue
            if np.max(region) > 128:
                bright = np.sum(region > 30)
            else:
                bright = np.sum(region > 10)
            ratios.append(bright / region.size)

        # 2. 在排序后的比值中找最大间隙
        sorted_r = sorted(ratios)
        max_gap = 0.0
        gap_idx = -1
        for i in range(len(sorted_r) - 1):
            gap = sorted_r[i + 1] - sorted_r[i]
            if gap > max_gap:
                max_gap = gap
                gap_idx = i

        # 3. 判断是否为真实 ON/OFF 分界
        threshold = self._calibrated_thresh or self.segment_threshold
        if gap_idx >= 0 and max_gap >= 0.25:
            low_mean = np.mean(sorted_r[:gap_idx + 1])
            high_mean = np.mean(sorted_r[gap_idx + 1:])
            if low_mean < 0.30 and high_mean > 0.50:
                threshold = (sorted_r[gap_idx] + sorted_r[gap_idx + 1]) / 2

        # 4. 判定每个段
        segments = []
        confs = []
        for ratio in ratios:
            state = 1 if ratio > threshold else 0
            segments.append(state)
            dist = abs(ratio - threshold)
            conf = min(1.0, dist / max(threshold, 1 - threshold, 0.01) * 2 + 0.3)
            confs.append(max(0.1, min(1.0, conf)))

        avg_conf = float(np.mean(confs)) if confs else 0.0
        return tuple(segments), avg_conf

    def _normalize_digit(self, char_img: np.ndarray, tgt_w: int,
                         tgt_h: int) -> Optional[np.ndarray]:
        """归一化数字到标准尺寸, 保持长宽比, 用黑边填充"""
        h, w = char_img.shape
        if h == 0 or w == 0:
            return None

        scale = min(tgt_h / max(h, 1), tgt_w / max(w, 1))
        nw = max(1, int(w * scale))
        nh = max(1, int(h * scale))

        try:
            resized = cv2.resize(char_img, (nw, nh),
                                 interpolation=cv2.INTER_NEAREST)
        except Exception:
            return None

        norm = np.zeros((tgt_h, tgt_w), dtype=np.uint8)
        x_off = (tgt_w - nw) // 2
        y_off = (tgt_h - nh) // 2
        norm[y_off:y_off + nh, x_off:x_off + nw] = resized
        return norm

    def _template_match(self, norm: np.ndarray) -> tuple:
        """模板匹配后备 — 用NCC匹配合成模板"""
        best_digit = -1
        best_score = 0.0

        for digit, template in self._templates.items():
            if norm.shape != template.shape:
                continue
            result = cv2.matchTemplate(norm, template, cv2.TM_CCOEFF_NORMED)
            score = float(result[0, 0])
            if score > best_score:
                best_score = score
                best_digit = digit

        if best_score < 0.5:
            return (-1, 0.0)
        return (best_digit, best_score)

    # ---------------------------------------------------------------
    # 小数点检测
    # ---------------------------------------------------------------
    def _detect_decimal_point(self, gray: np.ndarray, binary: np.ndarray,
                              n_digits: int) -> int:
        if n_digits < 2:
            return 0

        h_img = gray.shape[0]
        bottom = gray[int(h_img * 0.65):, :]
        if bottom.size == 0:
            return 0

        _, bottom_bin = cv2.threshold(bottom, 0, 255,
                                      cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bottom_bin = cv2.morphologyEx(bottom_bin, cv2.MORPH_OPEN, kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            bottom_bin, connectivity=8)

        dot_x = []
        for i in range(1, num_labels):
            x, y, cw, ch, area = stats[i]
            if 2 < area < 80 and 1 <= cw <= 12 and 1 <= ch <= 12:
                ratio = cw / max(ch, 1)
                if 0.5 <= ratio <= 2.0:
                    dot_x.append(x + cw // 2)

        if not dot_x:
            return 0

        dig_w = bottom.shape[1] / max(n_digits, 1)
        gaps = [0] * max(n_digits, 1)
        for dx in dot_x:
            idx = int(dx / dig_w)
            if 0 <= idx < n_digits:
                gaps[idx] += 1

        if max(gaps) > 0:
            best = gaps.index(max(gaps))
            return n_digits - best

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

        value_str = "".join(c.replace("?", "0") for c in chars)
        if decimal_pos > 0 and decimal_pos < len(value_str):
            value_str = (value_str[:-decimal_pos] + "." +
                         value_str[-decimal_pos:])

        try:
            current_value = float(value_str)
        except ValueError:
            return DecodeResult(None, 0.0, digits, decimal_pos, raw_text)

        avg_conf = float(np.mean(confs)) if confs else 0.0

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
