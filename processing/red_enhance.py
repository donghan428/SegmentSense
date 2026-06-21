"""红色增强 — 通道差分提取 + HSV 掩膜双模式

红色 LED 数码管在 BGR 中 R 通道远强于 G/B,
用 (R - max(G,B)) 差分可稳定分离红色, 比 HSV 更抗光照变化。
"""

import cv2
import numpy as np
from utils.logger import get_logger


class RedEnhancer:
    """红色数码管增强处理器 — 支持 HSV 和通道差分双模式"""

    def __init__(self, hsv_lower1=(0, 50, 50), hsv_upper1=(10, 255, 255),
                 hsv_lower2=(170, 50, 50), hsv_upper2=(180, 255, 255)):
        self.lower1 = np.array(hsv_lower1, dtype=np.uint8)
        self.upper1 = np.array(hsv_upper1, dtype=np.uint8)
        self.lower2 = np.array(hsv_lower2, dtype=np.uint8)
        self.upper2 = np.array(hsv_upper2, dtype=np.uint8)
        self._log = get_logger("RedEnhancer")

    def process(self, frame: np.ndarray) -> np.ndarray:
        """对 BGR 帧做红色增强, 返回灰度图

        自动选择最佳方法: 先试通道差分, HSV 作为回退
        """
        # 方法1: 通道差分 (R - max(G,B))
        diff = self._channel_diff(frame)

        # 如果差分结果有足够多的红色像素, 用差分法
        if np.max(diff) > 30 and np.sum(diff > 20) > diff.size * 0.01:
            return self._enhance_diff(diff)

        # 方法2: HSV 回退
        return self._enhance_hsv(frame)

    def process_hsv(self, frame: np.ndarray) -> np.ndarray:
        """强制使用 HSV 模式"""
        return self._enhance_hsv(frame)

    def process_diff(self, frame: np.ndarray) -> np.ndarray:
        """强制使用通道差分模式"""
        diff = self._channel_diff(frame)
        return self._enhance_diff(diff)

    def get_red_mask(self, frame: np.ndarray) -> np.ndarray:
        """返回红色掩膜（调试用）"""
        # 通道差分掩膜
        b, g, r = cv2.split(frame)
        diff = r.astype(np.int16) - np.maximum(g.astype(np.int16),
                                               b.astype(np.int16))
        diff = np.clip(diff, 0, 255).astype(np.uint8)
        _, mask = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
        return mask

    def _channel_diff(self, frame: np.ndarray) -> np.ndarray:
        """通道差分: (R - max(G,B)) 归一化到 0-255"""
        b, g, r = cv2.split(frame)
        diff = r.astype(np.int16) - np.maximum(g.astype(np.int16),
                                               b.astype(np.int16))
        diff = np.clip(diff, 0, 255).astype(np.uint8)
        return diff

    def _enhance_diff(self, diff: np.ndarray) -> np.ndarray:
        """增强通道差分结果 (加光晕腐蚀)"""
        _, binary = cv2.threshold(diff, 0, 255,
                                  cv2.THRESH_BINARY | cv2.THRESH_OTSU)

        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        # 腐蚀去除红色光晕 (屏幕红色 LED 光源扩散)
        binary = cv2.erode(binary, kernel, iterations=1)

        result = cv2.bitwise_and(diff, diff, mask=binary)
        if np.mean(result) < 20:
            result = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX)
        return result

    def _enhance_hsv(self, frame: np.ndarray) -> np.ndarray:
        """HSV 红色掩膜增强"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, self.lower1, self.upper1)
        mask2 = cv2.inRange(hsv, self.lower2, self.upper2)
        red_mask = cv2.bitwise_or(mask1, mask2)

        kernel = np.ones((3, 3), np.uint8)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)

        enhanced = cv2.bitwise_and(frame, frame, mask=red_mask)
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        result = clahe.apply(gray)

        if np.mean(result) < 20:
            result = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX)
        return result
