"""红色增强 — HSV 红色掩膜 + CLAHE 局部对比度增强"""

import cv2
import numpy as np
from utils.logger import get_logger


class RedEnhancer:
    """红色数码管增强处理器"""

    def __init__(self, hsv_lower1=(0, 50, 50), hsv_upper1=(10, 255, 255),
                 hsv_lower2=(170, 50, 50), hsv_upper2=(180, 255, 255)):
        """
        Args:
            hsv_lower1/upper1: HSV 红色区间 1（0°附近）
            hsv_lower2/upper2: HSV 红色区间 2（180°附近）
        """
        self.lower1 = np.array(hsv_lower1, dtype=np.uint8)
        self.upper1 = np.array(hsv_upper1, dtype=np.uint8)
        self.lower2 = np.array(hsv_lower2, dtype=np.uint8)
        self.upper2 = np.array(hsv_upper2, dtype=np.uint8)
        self._log = get_logger("RedEnhancer")

    def process(self, frame: np.ndarray) -> np.ndarray:
        """对 BGR 帧做红色增强，返回灰度图"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 双区间红色掩膜
        mask1 = cv2.inRange(hsv, self.lower1, self.upper1)
        mask2 = cv2.inRange(hsv, self.lower2, self.upper2)
        red_mask = cv2.bitwise_or(mask1, mask2)

        # 形态学去噪：开运算去除椒盐噪声
        kernel = np.ones((3, 3), np.uint8)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)

        # 闭运算填补段码内部小空洞
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)

        # 提取红色区域
        enhanced = cv2.bitwise_and(frame, frame, mask=red_mask)

        # 转为灰度
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

        # CLAHE 局部对比度增强，提升段码清晰度
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        result = clahe.apply(gray)

        # 如果画面太暗，自动调整亮度
        if np.mean(result) < 20:
            result = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX)

        return result

    def get_red_mask(self, frame: np.ndarray) -> np.ndarray:
        """返回红色掩膜（调试用）"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, self.lower1, self.upper1)
        mask2 = cv2.inRange(hsv, self.lower2, self.upper2)
        return cv2.bitwise_or(mask1, mask2)
