"""ROI 自动定位 — 通过红色掩膜检测数码管显示区域"""

import cv2
import numpy as np
from typing import Optional
from utils.logger import get_logger


class ROIFinder:
    """自动检测数码管在画面中的位置"""

    def __init__(self, hsv_lower1=(0, 50, 50), hsv_upper1=(10, 255, 255),
                 hsv_lower2=(170, 50, 50), hsv_upper2=(180, 255, 255)):
        self.lower1 = np.array(hsv_lower1, dtype=np.uint8)
        self.upper1 = np.array(hsv_upper1, dtype=np.uint8)
        self.lower2 = np.array(hsv_lower2, dtype=np.uint8)
        self.upper2 = np.array(hsv_upper2, dtype=np.uint8)
        self._log = get_logger("ROIFinder")

    def find(self, frame: np.ndarray) -> Optional[tuple]:
        """在画面中自动寻找数码管 ROI

        Returns:
            (x, y, w, h) 或 None
        """
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 红色掩膜
        mask1 = cv2.inRange(hsv, self.lower1, self.upper1)
        mask2 = cv2.inRange(hsv, self.lower2, self.upper2)
        mask = cv2.bitwise_or(mask1, mask2)

        # 大核闭运算 → 连接邻近红色区域（数码管段码之间）
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 查找轮廓
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            self._log.warning("未检测到红色区域")
            return None

        # 按面积排序，取最大的
        contours.sort(key=cv2.contourArea, reverse=True)

        for cnt in contours[:5]:
            x, y, cw, ch = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)

            # 过滤：面积太小
            if area < w * h * 0.01:
                continue

            # 过滤：宽高比（数字显示区域通常是宽 > 2倍高）
            if cw < ch * 1.5:
                continue

            # 过滤：太靠近边缘
            if x < 5 or y < 5 or x + cw > w - 5 or y + ch > h - 5:
                continue

            # 各方向扩展 5 像素确保包含完整数字
            x = max(0, x - 5)
            y = max(0, y - 5)
            cw = min(w - x, cw + 10)
            ch = min(h - y, ch + 10)

            self._log.info("自动定位 ROI: (%d, %d, %d, %d)", x, y, cw, ch)
            return (x, y, cw, ch)

        self._log.warning("未找到符合条件的数码管区域")
        return None

    def draw_debug(self, frame: np.ndarray, mask: np.ndarray = None):
        """生成调试画面（带红色掩膜叠加）"""
        debug = frame.copy()
        if mask is not None:
            mask_color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            mask_color[:, :, 2] = mask  # 红色通道
            debug = cv2.addWeighted(debug, 0.7, mask_color, 0.3, 0)
        return debug
