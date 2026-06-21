"""ROI 定位器 — 基于红色 HSV 掩膜快速定位数码管区域

设计原则:
  - 用颜色快速找到 ROI, 找到后直接锁定, 不做每帧跟踪
  - 只有显式调用 find() 或 reset() 时才会重新搜索
  - 不消耗 CPU 在无意义的跟踪上, 所有算力用于识别
"""

import cv2
import numpy as np
from typing import Optional
from utils.logger import get_logger


class ROIFinder:
    """红色数码管区域定位器（一次性定位，不跟踪）"""

    def __init__(self):
        self._log = get_logger("ROIFinder")
        self._roi = None

    def find(self, frame: np.ndarray) -> Optional[tuple]:
        """基于红色 HSV 掩膜搜索数码管区域

        Args:
            frame: BGR 帧

        Returns:
            (x, y, w, h) 或 None
        """
        if frame is None or frame.size == 0:
            return self._roi

        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 标准红色范围
        lower1 = np.array([0, 50, 50], dtype=np.uint8)
        upper1 = np.array([10, 255, 255], dtype=np.uint8)
        lower2 = np.array([165, 50, 50], dtype=np.uint8)
        upper2 = np.array([180, 255, 255], dtype=np.uint8)
        mask1 = cv2.inRange(hsv, lower1, upper1)
        mask2 = cv2.inRange(hsv, lower2, upper2)
        mask = cv2.bitwise_or(mask1, mask2)

        # 如果红色太少, 扩大范围
        if np.sum(mask > 0) < h * w * 0.0005:
            lower1 = np.array([0, 20, 20], dtype=np.uint8)
            upper1 = np.array([20, 255, 255], dtype=np.uint8)
            lower2 = np.array([155, 20, 20], dtype=np.uint8)
            upper2 = np.array([180, 255, 255], dtype=np.uint8)
            mask1 = cv2.inRange(hsv, lower1, upper1)
            mask2 = cv2.inRange(hsv, lower2, upper2)
            mask = cv2.bitwise_or(mask1, mask2)

        # 闭运算连接邻近段码
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None

        # 按面积排序, 取最大轮廓
        cnts = list(cnts)
        cnts.sort(key=cv2.contourArea, reverse=True)

        for cnt in cnts:
            x, y, cw, ch = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            if area < max(h * w * 0.001, 50):
                continue
            if cw < ch * 0.3 or cw > ch * 8:
                continue
            if x < 2 or y < 2 or x + cw > w - 2 or y + ch > h - 2:
                continue

            # 扩展边界 15%
            px = int(cw * 0.15)
            py = int(ch * 0.20)
            fx = max(0, x - px)
            fy = max(0, y - py)
            fw = min(w - fx, cw + px * 2)
            fh = min(h - fy, ch + py * 2)
            self._roi = (fx, fy, fw, fh)
            self._log.info("ROI 已定位: (%d, %d, %d, %d)", fx, fy, fw, fh)
            return self._roi

        return None

    def set_roi(self, roi: tuple):
        """手动设置 ROI"""
        self._roi = roi
        self._log.info("ROI 已设置: %s", roi)

    def get_roi(self) -> Optional[tuple]:
        return self._roi

    def reset(self):
        """清除 ROI, 允许重新检测"""
        self._roi = None
        self._log.info("ROI 已清除")
