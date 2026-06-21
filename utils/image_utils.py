"""图像通用工具函数"""

import cv2
import numpy as np


def resize_to_fit(frame: np.ndarray, max_width: int, max_height: int) -> np.ndarray:
    """等比例缩放至指定尺寸内"""
    h, w = frame.shape[:2]
    scale = min(max_width / w, max_height / h, 1.0)
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return frame
