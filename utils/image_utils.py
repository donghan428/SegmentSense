"""图像通用工具函数"""

import cv2
import numpy as np


def overlay_text(
    frame: np.ndarray,
    text: str,
    position: tuple = (10, 30),
    color: tuple = (0, 255, 0),
    scale: float = 0.7,
    thickness: int = 2,
) -> np.ndarray:
    """在画面上叠加文字"""
    result = frame.copy()
    cv2.putText(result, text, position, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)
    return result


def draw_roi_rect(frame: np.ndarray, roi: tuple, color=(255, 0, 0), thickness=2):
    """在画面上绘制 ROI 矩形框"""
    x, y, w, h = roi
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)


def draw_peak_text(frame: np.ndarray, value: float, roi: tuple, color=(0, 255, 0)):
    """在 ROI 下方叠加识别的扭矩值"""
    x, y, w, h = roi
    text = f"{value:.1f} N·m"
    cv2.putText(frame, text, (x, y + h + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)


def resize_to_fit(frame: np.ndarray, max_width: int, max_height: int) -> np.ndarray:
    """等比例缩放至指定尺寸内"""
    h, w = frame.shape[:2]
    scale = min(max_width / w, max_height / h, 1.0)
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return frame


def auto_brightness(frame: np.ndarray) -> np.ndarray:
    """自动亮度均衡（CLAHE）"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)
