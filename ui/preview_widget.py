"""摄像头/视频预览控件 — 带 ROI 叠加、识别结果叠加"""

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread, QMutex
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel


class PreviewWidget(QWidget):
    """视频预览控件

    功能:
    - 显示实时画面/视频文件
    - 叠加 ROI 矩形框
    - 叠加当前识别扭矩值
    - 鼠标框选 ROI（配置模式）
    支持自动缩放适应控件大小。
    """

    # 信号：ROI 被框选
    roi_selected = pyqtSignal(tuple)
    # 信号：鼠标坐标（ROI 配置用）
    mouse_position = pyqtSignal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 300)

        self._image_label = QLabel(self)
        self._image_label.setAlignment(Qt.AlignCenter)
        self._image_label.setStyleSheet("background-color: #000000;")

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._image_label)
        self.setLayout(layout)

        # 状态
        self._current_pixmap = None
        self._roi = None  # (x, y, w, h) 在原图坐标
        self._torque_text = ""
        self._torque_color = (0, 255, 0)

        # ROI 框选模式
        self._roi_mode = False
        self._drag_start = None
        self._drag_end = None

        self.setMouseTracking(True)

    def update_frame(self, frame: np.ndarray):
        """更新画面（由工作线程调用）"""
        if frame is None or frame.size == 0:
            return

        # 在原图上叠加标注
        display = frame.copy()

        # ROI 框 — 绿色，带"ROI"标签
        if self._roi is not None:
            x, y, w, h = self._roi
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
            # 绘制半透明填充
            overlay = display.copy()
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), -1)
            cv2.addWeighted(overlay, 0.06, display, 0.94, 0, display)
            # ROI 标签
            cv2.putText(display, "ROI", (x + 4, y + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

        # 扭矩值
        if self._torque_text:
            if self._roi is not None:
                tx, ty = self._roi[0], self._roi[1] + self._roi[3] + 25
            else:
                tx, ty = 10, 30
            r, g, b = self._torque_color
            cv2.putText(display, self._torque_text, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (b, g, r), 2, cv2.LINE_AA)

        # ROI 拖拽预览
        if self._drag_start and self._drag_end:
            x1, y1 = self._drag_start
            x2, y2 = self._drag_end
            cv2.rectangle(display,
                          (min(x1, x2), min(y1, y2)),
                          (max(x1, x2), max(y1, y2)),
                          (0, 255, 255), 1)

        # 转换为 QPixmap
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)

        # 等比例缩放适配控件
        pixmap = QPixmap.fromImage(qimg)
        scaled = pixmap.scaled(self._image_label.size(),
                               Qt.KeepAspectRatio,
                               Qt.SmoothTransformation)
        self._image_label.setPixmap(scaled)
        self._current_pixmap = pixmap

    def set_roi(self, roi: tuple):
        """设置 ROI 显示"""
        self._roi = roi

    def set_torque(self, text: str, color: str = "green"):
        """设置扭矩文字显示"""
        self._torque_text = text
        color_map = {"green": (0, 255, 0), "red": (0, 0, 255),
                     "yellow": (0, 255, 255), "white": (255, 255, 255)}
        self._torque_color = color_map.get(color, (0, 255, 0))

    def set_roi_mode(self, enabled: bool):
        """切换 ROI 框选模式"""
        self._roi_mode = enabled
        if enabled:
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.ArrowCursor)
            self._drag_start = None
            self._drag_end = None

    def clear(self):
        """清空画面"""
        self._image_label.clear()
        self._current_pixmap = None
        self._torque_text = ""

    # ---- 鼠标事件 ----
    def mousePressEvent(self, event):
        if self._roi_mode and event.button() == Qt.LeftButton:
            pos = self._widget_to_image_coords(event.pos())
            if pos:
                self._drag_start = pos

    def mouseMoveEvent(self, event):
        if self._roi_mode and self._drag_start:
            pos = self._widget_to_image_coords(event.pos())
            if pos:
                self._drag_end = pos
        # 发射鼠标坐标（用于状态栏显示）
        pos = self._widget_to_image_coords(event.pos())
        if pos:
            self.mouse_position.emit(pos[0], pos[1])

    def mouseReleaseEvent(self, event):
        if self._roi_mode and self._drag_start and event.button() == Qt.LeftButton:
            pos = self._widget_to_image_coords(event.pos())
            if pos:
                self._drag_end = pos
                x1, y1 = self._drag_start
                x2, y2 = self._drag_end
                roi = (min(x1, x2), min(y1, y2),
                       abs(x2 - x1), abs(y2 - y1))
                if roi[2] > 20 and roi[3] > 10:  # 最小尺寸过滤
                    self.roi_selected.emit(roi)
            self._drag_start = None
            self._drag_end = None

    def _widget_to_image_coords(self, widget_pos) -> tuple:
        """将控件坐标转换为图像坐标"""
        if self._current_pixmap is None:
            return None
        label_size = self._image_label.size()
        pix_size = self._current_pixmap.size()

        # 计算图像在 label 中的偏移（居中）
        x_off = max(0, (label_size.width() - pix_size.width()) // 2)
        y_off = max(0, (label_size.height() - pix_size.height()) // 2)

        # 控件坐标 → 图像坐标
        ix = widget_pos.x() - x_off
        iy = widget_pos.y() - y_off

        # 缩放比例
        if pix_size.width() > 0 and pix_size.height() > 0:
            scale_x = self._current_pixmap.width() / pix_size.width()
            scale_y = self._current_pixmap.height() / pix_size.height()
            ix = int(ix * scale_x)
            iy = int(iy * scale_y)

        img_w = self._current_pixmap.width()
        img_h = self._current_pixmap.height()
        if 0 <= ix < img_w and 0 <= iy < img_h:
            return (ix, iy)
        return None
