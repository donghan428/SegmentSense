"""二维码扫描对话框 — 独立摄像头预览 + 实时 QR 检测"""

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QWidget, QFrame,
)
from utils.logger import get_logger


# ============================================================
# 扫码线程
# ============================================================

class QrScanThread(QThread):
    """QR 码实时检测线程"""

    frame_ready = pyqtSignal(object)  # np.ndarray (带绘制叠加)
    code_found = pyqtSignal(str)      # 解码出的文本
    status = pyqtSignal(str)          # 状态文字

    def __init__(self, device_id: int = 0):
        super().__init__()
        self.device_id = device_id
        self.running = False
        self._found = False
        self._log = get_logger("QrScanThread")

    def run(self):
        self.running = True
        self._log.info("扫码线程启动")

        cap = cv2.VideoCapture(self.device_id, cv2.CAP_MSMF)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.device_id)
        if not cap or not cap.isOpened():
            self.status.emit("无法打开摄像头")
            self.running = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        detector = cv2.QRCodeDetector()
        frame_count = 0
        self.status.emit("请对准二维码扫描")

        while self.running:
            ret, frame = cap.read()
            if not ret:
                self.msleep(10)
                continue

            frame_count += 1

            # 隔帧检测 QR 码（找到第一个后停止检测）
            if frame_count % 2 == 0 and not self._found:
                try:
                    # OpenCV 4.x QRCodeDetector.detectAndDecode
                    ok, decoded_info, points, _ = detector.detectAndDecodeMulti(frame)
                    if ok and decoded_info:
                        for info, pts in zip(decoded_info, points):
                            if info:
                                self._found = True
                                pts = pts.reshape((-1, 2)).astype(np.int32)
                                cv2.polylines(frame, [pts], True, (0, 255, 0), 2)
                                cv2.putText(frame, info, (pts[0][0], pts[0][1] - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                                self.code_found.emit(info)
                except (TypeError, AttributeError):
                    # 回退到单码 detectAndDecode
                    try:
                        ok, text, _ = detector.detectAndDecode(frame)
                        if ok and text:
                            self._found = True
                            # 绘制检测框
                            points = detector.detect(frame)
                            if points and len(points[0]) > 0:
                                pts = points[0].reshape((-1, 2)).astype(np.int32)
                                cv2.polylines(frame, [pts], True, (0, 255, 0), 2)
                                cv2.putText(frame, text, (pts[0][0], pts[0][1] - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            self.code_found.emit(text)
                    except Exception:
                        pass

            # 在画面显示扫码提示
            cv2.putText(frame, "QR Scanner", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            cv2.putText(frame, "Press Enter to confirm / Esc to cancel",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

            self.frame_ready.emit(frame)

        cap.release()
        self._log.info("扫码线程结束")

    def stop(self):
        self.running = False
        self.wait(2000)


# ============================================================
# 对话框
# ============================================================

class QrScanDialog(QDialog):
    """二维码扫描对话框"""

    def __init__(self, device_id: int = 0, parent=None):
        super().__init__(parent)
        self._log = get_logger("QrScanDialog")
        self._device_id = device_id
        self._result = ""
        self._setup_ui()

        # 扫码线程
        self._scan_thread = QrScanThread(device_id)
        self._scan_thread.frame_ready.connect(self._on_frame)
        self._scan_thread.code_found.connect(self._on_code_found)
        self._scan_thread.status.connect(self._on_status)
        self._scan_thread.start()

    def _setup_ui(self):
        self.setWindowTitle("二维码扫描")
        self.setMinimumSize(700, 550)
        self.setStyleSheet("""
            QDialog { background: #0d1117; }
            QLabel { color: #e8eaed; font-size: 14px; }
        """)

        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # 预览画面
        self._preview_label = QLabel()
        self._preview_label.setAlignment(Qt.AlignCenter)
        self._preview_label.setMinimumSize(640, 420)
        self._preview_label.setStyleSheet("background: #000; border: 1px solid #2d3a4a; border-radius: 4px;")
        layout.addWidget(self._preview_label)

        # 状态栏
        self._status_label = QLabel("正在启动摄像头...")
        self._status_label.setAlignment(Qt.AlignCenter)
        self._status_label.setStyleSheet("""
            QLabel {
                background: #161b22; border: 1px solid #2d3a4a;
                border-radius: 4px; padding: 8px; font-size: 15px;
                font-weight: bold;
            }
        """)
        layout.addWidget(self._status_label)

        # 结果编辑行
        result_layout = QHBoxLayout()
        result_layout.setSpacing(8)
        result_layout.addWidget(QLabel("识别结果:"))

        self._result_input = QLabel("")
        self._result_input.setStyleSheet("""
            background: #0d1117; border: 1px solid #1e2a3a;
            border-radius: 4px; padding: 6px 10px; color: #f5a623;
            font-size: 16px; font-weight: bold;
        """)
        result_layout.addWidget(self._result_input, 1)
        layout.addLayout(result_layout)

        # 按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        self._confirm_btn = QPushButton("确认 ✓")
        self._confirm_btn.setEnabled(False)
        self._confirm_btn.setStyleSheet("""
            QPushButton {
                background: #1b6b3a; color: #fff; border: none;
                border-radius: 6px; padding: 10px 28px;
                font-size: 14px; font-weight: bold;
            }
            QPushButton:hover { background: #238b4e; }
            QPushButton:disabled { background: #1e2a3a; color: #555; }
        """)
        self._confirm_btn.clicked.connect(self._on_confirm)

        self._cancel_btn = QPushButton("取消 ✕")
        self._cancel_btn.setStyleSheet("""
            QPushButton {
                background: #3d1a1a; color: #fff; border: none;
                border-radius: 6px; padding: 10px 28px;
                font-size: 14px; font-weight: bold;
            }
            QPushButton:hover { background: #5a2828; }
        """)
        self._cancel_btn.clicked.connect(self.reject)

        btn_layout.addWidget(self._confirm_btn)
        btn_layout.addWidget(self._cancel_btn)
        layout.addLayout(btn_layout)

        self.setLayout(layout)

    def _on_frame(self, frame: np.ndarray):
        """更新预览画面"""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        # 自适应缩放
        scaled = pixmap.scaled(self._preview_label.size(),
                               Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._preview_label.setPixmap(scaled)

    def _on_code_found(self, text: str):
        """QR 码识别成功"""
        if not self._result:
            self._result = text
            self._result_input.setText(text)
            self._confirm_btn.setEnabled(True)
            self._on_status(f"已识别: {text}")
            self._log.info("QR 码识别: %s", text)

    def _on_status(self, text: str):
        self._status_label.setText(text)

    def _on_confirm(self):
        """确认结果"""
        self.accept()

    def reject(self):
        self._stop()
        super().reject()

    def accept(self):
        self._stop()
        super().accept()

    def _stop(self):
        if self._scan_thread:
            self._scan_thread.stop()
            self._scan_thread = None

    @property
    def result(self) -> str:
        return self._result

    def keyPressEvent(self, event):
        """键盘快捷键"""
        key = event.key()
        if key == Qt.Key_Return or key == Qt.Key_Enter:
            if self._confirm_btn.isEnabled():
                self._on_confirm()
        elif key == Qt.Key_Escape:
            self.reject()
        else:
            super().keyPressEvent(event)
