"""二维码扫描对话框 — 独立摄像头预览 + 实时 QR 检测

QR 数据格式（二选一）:
  JSON:          {"id":"WRENCH-001","std":100.0,"tol":5.0}
  竖线分隔:      WRENCH-001|100.0|5.0
"""

import json
import cv2
import numpy as np
from typing import Optional, Tuple
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QLineEdit, QFormLayout,
)
from utils.logger import get_logger


# ============================================================
# QR 数据解析
# ============================================================

def parse_qr_data(text: str) -> Optional[Tuple[str, float, float]]:
    """解析二维码文本，提取扳手ID、标准值、公差

    支持的格式:
      1. JSON:  {"id":"W-001","std":100,"tol":5}
      2. 竖线:  W-001|100.0|5.0
      3. 逗号:  W-001,100.0,5.0

    Returns:
        (wrench_id, standard_value, tolerance) 或 None
    """
    text = text.strip()
    if not text:
        return None

    # 1. JSON 格式
    if text.startswith("{"):
        try:
            data = json.loads(text)
            wid = str(data.get("id", ""))
            std = float(data.get("std", data.get("standard", 0)))
            tol = float(data.get("tol", data.get("tolerance", 0)))
            if wid and std > 0:
                return (wid, std, tol)
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    # 2. 分隔符格式（竖线优先，逗号后备）
    parts = None
    for sep in ("|", ","):
        if sep in text:
            parts = [p.strip() for p in text.split(sep)]
            break

    if parts and len(parts) >= 3:
        try:
            wid = parts[0]
            std = float(parts[1])
            tol = float(parts[2])
            if wid and std > 0:
                return (wid, std, tol)
        except (ValueError, IndexError):
            pass

    # 3. 以上都不匹配 → 当作纯扳手 ID 返回
    return (text, 0.0, 0.0) if text else None


# ============================================================
# 扫码线程
# ============================================================

class QrScanThread(QThread):
    """QR 码实时检测线程"""

    frame_ready = pyqtSignal(object)   # np.ndarray (带绘制叠加)
    code_found = pyqtSignal(str)        # 解码出的原始文本
    info_parsed = pyqtSignal(str, float, float)  # 解析后的三字段
    status = pyqtSignal(str)            # 状态文字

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

            # 隔帧检测 QR 码（找到后停止检测）
            if frame_count % 2 == 0 and not self._found:
                raw_text = self._detect_qr(detector, frame)
                if raw_text:
                    self._found = True
                    self.code_found.emit(raw_text)
                    parsed = parse_qr_data(raw_text)
                    if parsed:
                        self.info_parsed.emit(*parsed)

            # 画面叠加提示
            cv2.putText(frame, "QR Scanner", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            cv2.putText(frame, "Enter=确认  Esc=取消",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

            self.frame_ready.emit(frame)

        cap.release()
        self._log.info("扫码线程结束")

    def _detect_qr(self, detector, frame) -> Optional[str]:
        """在帧中检测 QR 码，返回解码文本或 None"""
        try:
            ok, decoded_info, points, _ = detector.detectAndDecodeMulti(frame)
            if ok and decoded_info:
                for info, pts in zip(decoded_info, points):
                    if info:
                        pts = pts.reshape((-1, 2)).astype(np.int32)
                        cv2.polylines(frame, [pts], True, (0, 255, 0), 2)
                        cv2.putText(frame, info, (pts[0][0], pts[0][1] - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        return info
        except (TypeError, AttributeError):
            try:
                ok, text, _ = detector.detectAndDecode(frame)
                if ok and text:
                    pts = detector.detect(frame)
                    if pts and len(pts[0]) > 0:
                        pts_arr = pts[0].reshape((-1, 2)).astype(np.int32)
                        cv2.polylines(frame, [pts_arr], True, (0, 255, 0), 2)
                        cv2.putText(frame, text, (pts_arr[0][0], pts_arr[0][1] - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    return text
            except Exception:
                pass
        return None

    def stop(self):
        """停止线程（非阻塞 — 仅设标志位，不等待）"""
        self.running = False

    def wait_for_stop(self, timeout_ms: int = 500):
        """等待线程结束（最多 timeout_ms 毫秒）
        
        Returns:
            True 表示线程已停止, False 表示超时
        """
        if self.isRunning():
            self.running = False
            return self.wait(timeout_ms)
        return True


# ============================================================
# 对话框
# ============================================================

_FIELD_STYLE = """
    QLineEdit {
        background: #0d1117; border: 1px solid #2d3a4a;
        border-radius: 4px; padding: 6px 10px; color: #e8eaed;
        font-size: 14px;
    }
    QLineEdit:focus { border-color: #f5a623; }
    QLabel { color: #8b949e; font-size: 13px; }
"""

class QrScanDialog(QDialog):
    """二维码扫描对话框 — 解析三字段并展示"""

    def __init__(self, device_id: int = 0, parent=None):
        super().__init__(parent)
        self._log = get_logger("QrScanDialog")

        # 解析结果
        self._wrench_id = ""
        self._standard_value = 0.0
        self._tolerance = 0.0

        self._setup_ui()

        self._scan_thread = QrScanThread(device_id)
        self._scan_thread.frame_ready.connect(self._on_frame)
        self._scan_thread.code_found.connect(self._on_code_found)
        self._scan_thread.info_parsed.connect(self._on_info_parsed)
        self._scan_thread.status.connect(self._on_status)
        self._scan_thread.start()

    def _setup_ui(self):
        self.setWindowTitle("二维码扫描")
        self.setMinimumSize(700, 620)
        self.setStyleSheet("""
            QDialog { background: #0d1117; }
            QLabel { color: #e8eaed; font-size: 14px; }
        """)

        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # ---- 预览画面 ----
        self._preview_label = QLabel()
        self._preview_label.setAlignment(Qt.AlignCenter)
        self._preview_label.setMinimumSize(640, 380)
        self._preview_label.setStyleSheet(
            "background: #000; border: 1px solid #2d3a4a; border-radius: 4px;")
        layout.addWidget(self._preview_label)

        # ---- 状态栏 ----
        self._status_label = QLabel("正在启动摄像头...")
        self._status_label.setAlignment(Qt.AlignCenter)
        self._status_label.setStyleSheet("""
            QLabel {
                background: #161b22; border: 1px solid #2d3a4a;
                border-radius: 4px; padding: 8px; font-size: 15px;
                font-weight: bold; color: #f5a623;
            }
        """)
        layout.addWidget(self._status_label)

        # ---- 解析结果三字段 ----
        form = QFormLayout()
        form.setSpacing(6)
        form.setContentsMargins(8, 4, 8, 4)

        self._id_input = QLineEdit()
        self._id_input.setReadOnly(True)
        self._id_input.setPlaceholderText("扫码后自动填入...")
        self._id_input.setStyleSheet(_FIELD_STYLE)
        form.addRow("🔧 扳手 ID:", self._id_input)

        self._std_input = QLineEdit()
        self._std_input.setReadOnly(True)
        self._std_input.setPlaceholderText("扫码后自动填入...")
        self._std_input.setStyleSheet(_FIELD_STYLE)
        form.addRow("📏 标准值 (N·m):", self._std_input)

        self._tol_input = QLineEdit()
        self._tol_input.setReadOnly(True)
        self._tol_input.setPlaceholderText("扫码后自动填入...")
        self._tol_input.setStyleSheet(_FIELD_STYLE)
        form.addRow("📊 公差 (%):", self._tol_input)

        layout.addLayout(form)

        # ---- 按钮 ----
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
        self._confirm_btn.clicked.connect(self.accept)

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

    # ---- 信号处理 ----

    def _on_frame(self, frame: np.ndarray):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        scaled = pixmap.scaled(self._preview_label.size(),
                               Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._preview_label.setPixmap(scaled)

    def _on_code_found(self, text: str):
        """QR 码原始文本已识别（仅记录日志）"""
        self._log.info("QR 码原始文本: %s", text)

    def _on_info_parsed(self, wid: str, std: float, tol: float):
        """三字段解析成功 → 填入 UI"""
        self._wrench_id = wid
        self._standard_value = std
        self._tolerance = tol

        self._id_input.setText(wid)
        self._std_input.setText(f"{std:.2f}" if std > 0 else "—")
        self._tol_input.setText(f"{tol:.1f}" if tol > 0 else "—")
        self._confirm_btn.setEnabled(True)

        detail = f"{wid} | {std} N·m | {tol}%"
        self._on_status(f"✅ 已识别: {detail}")
        self._log.info("QR 解析成功: %s", detail)

    def _on_status(self, text: str):
        self._status_label.setText(text)

    # ---- 生命周期 ----

    def reject(self):
        self._stop_thread()
        super().reject()

    def accept(self):
        self._stop_thread()
        super().accept()

    def _stop_thread(self):
        """安全停止扫描线程（非阻塞体验, 最多等待 300ms）"""
        if self._scan_thread:
            self._scan_thread.stop()
            self._scan_thread.wait_for_stop(300)
            self._scan_thread = None
            self._log.debug("扫描线程已停止")

    # ---- 公共接口 ----

    @property
    def result(self) -> str:
        return self._wrench_id

    @property
    def wrench_id(self) -> str:
        return self._wrench_id

    @property
    def standard_value(self) -> float:
        return self._standard_value

    @property
    def tolerance(self) -> float:
        return self._tolerance

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key_Return, Qt.Key_Enter):
            if self._confirm_btn.isEnabled():
                self.accept()
        elif key == Qt.Key_Escape:
            self.reject()
        else:
            super().keyPressEvent(event)
