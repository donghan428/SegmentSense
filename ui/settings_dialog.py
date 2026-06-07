"""系统设置对话框 — 暗色工业风重设计"""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QLineEdit, QPushButton, QComboBox, QCheckBox, QSpinBox,
    QDoubleSpinBox, QTabWidget, QWidget, QFormLayout,
    QFileDialog, QMessageBox, QDialogButtonBox,
)
from config.config_manager import ConfigManager


# 复用暗色样式常量
STYLE_GROUPBOX = """
    QGroupBox {
        font-size: 11px; font-weight: 600;
        color: #8b949e;
        border: 1px solid #2d3a4a;
        border-radius: 8px;
        margin-top: 12px;
        padding: 16px 12px 12px 12px;
        background: #161b22;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 6px;
    }
"""

STYLE_INPUT = """
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
        padding: 6px 10px;
        border: 1px solid #2d3a4a;
        border-radius: 6px;
        background: #0d1117;
        color: #e8eaed;
        font-size: 13px;
        selection-background-color: #f5a623;
    }
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
        border-color: #f5a623;
    }
"""

STYLE_BUTTON = """
    QPushButton {
        background: #1e2a3a;
        color: #c9d1d9;
        font-size: 12px;
        padding: 6px 14px;
        border: 1px solid #2d3a4a;
        border-radius: 6px;
    }
    QPushButton:hover {
        background: #2d3a4a;
        border-color: #f5a623;
    }
    QPushButton:pressed {
        background: #0d1117;
    }
"""

STYLE_CHECKBOX = """
    QCheckBox {
        color: #8b949e;
        font-size: 11px;
        spacing: 6px;
    }
    QCheckBox::indicator {
        width: 16px;
        height: 16px;
        border: 1px solid #2d3a4a;
        border-radius: 3px;
        background: #0d1117;
    }
    QCheckBox::indicator:checked {
        background: #f5a623;
        border-color: #f5a623;
    }
"""


class SettingsDialog(QDialog):
    """系统设置对话框 (Redesigned)"""

    def __init__(self, config: ConfigManager, parent=None):
        super().__init__(parent)
        self.config = config
        self.setWindowTitle("系统设置")
        self.setMinimumWidth(520)
        self.setStyleSheet("""
            QDialog {
                background: #0d1117;
            }
            QLabel {
                color: #8b949e;
                font-size: 11px;
            }
            QTabWidget::pane {
                background: #161b22;
                border: 1px solid #2d3a4a;
                border-radius: 8px;
                padding: 8px;
            }
            QTabBar::tab {
                background: #1e2a3a;
                color: #8b949e;
                padding: 8px 22px;
                margin-right: 2px;
                border: 1px solid #2d3a4a;
                border-bottom: none;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                font-size: 12px;
            }
            QTabBar::tab:selected {
                background: #161b22;
                color: #f5a623;
                border-bottom: 1px solid #161b22;
            }
            QTabBar::tab:hover:!selected {
                background: #2d3a4a;
            }
            QDialogButtonBox QPushButton {
                background: #1e2a3a;
                color: #c9d1d9;
                font-size: 12px;
                padding: 8px 20px;
                border: 1px solid #2d3a4a;
                border-radius: 6px;
                min-width: 80px;
            }
            QDialogButtonBox QPushButton:hover {
                background: #2d3a4a;
                border-color: #f5a623;
            }
        """)

        self._setup_ui()
        self._load_config()

    def _setup_ui(self):
        layout = QVBoxLayout()
        layout.setSpacing(12)

        tabs = QTabWidget()

        # === 摄像头/帧源 ===
        camera_tab = QWidget()
        cam_layout = QFormLayout()
        cam_layout.setSpacing(10)
        cam_layout.setContentsMargins(12, 12, 12, 12)

        self.source_type = QComboBox()
        self.source_type.addItems(["video", "camera"])
        self.source_type.setStyleSheet(STYLE_INPUT)
        cam_layout.addRow("帧源类型:", self.source_type)

        self.video_path = QLineEdit()
        self.video_path.setPlaceholderText("视频文件路径")
        self.video_path.setStyleSheet(STYLE_INPUT)
        browse_video = QPushButton("浏览...")
        browse_video.setStyleSheet(STYLE_BUTTON)
        browse_video.clicked.connect(self._browse_video)
        vp_row = QHBoxLayout()
        vp_row.addWidget(self.video_path)
        vp_row.addWidget(browse_video)
        cam_layout.addRow("视频文件:", vp_row)

        self.video_loop = QCheckBox("循环播放")
        self.video_loop.setStyleSheet(STYLE_CHECKBOX)
        cam_layout.addRow("", self.video_loop)

        self.camera_id = QSpinBox()
        self.camera_id.setRange(0, 10)
        self.camera_id.setStyleSheet(STYLE_INPUT)
        cam_layout.addRow("摄像头 ID:", self.camera_id)

        self.cam_width = QComboBox()
        self.cam_width.addItems(["640", "1280", "1920"])
        self.cam_width.setStyleSheet(STYLE_INPUT)
        cam_layout.addRow("宽度:", self.cam_width)

        self.cam_height = QComboBox()
        self.cam_height.addItems(["480", "720", "1080"])
        self.cam_height.setStyleSheet(STYLE_INPUT)
        cam_layout.addRow("高度:", self.cam_height)

        self.cam_fps = QComboBox()
        self.cam_fps.addItems(["15", "30", "60"])
        self.cam_fps.setStyleSheet(STYLE_INPUT)
        cam_layout.addRow("FPS:", self.cam_fps)

        self.cam_exposure = QSpinBox()
        self.cam_exposure.setRange(-10, 10)
        self.cam_exposure.setValue(-5)
        self.cam_exposure.setStyleSheet(STYLE_INPUT)
        cam_layout.addRow("手动曝光:", self.cam_exposure)

        camera_tab.setLayout(cam_layout)
        tabs.addTab(camera_tab, "摄像头")

        # === 识别参数 ===
        ocr_tab = QWidget()
        ocr_layout = QFormLayout()
        ocr_layout.setSpacing(10)
        ocr_layout.setContentsMargins(12, 12, 12, 12)

        self.ocr_method = QComboBox()
        self.ocr_method.addItems(["seven_segment", "template", "dual"])
        self.ocr_method.setStyleSheet(STYLE_INPUT)
        ocr_layout.addRow("识别方法:", self.ocr_method)

        self.antiflicker_frames = QSpinBox()
        self.antiflicker_frames.setRange(1, 10)
        self.antiflicker_frames.setValue(4)
        self.antiflicker_frames.setStyleSheet(STYLE_INPUT)
        ocr_layout.addRow("抗频闪帧数:", self.antiflicker_frames)

        self.segment_threshold = QDoubleSpinBox()
        self.segment_threshold.setRange(0.1, 0.9)
        self.segment_threshold.setSingleStep(0.05)
        self.segment_threshold.setValue(0.3)
        self.segment_threshold.setStyleSheet(STYLE_INPUT)
        ocr_layout.addRow("段码阈值:", self.segment_threshold)

        ocr_tab.setLayout(ocr_layout)
        tabs.addTab(ocr_tab, "识别")

        # === 峰值检测 ===
        peak_tab = QWidget()
        peak_layout = QFormLayout()
        peak_layout.setSpacing(10)
        peak_layout.setContentsMargins(12, 12, 12, 12)

        self.min_torque = QDoubleSpinBox()
        self.min_torque.setRange(0.1, 100)
        self.min_torque.setValue(5.0)
        self.min_torque.setStyleSheet(STYLE_INPUT)
        peak_layout.addRow("最小有效扭矩:", self.min_torque)

        self.timeout = QSpinBox()
        self.timeout.setRange(5, 60)
        self.timeout.setValue(20)
        self.timeout.setStyleSheet(STYLE_INPUT)
        peak_layout.addRow("超时 (秒):", self.timeout)

        self.decline_ratio = QDoubleSpinBox()
        self.decline_ratio.setRange(0.9, 1.0)
        self.decline_ratio.setSingleStep(0.01)
        self.decline_ratio.setValue(0.98)
        self.decline_ratio.setStyleSheet(STYLE_INPUT)
        peak_layout.addRow("下降阈值:", self.decline_ratio)

        peak_tab.setLayout(peak_layout)
        tabs.addTab(peak_tab, "峰值检测")

        # === 保存 ===
        save_tab = QWidget()
        save_layout = QFormLayout()
        save_layout.setSpacing(10)
        save_layout.setContentsMargins(12, 12, 12, 12)

        self.save_screenshots = QCheckBox("保存峰值截图")
        self.save_screenshots.setChecked(True)
        self.save_screenshots.setStyleSheet(STYLE_CHECKBOX)
        save_layout.addRow("", self.save_screenshots)

        self.screenshot_dir = QLineEdit()
        self.screenshot_dir.setStyleSheet(STYLE_INPUT)
        browse_ss = QPushButton("浏览...")
        browse_ss.setStyleSheet(STYLE_BUTTON)
        browse_ss.clicked.connect(self._browse_screenshot_dir)
        ss_row = QHBoxLayout()
        ss_row.addWidget(self.screenshot_dir)
        ss_row.addWidget(browse_ss)
        save_layout.addRow("截图目录:", ss_row)

        self.db_path = QLineEdit()
        self.db_path.setStyleSheet(STYLE_INPUT)
        browse_db = QPushButton("浏览...")
        browse_db.setStyleSheet(STYLE_BUTTON)
        browse_db.clicked.connect(self._browse_db)
        db_row = QHBoxLayout()
        db_row.addWidget(self.db_path)
        db_row.addWidget(browse_db)
        save_layout.addRow("数据库:", db_row)

        save_tab.setLayout(save_layout)
        tabs.addTab(save_tab, "保存")

        layout.addWidget(tabs)

        # 按钮
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults
        )
        buttons.accepted.connect(self._on_ok)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self._on_restore)
        layout.addWidget(buttons)

        self.setLayout(layout)

    def _load_config(self):
        cfg = self.config.get_all()

        fs = cfg.get("frame_source", {})
        self.source_type.setCurrentText(fs.get("type", "video"))
        self.video_path.setText(fs.get("video_path", ""))
        self.video_loop.setChecked(fs.get("video_loop", True))
        cam = fs.get("camera", {})
        self.camera_id.setValue(cam.get("device_id", 0))
        self.cam_width.setCurrentText(str(cam.get("width", 1280)))
        self.cam_height.setCurrentText(str(cam.get("height", 720)))
        self.cam_fps.setCurrentText(str(cam.get("fps", 30)))
        self.cam_exposure.setValue(cam.get("manual_exposure", -5))

        ocr = cfg.get("ocr", {})
        self.ocr_method.setCurrentText(ocr.get("method", "dual"))
        self.antiflicker_frames.setValue(ocr.get("antiflicker_frames", 4))
        self.segment_threshold.setValue(ocr.get("segment_threshold", 0.3))

        pd = cfg.get("peak_detection", {})
        self.min_torque.setValue(pd.get("min_valid_torque", 5.0))
        self.timeout.setValue(int(pd.get("timeout", 20)))
        self.decline_ratio.setValue(pd.get("decline_ratio", 0.98))

        sv = cfg.get("save", {})
        self.save_screenshots.setChecked(sv.get("screenshots", True))
        self.screenshot_dir.setText(sv.get("screenshot_dir", ""))
        self.db_path.setText(sv.get("database_path", ""))

    def _save_config(self):
        self.config.set(self.source_type.currentText(), "frame_source", "type")
        self.config.set(self.video_path.text(), "frame_source", "video_path")
        self.config.set(self.video_loop.isChecked(), "frame_source", "video_loop")
        self.config.set(self.camera_id.value(), "frame_source", "camera", "device_id")
        self.config.set(int(self.cam_width.currentText()), "frame_source", "camera", "width")
        self.config.set(int(self.cam_height.currentText()), "frame_source", "camera", "height")
        self.config.set(int(self.cam_fps.currentText()), "frame_source", "camera", "fps")
        self.config.set(self.cam_exposure.value(), "frame_source", "camera", "manual_exposure")

        self.config.set(self.ocr_method.currentText(), "ocr", "method")
        self.config.set(self.antiflicker_frames.value(), "ocr", "antiflicker_frames")
        self.config.set(self.segment_threshold.value(), "ocr", "segment_threshold")

        self.config.set(self.min_torque.value(), "peak_detection", "min_valid_torque")
        self.config.set(self.timeout.value(), "peak_detection", "timeout")
        self.config.set(self.decline_ratio.value(), "peak_detection", "decline_ratio")

        self.config.set(self.save_screenshots.isChecked(), "save", "screenshots")
        self.config.set(self.screenshot_dir.text(), "save", "screenshot_dir")
        self.config.set(self.db_path.text(), "save", "database_path")

    def _on_ok(self):
        self._save_config()
        self.config.save()
        self.accept()

    def _on_restore(self):
        from config.config_manager import DEFAULT_CONFIG
        reply = QMessageBox.question(self, "恢复默认",
                                     "确定恢复所有设置为默认值？",
                                     QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            cfg = ConfigManager()
            cfg._config = dict(DEFAULT_CONFIG)
            self._load_config()

    def _browse_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择测试视频", "", "视频文件 (*.mp4 *.avi *.mov *.mkv)")
        if path:
            self.video_path.setText(path)

    def _browse_screenshot_dir(self):
        path = QFileDialog.getExistingDirectory(self, "选择截图目录")
        if path:
            self.screenshot_dir.setText(path)

    def _browse_db(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "选择数据库文件", "", "SQLite (*.db)")
        if path:
            self.db_path.setText(path)
