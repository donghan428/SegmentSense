"""主窗口 — V3：左上下(预览+图表) | 右(全数据面板) | 大字体、视觉平衡"""

import time
import numpy as np
from queue import Queue, Empty
from pathlib import Path
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QFont, QColor, QFontDatabase
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QSplitter, QStatusBar, QLabel, QMessageBox, QAction,
    QApplication, QFrame, QPushButton, QDialog,
)

from config.config_manager import ConfigManager
from frame_source import VideoFileSource, CameraSource
from processing import ImagePipeline, ROIFinder
from peak_detection import PeakDetector, DetectionResult, DetectorState
from data import Database, WrenchDB, CalibrationDB, ScreenshotManager
from audio import AudioFeedback
from utils.logger import setup_logging, get_logger
from .preview_widget import PreviewWidget
from .calibration_panel import CalibrationPanel
from .settings_dialog import SettingsDialog
from .history_dialog import HistoryDialog
from .qr_scanner import QrScanDialog


# ============================================================
# 工作线程
# ============================================================

class CaptureWorker(QThread):
    error = pyqtSignal(str)

    def __init__(self, frame_source, queue: Queue):
        super().__init__()
        self.source = frame_source
        self.queue = queue
        self.running = False
        self._log = get_logger("CaptureWorker")

    def run(self):
        self.running = True
        self._log.info("采集线程启动")
        if not self.source.open():
            self.error.emit("无法打开摄像头或视频文件，请检查连接")
            self.running = False
            return

        while self.running:
            ret, frame = self.source.read()
            if not ret:
                self.msleep(10)
                continue
            ts = time.time()
            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except Empty:
                    pass
            self.queue.put((frame, ts))

        self.source.release()
        self._log.info("采集线程结束")

    def stop(self):
        self.running = False
        self.wait(2000)


class PreviewCaptureWorker(QThread):
    """预览用采集线程 — 仅捕获帧并推送至预览，不含处理逻辑"""

    frame_ready = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, frame_source):
        super().__init__()
        self.source = frame_source
        self.running = False
        self._frame_count = 0
        self._log = get_logger("PreviewCaptureWorker")

    def run(self):
        self.running = True
        self._log.info("预览采集线程启动")
        if not self.source.open():
            self.error.emit("无法打开摄像头或视频文件，请检查连接")
            self.running = False
            return

        while self.running:
            ret, frame = self.source.read()
            if not ret:
                self.msleep(10)
                continue
            # 每 3 帧发射一次，减少 GUI 负载
            self._frame_count += 1
            if self._frame_count % 3 == 0:
                self.frame_ready.emit(frame)

        self.source.release()
        self._log.info("预览采集线程结束")

    def stop(self):
        self.running = False
        self.wait(2000)


class ProcessingWorker(QThread):
    frame_ready = pyqtSignal(object)
    torque_update = pyqtSignal(float, float)
    peak_update = pyqtSignal(float, float)
    peak_locked = pyqtSignal(float, float)
    state_change = pyqtSignal(str)
    error = pyqtSignal(str)
    recognition_failed = pyqtSignal()

    def __init__(self, queue, pipeline, peak_detector, config):
        super().__init__()
        self.queue = queue
        self.pipeline = pipeline
        self.detector = peak_detector
        self.config = config
        self.running = False
        self._log = get_logger("ProcessingWorker")

    def run(self):
        self.running = True
        self._log.info("处理线程启动")
        fc = 0
        while self.running:
            try:
                frame, ts = self.queue.get(timeout=0.1)
            except Empty:
                continue
            try:
                result, _ = self.pipeline.process_frame(frame)
                fc += 1
                if fc % 3 == 0:
                    self.frame_ready.emit(frame)
                det = self.detector.feed(result.torque, ts)
                if result.torque is not None:
                    self.torque_update.emit(result.torque, ts)
                self.peak_update.emit(det.peak, ts)
                if det.locked:
                    self.peak_locked.emit(det.peak, det.timestamp)
                if self.detector.consecutive_failures >= 10:
                    self.recognition_failed.emit()
            except Exception as e:
                self._log.exception("处理异常: %s", e)
                self.error.emit(str(e))
        self._log.info("处理线程结束")

    def stop(self):
        self.running = False
        self.wait(2000)


# ============================================================
# 主窗口
# ============================================================

class MainWindow(QMainWindow):
    """SegmentSense V3 — 均衡布局 + 舒适字体"""

    def __init__(self):
        super().__init__()
        self._log = get_logger("MainWindow")

        # 基础字号提升
        font = QFontDatabase.systemFont(QFontDatabase.GeneralFont)
        font.setPointSize(10)
        QApplication.setFont(font)

        # 配置
        self.config = ConfigManager()
        self.db = Database(self.config.get("save", "database_path", default="data/database.db"))
        self.wrench_db = WrenchDB(self.db)
        self.calibration_db = CalibrationDB(self.db)
        self.screenshot_mgr = ScreenshotManager(
            base_dir=self.config.get("save", "screenshot_dir", default="data/screenshots"),
            enabled=self.config.get("save", "screenshots", default=True),
        )

        # 音频
        self.audio = AudioFeedback(
            enabled=self.config.get("audio", "enabled", default=True),
            volume=self.config.get("audio", "volume", default=80),
            rate=self.config.get("audio", "rate", default=0),
        )

        # 图像处理
        self.pipeline = ImagePipeline(self.config.get_all())
        self.roi_finder = ROIFinder()
        self.peak_detector = PeakDetector(self.config.get_all())

        self.frame_source = None

        # 线程
        self.capture_thread = None
        self.processing_thread = None
        self._preview_thread = None
        self.frame_queue = Queue(maxsize=2)

        # 状态
        self._current_seq = 0
        self._test_round = 0
        self._session_id = None
        self._peaks = []
        self._calibrating = False
        self._current_wrench_id = ""
        self._current_standard = 0.0
        self._current_tolerance = 0.0

        self._setup_ui()
        self._setup_menu()
        self._connect_signals()
        self._init_frame_source()
        self._start_preview()
        self._update_status("就绪")

        self._ui_timer = QTimer()
        self._ui_timer.timeout.connect(self._update_ui_state)
        self._ui_timer.start(100)

        self._log.info("SegmentSense V3 初始化完成")

    # ============================================================
    # 帧源
    # ============================================================
    def _init_frame_source(self):
        cfg = self.config
        fs_type = cfg.get("frame_source", "type", default="video")
        try:
            if fs_type == "camera":
                cam = cfg.get("frame_source", "camera", default={})
                self.frame_source = CameraSource(
                    device_id=cam.get("device_id", 0),
                    width=cam.get("width", 1280),
                    height=cam.get("height", 720),
                    fps=cam.get("fps", 30),
                    exposure=cam.get("manual_exposure", -5),
                )
            else:
                path = cfg.get("frame_source", "video_path", default="data/test_calibration.mp4")
                loop = cfg.get("frame_source", "video_loop", default=True)
                self.frame_source = VideoFileSource(path=path, loop=loop)
        except Exception as e:
            self._log.error("帧源创建失败: %s", e)
            self._status_bar.showMessage(f"帧源初始化失败: {e}", 5000)
            return

        # 帧源信息标签
        if hasattr(self, '_frame_info'):
            if fs_type == "camera":
                cid = cfg.get("frame_source", "camera", "device_id", default=0)
                self._frame_info.setText(f"📷 摄像头 #{cid}")
            else:
                p = cfg.get("frame_source", "video_path", default="")
                self._frame_info.setText(f"🎞 {Path(p).name if p else '未选择'}")

        # ROI
        if cfg.get("roi", "mode", default="manual") == "manual":
            roi = cfg.get("roi", "manual_rect", default=None)
            if roi and len(roi) == 4:
                self.pipeline.set_roi(tuple(roi))
                self._preview.set_roi(tuple(roi))

    # ============================================================
    # UI 构建
    # ============================================================
    def _setup_ui(self):
        self.setWindowTitle("SegmentSense - 扭矩扳手自动校验系统")
        self.setMinimumSize(1200, 800)

        # 全局 QSS
        self.setStyleSheet("""
            QMainWindow { background: #0d1117; }
            QWidget { color: #e8eaed; }
            QMenuBar { background: #0d1117; color: #8b949e;
                border-bottom: 1px solid #2d3a4a; padding: 2px; font-size: 12px; }
            QMenuBar::item:selected { background: #1e2a3a; color: #e8eaed; }
            QMenu { background: #161b22; color: #c9d1d9; border: 1px solid #2d3a4a; padding: 4px; }
            QMenu::item { padding: 6px 24px; border-radius: 4px; }
            QMenu::item:selected { background: #1e2a3a; color: #f5a623; }
            QMenu::separator { height: 1px; background: #2d3a4a; margin: 4px 10px; }
            QStatusBar { background: #161b22; color: #8b949e;
                border-top: 1px solid #2d3a4a; font-size: 12px; padding: 2px 8px; }
            QSplitter::handle { background: #2d3a4a; }
        """)

        # ---- 顶层 ----
        central = QWidget()
        root = QVBoxLayout()
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 自定义标题
        title_bar = self._build_title_bar()
        root.addWidget(title_bar)

        # ---- 水平分割 ----
        h_split = QSplitter(Qt.Horizontal)
        h_split.setHandleWidth(1)

        # === 左侧：垂直分割（上预览 + 下图表） ===
        left_side = QWidget()
        left_side.setStyleSheet("background: #0d1117;")
        lv = QVBoxLayout()
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(0)

        v_split = QSplitter(Qt.Vertical)
        v_split.setHandleWidth(1)

        # 预览容器
        preview_box = QWidget()
        preview_box.setStyleSheet("background: #0d1117;")
        pb = QVBoxLayout()
        pb.setContentsMargins(0, 0, 0, 0)
        pb.setSpacing(0)

        # 预览状态条
        sb = QFrame()
        sb.setFixedHeight(32)
        sb.setStyleSheet("background: #161b22; border-bottom: 1px solid #2d3a4a;")
        sb_row = QHBoxLayout()
        sb_row.setContentsMargins(12, 0, 12, 0)

        self._status_indicator = QLabel("●  就绪")
        self._status_indicator.setStyleSheet("color: #8b949e; font-size: 12px; font-weight: 600;")
        sb_row.addWidget(self._status_indicator)

        sb_row.addStretch()

        self._frame_info = QLabel("")
        self._frame_info.setStyleSheet("color: #8b949e; font-size: 11px;")
        sb_row.addWidget(self._frame_info)

        # 诊断按钮
        self._diag_btn = QPushButton("诊断摄像头")
        self._diag_btn.setToolTip("检测可用的摄像头设备")
        self._diag_btn.setStyleSheet("""
            QPushButton {
                background: #2d3a4a; color: #8b949e;
                font-size: 10px; padding: 3px 10px;
                border: none; border-radius: 3px;
            }
            QPushButton:hover { background: #3d4a5a; color: #e8eaed; }
        """)
        self._diag_btn.clicked.connect(self._camera_diag)
        sb_row.addWidget(self._diag_btn)

        sb.setLayout(sb_row)
        pb.addWidget(sb)

        # 预览
        self._preview = PreviewWidget()
        self._preview.setStyleSheet("background: #000000; border: none;")
        pb.addWidget(self._preview, 1)
        preview_box.setLayout(pb)

        # 图表容器（左下方）
        chart_box = self._build_chart_panel()

        v_split.addWidget(preview_box)
        v_split.addWidget(chart_box)
        v_split.setStretchFactor(0, 4)
        v_split.setStretchFactor(1, 1)
        v_split.setSizes([520, 130])

        lv.addWidget(v_split)
        left_side.setLayout(lv)

        # === 右侧：全数据面板 ===
        self._panel = CalibrationPanel()

        h_split.addWidget(left_side)
        h_split.addWidget(self._panel)
        h_split.setStretchFactor(0, 65)
        h_split.setStretchFactor(1, 35)
        h_split.setSizes([780, 420])

        root.addWidget(h_split, 1)
        central.setLayout(root)
        self.setCentralWidget(central)

        # 状态栏
        self._status_bar = QStatusBar()
        self._status_bar.showMessage("就绪")
        self.setStatusBar(self._status_bar)
        self._mouse_label = QLabel("")
        self._mouse_label.setMinimumWidth(120)
        self._mouse_label.setStyleSheet("color: #8b949e;")
        self._status_bar.addPermanentWidget(self._mouse_label)

    # -----------------------------------------------------------
    # 标题栏
    # -----------------------------------------------------------
    def _build_title_bar(self) -> QFrame:
        bar = QFrame()
        bar.setFixedHeight(46)
        bar.setStyleSheet("""
            QFrame {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #0d1117, stop:1 #161b22);
                border-bottom: 1px solid #2d3a4a;
            }
        """)
        row = QHBoxLayout()
        row.setContentsMargins(16, 0, 16, 0)

        title = QLabel("SegmentSense")
        title.setStyleSheet("color: #f5a623; font-size: 16px; font-weight: bold; letter-spacing: 1px;")
        row.addWidget(title)

        sub = QLabel("扭矩扳手自动校验系统")
        sub.setStyleSheet("color: #8b949e; font-size: 11px; padding-top: 4px;")
        row.addWidget(sub)

        row.addStretch()

        self._title_settings = QPushButton("⚙  设置")
        self._title_history = QPushButton("📋  历史")
        for btn in (self._title_settings, self._title_history):
            btn.setStyleSheet("""
                QPushButton {
                    background: #1e2a3a; color: #c9d1d9;
                    font-size: 11px; padding: 6px 14px;
                    border: 1px solid #2d3a4a; border-radius: 4px;
                }
                QPushButton:hover { background: #2d3a4a; }
            """)
            row.addWidget(btn)

        # 连接在 _connect_signals 中完成
        bar.setLayout(row)
        return bar

    # -----------------------------------------------------------
    # 图表区（左下）
    # -----------------------------------------------------------
    def _build_chart_panel(self) -> QFrame:
        box = QFrame()
        box.setStyleSheet("QFrame { background: #0d1117; border-top: 1px solid #2d3a4a; }")
        v = QVBoxLayout()
        v.setContentsMargins(12, 6, 12, 8)
        v.setSpacing(6)

        # 标题 + 标签
        h = QHBoxLayout()
        h.addWidget(QLabel("📊  历史数据分析"))
        h.itemAt(0).widget().setStyleSheet("color: #8b949e; font-size: 12px; font-weight: 600;")

        tabs = [("📈 趋势图", True), ("📊 直方图", False), ("📉 CPK", False)]
        self._chart_btns = []
        for txt, act in tabs:
            btn = QPushButton(txt)
            btn.setCheckable(True)
            btn.setChecked(act)
            btn.setStyleSheet(self._cbs(act))
            btn.clicked.connect(lambda _, b=btn: self._switch_chart(b))
            self._chart_btns.append(btn)
            h.addWidget(btn)
        h.addStretch()
        v.addLayout(h)

        # 占位
        self._chart_area = QFrame()
        self._chart_area.setMinimumHeight(100)
        self._chart_area.setStyleSheet("QFrame { background: #0d1117; border: 1px solid #1e2a3a; border-radius: 6px; }")
        ph = QVBoxLayout()
        lbl = QLabel("图表开发中，后续将展示趋势图 / 直方图 / CPK 分析")
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet("color: #2d3a4a; font-size: 12px;")
        ph.addWidget(lbl)
        self._chart_area.setLayout(ph)
        v.addWidget(self._chart_area, 1)

        box.setLayout(v)
        return box

    def _cbs(self, active):
        if active:
            return "QPushButton { background: #f5a623; color: #0d1117; font-size: 10px; font-weight: 600; padding: 4px 12px; border: none; border-radius: 3px; } QPushButton:hover { background: #ffb840; }"
        return "QPushButton { background: #1e2a3a; color: #8b949e; font-size: 10px; padding: 4px 12px; border: 1px solid #2d3a4a; border-radius: 3px; } QPushButton:hover { background: #2d3a4a; color: #c9d1d9; }"

    def _switch_chart(self, clicked):
        for b in self._chart_btns:
            act = (b == clicked)
            b.setChecked(act)
            b.setStyleSheet(self._cbs(act))

    # -----------------------------------------------------------
    # 菜单
    # -----------------------------------------------------------
    def _setup_menu(self):
        mb = self.menuBar()
        fm = mb.addMenu("文件")
        for t, s in [("打开视频文件...", self._open_video), ("切换到摄像头", self._switch_to_cam)]:
            a = QAction(t, self)
            a.triggered.connect(s)
            fm.addAction(a)
        fm.addSeparator()
        a = QAction("退出", self)
        a.triggered.connect(self.close)
        fm.addAction(a)

        tm = mb.addMenu("工具")
        for t, s in [("配置 ROI 区域...", self._enter_roi), ("自动检测 ROI", self._auto_roi)]:
            a = QAction(t, self)
            a.triggered.connect(s)
            tm.addAction(a)
        tm.addSeparator()
        a = QAction("摄像头诊断...", self)
        a.triggered.connect(self._camera_diag)
        tm.addAction(a)
        tm.addSeparator()
        a = QAction("系统设置...", self)
        a.triggered.connect(self._open_settings)
        tm.addAction(a)

        vm = mb.addMenu("视图")
        a = QAction("历史记录...", self)
        a.triggered.connect(self._open_history)
        vm.addAction(a)

    # -----------------------------------------------------------
    def _connect_signals(self):
        self._panel.start_calibration.connect(self._on_start)
        self._panel.retest_current.connect(self._on_retest)
        self._panel.scan_qr.connect(self._on_scan_qr)
        self._panel.save_to_wrench_db.connect(self._on_save)
        self._preview.roi_selected.connect(self._on_roi)
        self._title_settings.clicked.connect(self._open_settings)
        self._title_history.clicked.connect(self._open_history)

    # ============================================================
    # 摄像头诊断
    # ============================================================
    def _camera_diag(self):
        from frame_source.camera_source import probe_all_cameras
        self._status_bar.showMessage("正在检测摄像头，请稍候...")
        self._diag_btn.setEnabled(False)
        self._diag_btn.setText("检测中")
        QApplication.processEvents()
        try:
            res = probe_all_cameras(8)
            if res:
                lines = [f"共检测到 {len(res)} 个可用摄像头组合：\n"]
                for r in res:
                    lines.append(f"  • ID={r['device_id']}  {r['backend']}  {r['width']}×{r['height']}")
                lines.append("\n提示：菜单 → 切换到摄像头即可激活")
                QMessageBox.information(self, "摄像头诊断结果", "\n".join(lines))
                self._status_bar.showMessage(f"检测到 {len(res)} 个组合", 5000)
            else:
                QMessageBox.warning(self, "摄像头诊断",
                    "未检测到可用摄像头。\n\n请检查：\n1. 驱动是否安装\n2. 是否被其他程序占用\n3. 隐私权限是否允许")
                self._status_bar.showMessage("未检测到摄像头", 5000)
        except Exception as e:
            QMessageBox.critical(self, "诊断失败", str(e))
        finally:
            self._diag_btn.setEnabled(True)
            self._diag_btn.setText("诊断摄像头")

    # ============================================================
    # 校验流程
    # ============================================================
    def _on_start(self):
        info = self._panel.get_wrench_info()
        if not info["wrench_id"]:
            QMessageBox.warning(self, "提示", "请先输入扳手 ID"); return
        if info["standard_value"] <= 0:
            QMessageBox.warning(self, "提示", "请输入标准值"); return
        if info["tolerance"] <= 0:
            QMessageBox.warning(self, "提示", "请输入公差"); return
        oid = self._panel.get_operator_id()
        if not oid:
            QMessageBox.warning(self, "提示", "请输入操作员工号"); return

        self._current_wrench_id = info["wrench_id"]
        self._current_standard = info["standard_value"]
        self._current_tolerance = info["tolerance"]
        self._current_seq = 0
        self._test_round = 0
        self._peaks = []
        self.peak_detector.reset()
        self.pipeline.reset_anti_flicker()
        self._panel.reset_peaks()
        self._panel.set_state("running")
        self._session_id = self.calibration_db.create_session(
            wrench_id=self._current_wrench_id, operator_id=oid,
            test_round=0, standard_value=self._current_standard,
            tolerance=self._current_tolerance)
        self._calibrating = True
        self._update_status("测试中...")
        self.audio.speak(f"扳手 {self._current_wrench_id}，开始校验")
        self._panel.set_result("检测中...")
        self._start_workers()

    def _on_retest(self):
        if self._peaks:
            self._peaks.pop()
        if self._current_seq > 0:
            self._current_seq -= 1
        self.peak_detector.reset()
        self.pipeline.reset_anti_flicker()
        self._panel.set_state("running")
        self._calibrating = True

    def _on_scan_qr(self):
        """打开 QR 码扫描对话框，解析三字段并自动填入面板"""
        self._stop_preview()
        try:
            cam_cfg = self.config.get("frame_source", "camera", default={})
            device_id = cam_cfg.get("device_id", 0)
            dialog = QrScanDialog(device_id=device_id, parent=self)
            if dialog.exec_() == QDialog.Accepted and dialog.wrench_id:
                # 自动填入三个字段
                self._panel.wrench_id_input.setText(dialog.wrench_id)
                if dialog.standard_value > 0:
                    self._panel.standard_value_input.setText(f"{dialog.standard_value:.1f}")
                if dialog.tolerance > 0:
                    self._panel.tolerance_input.setText(f"{dialog.tolerance:.1f}")
                self._status_bar.showMessage(
                    f"扫码成功: {dialog.wrench_id} | {dialog.standard_value} N·m | {dialog.tolerance}%",
                    5000)
                self._log.info("扫码填入: id=%s std=%.1f tol=%.1f",
                               dialog.wrench_id, dialog.standard_value, dialog.tolerance)
            else:
                self._status_bar.showMessage("扫码已取消", 3000)
        except Exception as e:
            self._log.error("扫码异常: %s", e)
            QMessageBox.warning(self, "扫码失败", f"无法启动扫码:\n{e}")
        finally:
            self._init_frame_source()
            self._start_preview()

    def _on_save(self, wid, std, tol):
        ok = self.wrench_db.upsert(wid, std, tol)
        self._status_bar.showMessage(f"扳手 {wid} {'已保存' if ok else '保存失败'}", 3000)

    # ============================================================
    # 预览线程
    # ============================================================
    def _start_preview(self):
        """启动预览线程 — 打开帧源并实时显示到预览控件"""
        self._stop_preview()
        if self.frame_source is None:
            return
        self._preview_thread = PreviewCaptureWorker(self.frame_source)
        self._preview_thread.frame_ready.connect(self._on_frame)
        self._preview_thread.error.connect(self._on_worker_error)
        self._preview_thread.start()

    def _stop_preview(self):
        """停止预览线程"""
        if self._preview_thread:
            self._preview_thread.stop()
            self._preview_thread = None

    # ============================================================
    # 校验线程
    # ============================================================
    def _start_workers(self):
        if self.capture_thread and self.capture_thread.isRunning():
            return
        # 停止预览线程，释放帧源供校验使用
        self._stop_preview()
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except Empty:
                break
        self._init_frame_source()
        if self.frame_source is None:
            self._on_worker_error("无法初始化帧源，请检查摄像头或视频文件")
            return
        self.capture_thread = CaptureWorker(self.frame_source, self.frame_queue)
        self.processing_thread = ProcessingWorker(
            self.frame_queue, self.pipeline, self.peak_detector, self.config.get_all())
        self.capture_thread.error.connect(self._on_worker_error)
        self.processing_thread.frame_ready.connect(self._on_frame)
        self.processing_thread.torque_update.connect(self._on_torque)
        self.processing_thread.peak_update.connect(self._on_peak)
        self.processing_thread.peak_locked.connect(self._on_locked)
        self.processing_thread.error.connect(self._on_worker_error)
        self.capture_thread.start()
        self.processing_thread.start()

    def _stop_workers(self):
        """停止所有工作线程（预览 + 校验）"""
        self._stop_preview()
        if self.capture_thread:
            self.capture_thread.stop(); self.capture_thread = None
        if self.processing_thread:
            self.processing_thread.stop(); self.processing_thread = None

    # ============================================================
    # 信号
    # ============================================================
    def _on_frame(self, frame):
        self._preview.update_frame(frame)

    def _on_torque(self, val, _):
        self._panel.update_torque(val)

    def _on_peak(self, val, _):
        if val > 0:
            self._panel.update_peak_candidate(val)

    def _on_locked(self, peak, _):
        seq = self._current_seq + 1
        if seq > 5:
            return
        lo = self._current_standard * (1 - self._current_tolerance / 100)
        hi = self._current_standard * (1 + self._current_tolerance / 100)
        passed = lo <= peak <= hi
        self._panel.update_peak(seq - 1, peak, passed)
        self._panel.update_current(seq, 5)
        self.audio.beep_locked()
        result = "合格" if passed else "不合格"
        self._panel.set_result(f"第{seq}次: {result}", passed)
        self.audio.speak(f"第{seq}次")
        ss = None
        if self._panel.screenshot_cb.isChecked():
            try:
                f, _ = self.frame_queue.get_nowait()
                ss = self.screenshot_mgr.save(self._current_wrench_id, seq, f)
            except Empty:
                pass
        self._peaks.append({"seq": seq, "value": peak, "passed": passed, "screenshot": ss})
        self._current_seq = seq
        if self._session_id:
            self.calibration_db.add_peak(
                session_id=self._session_id, seq=seq, peak_value=peak,
                result=result, screenshot=ss)
        if seq >= 5:
            self._on_done()

    def _on_worker_error(self, msg):
        self._log.error("线程错误: %s", msg)
        self._status_bar.showMessage(f"错误: {msg}", 8000)
        self._panel.set_state("idle")
        self._panel.set_result("发生错误", False)
        self._calibrating = False
        self._stop_workers()
        self._init_frame_source()
        self._start_preview()

    # ============================================================
    # 校验结果
    # ============================================================
    def _on_done(self):
        self._calibrating = False
        self._stop_workers()
        self._panel.set_state("done")
        fail = sum(1 for p in self._peaks if not p["passed"])
        if fail == 0:
            result = "合格"
        elif fail == 1:
            result = "合格 (1次超差)"
        elif fail >= 2 and self._test_round == 0:
            result = "需复测"
            self._trigger_retest()
            return  # _trigger_retest 会重新启动 workers，不继续执行
        elif fail >= 2 and self._test_round == 1:
            result = "不合格"
        else:
            result = "合格"
        if self._session_id:
            self.calibration_db.update_session_result(
                session_id=self._session_id, final_result=result, fail_count=fail)
        if "合格" in result:
            self._update_status(f"校验完成 - {result}")
            self.audio.speak_session_done(True)
            self.audio.beep_ok()
            self._panel.set_result(result, True)
        else:
            self._update_status(f"校验完成 - {result}")
            self.audio.speak_session_done(False)
            self.audio.beep_fail()
            self._panel.set_result(result, False)
        self._status_bar.showMessage(f"完成: {self._current_wrench_id}, {fail} 次不合格, {result}", 10000)
        # 校验完成，恢复预览
        self._init_frame_source()
        self._start_preview()

    def _trigger_retest(self):
        self._test_round = 1
        self._current_seq = 0
        self._peaks = []
        self.peak_detector.reset()
        self.pipeline.reset_anti_flicker()
        self._panel.reset_peaks()
        self._panel.set_state("running")
        self._session_id = self.calibration_db.create_session(
            wrench_id=self._current_wrench_id,
            operator_id=self._panel.get_operator_id(),
            test_round=1,
            standard_value=self._current_standard,
            tolerance=self._current_tolerance)
        self._calibrating = True
        self._update_status("复测中...")
        self._start_workers()

    # ============================================================
    # ROI
    # ============================================================
    def _enter_roi(self):
        self._preview.set_roi_mode(True)
        self._update_status("ROI 配置 — 在画面上拖拽框选数字区域")

    def _on_roi(self, roi):
        self._preview.set_roi_mode(False)
        self.pipeline.set_roi(roi)
        self._preview.set_roi(roi)
        self.config.set(list(roi), "roi", "manual_rect")
        self.config.set("manual", "roi", "mode")
        self.config.save()
        self._update_status(f"ROI: {roi}")

    def _auto_roi(self):
        try:
            f, _ = self.frame_queue.get(timeout=0.5)
        except Empty:
            QMessageBox.warning(self, "提示", "无法获取画面，请先启动校验")
            return
        roi = self.roi_finder.find(f)
        if roi:
            self.pipeline.set_roi(roi)
            self._preview.set_roi(roi)
            self.config.set(list(roi), "roi", "manual_rect")
            self.config.save()
            self._update_status(f"自动 ROI: {roi}")
        else:
            QMessageBox.warning(self, "失败", "未检测到数码管区域，请手动框选")

    # ============================================================
    # 菜单动作
    # ============================================================
    def _open_video(self):
        from PyQt5.QtWidgets import QFileDialog
        p, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "视频 (*.mp4 *.avi *.mov)")
        if p:
            self.config.set(p, "frame_source", "video_path")
            self.config.set("video", "frame_source", "type")
            self.config.save()
            self._stop_workers()
            self._init_frame_source()
            self._start_preview()
            self._update_status(f"已切换到: {Path(p).name}")

    def _switch_to_cam(self):
        self.config.set("camera", "frame_source", "type")
        self.config.save()
        self._stop_workers()
        self._init_frame_source()
        self._start_preview()
        self._update_status("已切换到摄像头模式")
        self._status_bar.showMessage("点击「诊断摄像头」检测可用设备", 5000)

    def _open_settings(self):
        d = SettingsDialog(self.config, self)
        if d.exec_() == SettingsDialog.Accepted:
            self._stop_workers()
            self._init_frame_source()
            self._start_preview()
            self.screenshot_mgr.enabled = self.config.get("save", "screenshots", default=True)
            self._update_status("设置已更新")

    def _open_history(self):
        HistoryDialog(self.calibration_db, self).exec_()

    # ============================================================
    # UI 更新
    # ============================================================
    def _update_status(self, text):
        self._status_indicator.setText(f"●  {text}")
        color = "#8b949e"
        if "测试" in text or "采集" in text:
            color = "#f5a623"
        elif "完成" in text:
            color = "#4caf50"
        elif "复测" in text:
            color = "#ff9800"
        elif "不合格" in text:
            color = "#f44336"
        self._status_indicator.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 600;")

    def _update_ui_state(self):
        if self._calibrating:
            self._panel.update_current(max(1, self._current_seq + 1), 5)

    # ============================================================
    def closeEvent(self, event):
        self._stop_workers()
        self.db.close()
        self._log.info("程序关闭")
        event.accept()
