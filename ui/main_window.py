"""主窗口 — V4：集成自动ROI、实时扭矩、峰值锁定、逐步确认流程"""

import time
from queue import Queue, Empty
from pathlib import Path
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QFont, QFontDatabase
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QSplitter, QStatusBar, QLabel, QMessageBox, QAction,
    QApplication, QFrame, QPushButton, QDialog,
)

from config.config_manager import ConfigManager
from frame_source import VideoFileSource, CameraSource
from processing import ImagePipeline
from peak_detection import PeakDetector, DetectorState
from data import Database, WrenchDB, CalibrationDB, ScreenshotManager
from audio import AudioFeedback
from utils.logger import setup_logging, get_logger
from .preview_widget import PreviewWidget
from .calibration_panel import CalibrationPanel
from .settings_dialog import SettingsDialog
from .history_dialog import HistoryDialog
from .qr_scanner import QrScanDialog


# ============================================================
# 采集线程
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
                self.msleep(5)  # 减少等待时间
                continue
            ts = time.time()
            # 优化：直接覆盖队列中的旧帧，确保处理最新帧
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
            self._frame_count += 1
            if self._frame_count % 3 == 0:
                self.frame_ready.emit(frame)

        self.source.release()
        self._log.info("预览采集线程结束")

    def stop(self):
        self.running = False
        self.wait(2000)


# ============================================================
# 处理线程 (V2 — 使用新 Pipeline API)
# ============================================================
class ProcessingWorker(QThread):
    """处理线程 — 使用 pipeline 识别 + PeakDetector 峰值检测"""

    frame_ready = pyqtSignal(object)       # 显示帧
    torque_update = pyqtSignal(float)      # 实时扭矩
    peak_rising = pyqtSignal(float)        # 数值正在上升
    peak_locked = pyqtSignal(float, float) # (峰值, 时间戳)
    error = pyqtSignal(str)

    def __init__(self, queue: Queue, pipeline: ImagePipeline, config: dict):
        super().__init__()
        self.queue = queue
        self.pipeline = pipeline
        self.config = config
        self.running = False
        self._log = get_logger("ProcessingWorker")

        self.peak_detector = PeakDetector(config)
        self._reset_requested = False
        self._prev_state = None

    def reset_peak(self):
        """线程安全地请求重置峰值检测（主线程调用）"""
        self._reset_requested = True

    def run(self):
        self.running = True
        self._log.info("处理线程 V2 启动")
        fc = 0

        while self.running:
            try:
                frame, ts = self.queue.get(timeout=0.05)
            except Empty:
                continue

            try:
                # 处理重置请求
                if self._reset_requested:
                    self.peak_detector.reset()
                    self._reset_requested = False
                    self._prev_state = None

                # 调用 pipeline API: 返回 RecognitionResult
                result = self.pipeline.process_frame(frame, ts)

                # 显示帧 (每 5 帧一次，减少UI更新频率)
                fc += 1
                if fc % 5 == 0:
                    self.frame_ready.emit(frame)

                # 实时扭矩更新
                if result.torque is not None:
                    self.torque_update.emit(result.torque)

                # 使用 PeakDetector 进行峰值检测
                detection = self.peak_detector.feed(result.torque, ts)

                if detection.locked:
                    self._log.info("峰值锁定: %.1f N·m", detection.peak)
                    self.peak_locked.emit(detection.peak, detection.timestamp)
                elif (detection.state == DetectorState.RISING
                      and self._prev_state != DetectorState.RISING):
                    self.peak_rising.emit(detection.peak)

                self._prev_state = detection.state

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
    """SegmentSense V4 — 自动ROI + 实时扭矩 + 峰值锁定 + 逐步确认"""

    def __init__(self):
        super().__init__()
        self._log = get_logger("MainWindow")

        font = QFontDatabase.systemFont(QFontDatabase.GeneralFont)
        font.setPointSize(10)
        QApplication.setFont(font)

        # 配置与数据
        self.config = ConfigManager()
        self.db = Database(self.config.get("save", "database_path", default="data/database.db"))
        self.wrench_db = WrenchDB(self.db)
        self.calibration_db = CalibrationDB(self.db)
        self.screenshot_mgr = ScreenshotManager(
            base_dir=self.config.get("save", "screenshot_dir", default="data/screenshots"),
            enabled=self.config.get("save", "screenshots", default=True),
        )
        self.audio = AudioFeedback(
            enabled=self.config.get("audio", "enabled", default=True),
            volume=self.config.get("audio", "volume", default=80),
            rate=self.config.get("audio", "rate", default=0),
        )

        # 创建新 pipeline
        self.pipeline = ImagePipeline(self.config.get_all())

        self.frame_source = None
        self.capture_thread = None
        self.processing_thread = None
        self._preview_thread = None
        self.frame_queue = Queue(maxsize=3)  # 增加队列大小，减少帧丢失

        # 校验状态
        self._current_seq = 0        # 当前第几次 (0-based)
        self._test_round = 0
        self._session_id = None
        self._peaks = []
        self._calibrating = False
        self._roi_ready = False       # ROI 是否已检测到
        self._roi_detect_counter = 0  # 预览时 ROI 检测帧计数
        self._current_wrench_id = ""
        self._current_standard = 0.0
        self._current_tolerance = 0.0

        # 界面搭建
        self._setup_ui()
        self._setup_menu()
        self._connect_signals()
        self._init_frame_source()
        self._start_preview()
        self._update_status("就绪")

        self._ui_timer = QTimer()
        self._ui_timer.timeout.connect(self._update_ui_state)
        self._ui_timer.start(100)

        self._log.info("SegmentSense V4 启动完成")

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
                    width=cam.get("width", 640),
                    height=cam.get("height", 480),
                    fps=cam.get("fps", 30),
                    exposure=cam.get("manual_exposure", -5),
                )
            else:
                path = cfg.get("frame_source", "video_path",
                               default="data/test_calibration.mp4")
                loop = cfg.get("frame_source", "video_loop", default=True)
                self.frame_source = VideoFileSource(path=path, loop=loop)
        except Exception as e:
            self._log.error("帧源创建失败: %s", e)
            self._status_bar.showMessage(f"帧源初始化失败: {e}", 5000)
            return

        if hasattr(self, '_frame_info'):
            if fs_type == "camera":
                cid = cfg.get("frame_source", "camera", "device_id", default=0)
                self._frame_info.setText(f"📷 摄像头 #{cid}")
            else:
                p = cfg.get("frame_source", "video_path", default="")
                self._frame_info.setText(f"🎞 {Path(p).name if p else '未选择'}")

        # 从配置加载 ROI（manual 模式下直接锁定）
        if cfg.get("roi", "mode", default="auto") == "manual":
            roi = cfg.get("roi", "manual_rect", default=None)
            if roi and len(roi) == 4:
                self.pipeline.set_roi(tuple(roi))
                if hasattr(self, '_preview'):
                    self._preview.set_roi(tuple(roi))

    # ============================================================
    # UI 构建
    # ============================================================
    def _setup_ui(self):
        self.setWindowTitle("SegmentSense - 扭矩扳手自动校验系统")
        self.setMinimumSize(1200, 800)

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

        central = QWidget()
        root = QVBoxLayout()
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 标题栏
        title_bar = self._build_title_bar()
        root.addWidget(title_bar)

        # 水平分割
        h_split = QSplitter(Qt.Horizontal)
        h_split.setHandleWidth(1)

        # === 左侧 ===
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
        self._diag_btn = QPushButton("诊断摄像头")
        self._diag_btn.setStyleSheet("""
            QPushButton { background: #2d3a4a; color: #8b949e;
                font-size: 10px; padding: 3px 10px; border: none; border-radius: 3px; }
            QPushButton:hover { background: #3d4a5a; color: #e8eaed; }
        """)
        self._diag_btn.clicked.connect(self._camera_diag)
        sb_row.addWidget(self._diag_btn)
        sb.setLayout(sb_row)
        pb.addWidget(sb)

        self._preview = PreviewWidget()
        self._preview.setStyleSheet("background: #000000; border: none;")
        pb.addWidget(self._preview, 1)
        preview_box.setLayout(pb)

        # 图表容器
        chart_box = self._build_chart_panel()

        v_split.addWidget(preview_box)
        v_split.addWidget(chart_box)
        v_split.setStretchFactor(0, 4)
        v_split.setStretchFactor(1, 1)
        v_split.setSizes([520, 130])

        lv.addWidget(v_split)
        left_side.setLayout(lv)

        # === 右侧面板 ===
        self._panel = CalibrationPanel()

        h_split.addWidget(left_side)
        h_split.addWidget(self._panel)
        h_split.setStretchFactor(0, 65)
        h_split.setStretchFactor(1, 35)
        h_split.setSizes([780, 420])

        root.addWidget(h_split, 1)
        central.setLayout(root)
        self.setCentralWidget(central)

        self._status_bar = QStatusBar()
        self._status_bar.showMessage("就绪")
        self.setStatusBar(self._status_bar)
        self._mouse_label = QLabel("")
        self._mouse_label.setMinimumWidth(120)
        self._mouse_label.setStyleSheet("color: #8b949e;")
        self._status_bar.addPermanentWidget(self._mouse_label)

    # -----------------------------------------------------------
    def _build_title_bar(self) -> QFrame:
        bar = QFrame()
        bar.setFixedHeight(46)
        bar.setStyleSheet("""
            QFrame { background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #0d1117, stop:1 #161b22);
                border-bottom: 1px solid #2d3a4a; }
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
                QPushButton { background: #1e2a3a; color: #c9d1d9;
                    font-size: 11px; padding: 6px 14px;
                    border: 1px solid #2d3a4a; border-radius: 4px; }
                QPushButton:hover { background: #2d3a4a; }
            """)
            row.addWidget(btn)
        bar.setLayout(row)
        return bar

    def _build_chart_panel(self) -> QFrame:
        box = QFrame()
        box.setStyleSheet("QFrame { background: #0d1117; border-top: 1px solid #2d3a4a; }")
        v = QVBoxLayout()
        v.setContentsMargins(12, 6, 12, 8)
        v.setSpacing(6)
        h = QHBoxLayout()
        h.addWidget(QLabel("📊  历史数据分析"))
        h.itemAt(0).widget().setStyleSheet("color: #8b949e; font-size: 12px; font-weight: 600;")
        for txt, act in [("趋势图", True), ("直方图", False), ("CPK", False)]:
            btn = QPushButton(f"📈  {txt}" if txt == "趋势图" else f"📊  {txt}" if txt == "直方图" else f"📉  {txt}")
            btn.setCheckable(True)
            btn.setChecked(act)
            btn.setStyleSheet(self._cbs(act))
            h.addWidget(btn)
        h.addStretch()
        v.addLayout(h)
        area = QFrame()
        area.setMinimumHeight(100)
        area.setStyleSheet("QFrame { background: #0d1117; border: 1px solid #1e2a3a; border-radius: 6px; }")
        ph = QVBoxLayout()
        lbl = QLabel("图表开发中，后续将展示趋势图 / 直方图 / CPK 分析")
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet("color: #2d3a4a; font-size: 12px;")
        ph.addWidget(lbl)
        area.setLayout(ph)
        v.addWidget(area, 1)
        box.setLayout(v)
        return box

    def _cbs(self, active):
        if active:
            return ("QPushButton { background: #f5a623; color: #0d1117; font-size: 10px; "
                    "font-weight: 600; padding: 4px 12px; border: none; border-radius: 3px; }")
        return ("QPushButton { background: #1e2a3a; color: #8b949e; font-size: 10px; "
                "padding: 4px 12px; border: 1px solid #2d3a4a; border-radius: 3px; }")

    # -----------------------------------------------------------
    def _setup_menu(self):
        mb = self.menuBar()
        fm = mb.addMenu("文件")
        for t, s in [("打开视频文件...", self._open_video), ("切换到摄像头", self._switch_to_cam)]:
            a = QAction(t, self); a.triggered.connect(s); fm.addAction(a)
        fm.addSeparator()
        a = QAction("退出", self); a.triggered.connect(self.close); fm.addAction(a)
        tm = mb.addMenu("工具")
        for t, s in [("手动框选 ROI", self._enter_roi), ("自动检测 ROI", self._auto_roi), ("强制重检 ROI", self._force_roi)]:
            a = QAction(t, self); a.triggered.connect(s); tm.addAction(a)
        tm.addSeparator()
        a = QAction("摄像头诊断...", self); a.triggered.connect(self._camera_diag); tm.addAction(a)
        tm.addSeparator()
        a = QAction("系统设置...", self); a.triggered.connect(self._open_settings); tm.addAction(a)
        vm = mb.addMenu("视图")
        a = QAction("历史记录...", self); a.triggered.connect(self._open_history); vm.addAction(a)

    def _connect_signals(self):
        self._panel.start_calibration.connect(self._on_start)
        self._panel.retest_current.connect(self._on_retest)
        self._panel.scan_qr.connect(self._on_scan_qr)
        self._panel.save_to_wrench_db.connect(self._on_save)
        self._panel.next_step.connect(self._on_next_step)
        self._preview.roi_selected.connect(self._on_roi)
        self._title_settings.clicked.connect(self._open_settings)
        self._title_history.clicked.connect(self._open_history)

    # ============================================================
    # 核心: 峰值锁定 → 用户确认流程
    # ============================================================
    def _on_start(self):
        """点击「开始校验」"""
        if not self._roi_ready:
            QMessageBox.warning(self, "提示", "请等待 ROI 自动定位完成，或手动框选 ROI 区域")
            return
        info = self._panel.get_wrench_info()
        if not info["wrench_id"]:
            QMessageBox.warning(self, "提示", "请先输入扳手 ID"); return
        if info["standard_value"] <= 0:
            QMessageBox.warning(self, "提示", "请输入标准值"); return
        oid = self._panel.get_operator_id()
        if not oid:
            QMessageBox.warning(self, "提示", "请输入操作员工号"); return

        self._current_wrench_id = info["wrench_id"]
        self._current_standard = info["standard_value"]
        self._current_tolerance = info["tolerance"]
        self._current_seq = 0
        self._test_round = 0
        self._peaks = []

        # 获取当前 ROI 并锁定（校准过程中不再改变）
        current_roi = self.pipeline.get_roi()
        if current_roi is None and hasattr(self, '_last_preview_frame'):
            current_roi = self.pipeline.roi_finder.find(self._last_preview_frame)
        if current_roi is None:
            QMessageBox.warning(self, "提示", "ROI 未设置，请先设置 ROI 区域（手动框选或自动检测）")
            return
        
        self.pipeline.reset_all()
        self.pipeline.set_roi(current_roi)
        self._panel.reset_peaks()
        self._panel.set_state("idle")
        self._panel.set_start_ready(True)  # 显示「开始第 1 次」

        self._session_id = self.calibration_db.create_session(
            wrench_id=self._current_wrench_id, operator_id=oid,
            test_round=0, standard_value=self._current_standard,
            tolerance=self._current_tolerance)

        self._log.info("开始校验: 扳手=%s, 标准=%.1f, 公差=%.1f%%",
                       self._current_wrench_id, self._current_standard,
                       self._current_tolerance)

        self._kick_off_test()

    def _kick_off_test(self):
        """启动一次测试 — 只当线程未运行时才启动"""
        self._calibrating = True
        self._panel.set_state("running")
        self._update_status("等待数值上升...")
        self.audio.speak(f"第{self._current_seq + 1}次，请施力")
        # 仅当线程未运行时启动新线程
        if not self.capture_thread or not self.capture_thread.isRunning():
            self._start_workers()

    def _on_next_step(self):
        """用户点击「继续」→ 重置峰值检测状态，继续采集"""
        self._current_seq += 1
        self._log.info("继续第 %d 次测试", self._current_seq + 1)

        # 仅重置峰值检测，视频流保持运行
        if self.processing_thread:
            self.processing_thread.reset_peak()
        self.pipeline.reset_anti_flicker()

        if self._current_seq < 5:
            self._kick_off_test()
        else:
            self._finish_all_tests()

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
        self._stop_preview()
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except Empty:
                break
        self._init_frame_source()
        if self.frame_source is None:
            self._on_worker_error("无法初始化帧源")
            return

        self.capture_thread = CaptureWorker(self.frame_source, self.frame_queue)
        self.processing_thread = ProcessingWorker(
            self.frame_queue, self.pipeline, self.config.get_all())

        self.capture_thread.error.connect(self._on_worker_error)
        self.processing_thread.frame_ready.connect(self._on_frame)
        self.processing_thread.torque_update.connect(self._on_torque)
        self.processing_thread.peak_rising.connect(self._on_peak_rising)
        self.processing_thread.peak_locked.connect(self._on_peak_locked)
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
    # 信号处理
    # ============================================================
    def _on_frame(self, frame):
        """接收一帧并更新预览控件 — ROI 定位一次后锁定, 不跟踪"""
        self._last_preview_frame = frame
        # 预览模式下自动检测 ROI（仅 auto 模式, 找到一次即锁定）
        if (not self._calibrating and not self._roi_ready
                and self.config.get("roi", "mode", default="auto") == "auto"):
            self._roi_detect_counter += 1
            if self._roi_detect_counter % 10 == 0:
                roi = self.pipeline.auto_find_roi(frame)
                if roi:
                    self._roi_ready = True
                    self._preview.set_roi(roi)
                    self._panel.start_btn.setEnabled(True)
                    self._panel.start_btn.setStyleSheet("""
                        QPushButton {
                            background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                                stop:0 #f5a623, stop:1 #ff8c00);
                            color: #000; font-weight: bold;
                            border: none; border-radius: 6px;
                            padding: 10px 24px; font-size: 14px;
                        }
                        QPushButton:hover { background: #ffb84d; }
                    """)
                    self._update_status("ROI 已定位")
                    self._log.info("ROI 已定位并锁定: %s", roi)

        self._preview.update_frame(frame)

    def _on_torque(self, value):
        self._panel.update_torque(value)

    def _on_peak_rising(self, value):
        """数值正在上升"""
        self._panel.update_peak_candidate(value)
        self._update_status(f"采集中... {value:.1f}")

    def _on_peak_locked(self, peak_value, timestamp):
        """峰值采集 - 非阻塞弹窗提示，视频流保持运行"""
        self._log.info("峰值采集: %.1f N·m", peak_value)
        
        seq = self._current_seq + 1

        # 判定
        lo = self._current_standard * (1 - self._current_tolerance / 100)
        hi = self._current_standard * (1 + self._current_tolerance / 100)
        passed = lo <= peak_value <= hi
        result_text = "合格" if passed else "不合格"

        self._panel.update_peak(seq - 1, peak_value, passed)
        self._panel.update_current(seq, 5)

        self._panel.set_result(f"第{seq}次: {result_text}", passed)
        self.audio.beep_locked()
        self.audio.speak(f"第{seq}次, {result_text}")

        # 存储
        self._peaks.append({"seq": seq, "value": peak_value,
                            "passed": passed, "timestamp": timestamp})
        if self._session_id:
            self.calibration_db.add_peak(
                session_id=self._session_id, seq=seq,
                peak_value=peak_value, result=result_text)

        # 截图
        if hasattr(self, '_last_preview_frame'):
            self.screenshot_mgr.save(
                self._current_wrench_id, seq, self._last_preview_frame)

        # 更新状态
        self._current_seq = seq
        self._panel.set_state("idle")

        if self._current_seq < 5:
            self._panel.set_start_ready(True)
            self._update_status(f"第{seq}次完成 - {result_text}")
            
            # 非阻塞提示窗口
            color = "✅" if passed else "❌"
            msg = QMessageBox(self)
            msg.setWindowTitle("校验提示")
            msg.setText(
                f"{color} 第 {seq} 次校验: {result_text}\n"
                f"峰值: {peak_value:.1f} N·m\n\n"
                f"点击「确定」后继续")
            msg.setIcon(QMessageBox.Information)
            msg.setAttribute(Qt.WA_DeleteOnClose)
            msg.show()
        else:
            self._finish_all_tests()

    def _on_worker_error(self, msg):
        self._log.error("线程错误: %s", msg)
        self._status_bar.showMessage(f"错误: {msg}", 8000)
        self._panel.set_state("idle")
        self._calibrating = False
        self._stop_workers()
        self._init_frame_source()
        self._start_preview()

    # ============================================================
    # 完成
    # ============================================================
    def _finish_all_tests(self):
        """全部 5 次测试完成"""
        self._calibrating = False
        self._stop_workers()
        self._panel.set_state("done")
        self.pipeline.clear_fixed_roi()

        fail = sum(1 for p in self._peaks if not p["passed"])
        if fail <= 1:
            result = "合格" if fail == 0 else "合格 (1次超差)"
        elif fail >= 2 and self._test_round == 0:
            result = "需复测"
            self._retest()
        else:
            result = "不合格"

        if self._session_id:
            self.calibration_db.update_session_result(
                session_id=self._session_id, final_result=result,
                fail_count=fail)

        self._panel.set_result(f"最终结果: {result}", "合格" in result)
        if "合格" in result:
            self._update_status(f"校验完成 - {result}")
            self.audio.beep_ok()
        elif result == "需复测":
            self._update_status("需复测")
            self.audio.speak_retest()
        else:
            self._update_status(f"校验完成 - {result}")
            self.audio.beep_fail()

        self._status_bar.showMessage(
            f"完成: {self._current_wrench_id}, {fail}次不合格, {result}", 10000)
        self._panel.set_start_ready(False)
        self._init_frame_source()
        self._start_preview()

    def _retest(self):
        self._test_round = 1
        self._current_seq = 0
        self._peaks = []
        self.pipeline.reset_all()
        self._panel.reset_peaks()
        if self.processing_thread:
            self.processing_thread.reset_peak()
        self._session_id = self.calibration_db.create_session(
            wrench_id=self._current_wrench_id,
            operator_id=self._panel.get_operator_id(),
            test_round=1,
            standard_value=self._current_standard,
            tolerance=self._current_tolerance)
        self._kick_off_test()

    # ============================================================
    # 重测 / 其他
    # ============================================================
    def _on_retest(self):
        """重测本次 — 重置峰值状态，不重启视频流"""
        if self._peaks:
            self._peaks.pop()
        if self._current_seq > 0:
            self._current_seq -= 1
        current_roi = self.pipeline.get_roi()
        self.pipeline.reset_all()
        if current_roi:
            self.pipeline.set_roi(current_roi)
        self._panel.reset_peaks()
        if self.processing_thread:
            self.processing_thread.reset_peak()
        self._kick_off_test()

    def _on_scan_qr(self):
        """打开 QR 码扫描对话框，解析三字段并自动填入面板"""
        self._stop_preview()
        try:
            cam_cfg = self.config.get("frame_source", "camera", default={})
            device_id = cam_cfg.get("device_id", 0)
            dialog = QrScanDialog(device_id=device_id, parent=self)
            if dialog.exec_() == QDialog.Accepted and dialog.wrench_id:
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
    # ROI
    # ============================================================
    def _enter_roi(self):
        """进入手动 ROI 框选模式"""
        self._preview.set_roi_mode(True)
        self._update_status("ROI 选择 — 在画面上拖拽框选数字区域")
        self._status_bar.showMessage("在预览画面上拖拽鼠标框选数码管区域，松开即完成", 8000)

    def _auto_roi(self):
        """自动检测 ROI — 基于红色掩膜定位并锁定"""
        if not hasattr(self, '_last_preview_frame') or self._last_preview_frame is None:
            QMessageBox.warning(self, "失败", "无预览画面，请先打开摄像头或视频")
            return
        roi = self.pipeline.auto_find_roi(self._last_preview_frame)
        if roi:
            self._preview.set_roi(roi)
            self.config.set(list(roi), "roi", "manual_rect")
            self.config.set("auto", "roi", "mode")
            self.config.save()
            self._roi_ready = True
            self._panel.start_btn.setEnabled(True)
            self._update_status(f"ROI 已自动检测: {roi}")
        else:
            QMessageBox.warning(self, "失败", "未检测到数码管区域，请手动框选")

    def _force_roi(self):
        """强制重新检测 ROI"""
        self.pipeline.clear_fixed_roi()
        self._roi_ready = False
        self._roi_detect_counter = 0
        self._panel.start_btn.setEnabled(False)
        self._panel.start_btn.setStyleSheet("""
            QPushButton { background: #2d3a4a; color: #5a6a7a;
                font-size: 13px; padding: 9px 20px; border: none; border-radius: 5px; }
        """)
        QMessageBox.information(self, "ROI 重置", "ROI 已清除，将自动重新检测")

    def _on_roi(self, roi):
        self._preview.set_roi_mode(False)
        # 用户手动框选 → 直接锁定 ROI
        self.pipeline.set_roi(roi)
        self._preview.set_roi(roi)
        self.config.set(list(roi), "roi", "manual_rect")
        self.config.set("manual", "roi", "mode")
        self.config.save()
        self._roi_ready = True
        self._panel.start_btn.setEnabled(True)
        self._panel.start_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 #f5a623, stop:1 #ff8c00);
                color: #000; font-weight: bold;
                border: none; border-radius: 6px;
                padding: 10px 24px; font-size: 14px;
            }
            QPushButton:hover { background: #ffb84d; }
        """)
        self._update_status(f"ROI: {roi}")

    # ============================================================
    # 摄像头诊断
    # ============================================================
    def _camera_diag(self):
        from frame_source.camera_source import probe_all_cameras
        self._status_bar.showMessage("检测摄像头...")
        self._diag_btn.setEnabled(False)
        QApplication.processEvents()
        try:
            res = probe_all_cameras(8)
            if res:
                lines = [f"共 {len(res)} 个可用组合:\n"]
                for r in res:
                    lines.append(f"  • ID={r['device_id']}  {r['backend']}  {r['width']}×{r['height']}")
                QMessageBox.information(self, "诊断结果", "\n".join(lines))
                self._status_bar.showMessage(f"检测到 {len(res)} 个组合", 5000)
            else:
                QMessageBox.warning(self, "诊断结果", "未检测到可用摄像头")
                self._status_bar.showMessage("未检测到摄像头", 5000)
        except Exception as e:
            QMessageBox.critical(self, "诊断失败", str(e))
        finally:
            self._diag_btn.setEnabled(True)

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
            self._update_status(f"已切换到: {Path(p).name}")

    def _switch_to_cam(self):
        self.config.set("camera", "frame_source", "type")
        self.config.save()
        self._stop_workers()
        self._init_frame_source()
        self._update_status("已切换到摄像头模式")

    def _open_settings(self):
        d = SettingsDialog(self.config, self)
        if d.exec_() == SettingsDialog.Accepted:
            self._stop_workers()
            self._init_frame_source()
            self.screenshot_mgr.enabled = self.config.get("save", "screenshots", default=True)
            self._update_status("设置已更新")

    def _open_history(self):
        HistoryDialog(self.calibration_db, self).exec_()

    # ============================================================
    # UI
    # ============================================================
    def _update_status(self, text):
        self._status_indicator.setText(f"●  {text}")
        color = "#8b949e"
        if "上升" in text or "采集" in text:
            color = "#f5a623"
        elif "完成" in text:
            color = "#4caf50"
        elif "复测" in text:
            color = "#ff9800"
        elif "不合格" in text or "错误" in text:
            color = "#f44336"
        self._status_indicator.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 600;")

    def _update_ui_state(self):
        pass  # V4 流程由事件驱动

    def closeEvent(self, event):
        self._stop_workers()
        self.db.close()
        self._log.info("程序关闭")
        event.accept()
