"""校验控制面板 — V4：层次分明，中间大扭矩显示，整合格/不合格卡片"""

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QLinearGradient, QBrush
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QLineEdit, QPushButton, QComboBox, QCheckBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QProgressBar,
    QFrame,
)


# ============================================================
# 数码管仪表盘（大号版 — 给员工看）
# ============================================================

class DigitalDisplay(QFrame):
    """七段数码管风格大号数字显示"""

    def __init__(self, digits: int = 6, unit: str = "N·m", parent=None):
        super().__init__(parent)
        self._value = "---"
        self._unit = unit
        self._label = ""
        self._color = QColor("#f5a623")
        self.setMinimumHeight(90)
        self.setMaximumHeight(130)
        self.setStyleSheet(
            "DigitalDisplay { background: #0d1117; border: 1px solid #2d3a4a; border-radius: 8px; }"
        )

    def set_value(self, value: str, color: QColor = None):
        self._value = value
        if color:
            self._color = color
        self.update()

    def set_label(self, label: str):
        self._label = label
        self.update()

    def set_color(self, color: QColor):
        self._color = color
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()

        g = QLinearGradient(0, 0, 0, h)
        g.setColorAt(0, QColor("#0d1117"))
        g.setColorAt(1, QColor("#161b22"))
        p.fillRect(0, 0, w, h, QBrush(g))

        p.setPen(QPen(QColor("#2d3a4a"), 1))
        p.drawRoundedRect(1, 1, w - 2, h - 2, 8, 8)

        if self._label:
            p.setPen(QColor("#8b949e"))
            p.setFont(QFont("Segoe UI", 10))
            p.drawText(14, 20, self._label)

        fs = min(h // 3, 42)
        p.setFont(QFont("Consolas", fs, QFont.Bold))

        glow = QColor(self._color)
        glow.setAlpha(20)
        for dx, dy in [(2, 2), (-2, -2), (2, -2), (-2, 2)]:
            p.setPen(glow)
            p.drawText(12 + dx, h - 24 + dy, self._value)

        p.setPen(self._color)
        p.drawText(10, h - 24, self._value)

        if self._unit:
            p.setPen(QColor("#8b949e"))
            p.setFont(QFont("Segoe UI", 11))
            ux = 10 + p.fontMetrics().horizontalAdvance(self._value) + 6
            p.drawText(ux, h - 24, self._unit)


# ============================================================
# 合格/不合格 结果卡片
# ============================================================

class ResultCard(QFrame):
    """显示校验结果的小卡片"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._result = "等待检测"
        self._passed = None  # None=等待 True=合格 False=不合格
        self.setFixedHeight(48)
        self.setStyleSheet("ResultCard { background: #161b22; border: 1px solid #2d3a4a; border-radius: 6px; }")
        self.update()

    def set_result(self, result: str, passed: bool = None):
        self._result = result
        self._passed = passed
        self.update()

    def reset(self):
        self._result = "等待检测"
        self._passed = None
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()

        # 根据结果选择颜色
        if self._passed is None:
            bg = QColor("#1e2a3a")
            border = QColor("#2d3a4a")
            fg = QColor("#8b949e")
            icon = "⏳"
        elif self._passed:
            bg = QColor("#0a3d2e")
            border = QColor("#1b6b3a")
            fg = QColor("#4caf50")
            icon = "✔"
        else:
            bg = QColor("#3d1a1a")
            border = QColor("#6b1b1b")
            fg = QColor("#f44336")
            icon = "✘"

        # 圆角背景
        p.setBrush(bg)
        p.setPen(QPen(border, 1))
        p.drawRoundedRect(1, 1, w - 2, h - 2, 6, 6)

        # 图标
        p.setPen(fg)
        icon_font = QFont("Segoe UI", 18)
        p.setFont(icon_font)
        p.drawText(14, 4, 32, h, Qt.AlignVCenter | Qt.AlignLeft, icon)

        # 文字
        txt_font = QFont("Segoe UI", 14, QFont.Bold)
        p.setFont(txt_font)
        p.drawText(50, 0, w - 60, h, Qt.AlignVCenter | Qt.AlignLeft, self._result)


# ============================================================
# 状态指示灯
# ============================================================

class StatusDot(QFrame):
    def __init__(self, color: str = "#8b949e", parent=None):
        super().__init__(parent)
        self._c = QColor(color)
        self.setFixedSize(12, 12)

    def set_color(self, color: str):
        self._c = QColor(color)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = self.rect().center()
        glow = QColor(self._c)
        glow.setAlpha(50)
        p.setBrush(glow)
        p.setPen(Qt.NoPen)
        p.drawEllipse(c, 7, 7)
        p.setBrush(self._c)
        p.setPen(QPen(self._c.lighter(120), 1))
        p.drawEllipse(c, 4, 4)


# ============================================================
# 样式
# ============================================================

SCOPE = """
    QGroupBox {
        font-size: 11px; font-weight: 600; color: #8b949e;
        border: 1px solid #2d3a4a; border-radius: 6px;
        margin-top: 10px; padding: 12px 10px 8px 10px; background: #161b22;
    }
    QGroupBox::title {
        subcontrol-origin: margin; left: 10px; padding: 0 6px; background: #161b22;
    }
"""

INP = """
    QLineEdit {
        padding: 6px 10px; border: 1px solid #2d3a4a; border-radius: 4px;
        background: #0d1117; color: #e8eaed; font-size: 13px;
        selection-background-color: #f5a623;
    }
    QLineEdit:focus { border-color: #f5a623; }
"""

BTN1 = """
    QPushButton {
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #f5a623, stop:1 #d4901a);
        color: #0d1117; font-size: 13px; font-weight: bold;
        padding: 9px 20px; border: none; border-radius: 5px;
    }
    QPushButton:hover { background: #ffb840; }
    QPushButton:disabled { background: #2d3a4a; color: #5a6a7a; }
"""

BTN2 = """
    QPushButton {
        background: #1e2a3a; color: #c9d1d9; font-size: 12px;
        padding: 7px 14px; border: 1px solid #2d3a4a; border-radius: 4px;
    }
    QPushButton:hover { background: #2d3a4a; border-color: #f5a623; }
    QPushButton:disabled { color: #5a6a7a; border-color: #1e2a3a; }
"""

TBL = """
    QTableWidget {
        background: #0d1117; border: 1px solid #2d3a4a; border-radius: 4px;
        gridline-color: #1e2a3a; font-size: 12px; color: #e8eaed;
    }
    QTableWidget::item { padding: 2px 8px; }
    QHeaderView::section {
        background: #161b22; color: #8b949e; font-weight: 600;
        font-size: 11px; padding: 4px 8px; border: none;
        border-bottom: 1px solid #2d3a4a;
    }
"""

CHK = """
    QCheckBox { color: #8b949e; font-size: 12px; spacing: 6px; }
    QCheckBox::indicator {
        width: 16px; height: 16px; border: 1px solid #2d3a4a;
        border-radius: 3px; background: #0d1117;
    }
    QCheckBox::indicator:checked { background: #f5a623; border-color: #f5a623; }
"""

PROG = """
    QProgressBar {
        background: #1e2a3a; border: none; border-radius: 2px; height: 5px;
    }
    QProgressBar::chunk {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
            stop:0 #f5a623, stop:1 #ff8c00);
        border-radius: 2px;
    }
"""


# ============================================================
# 主面板
# ============================================================

class CalibrationPanel(QWidget):
    """校验控制面板 V4

    布局（从上到下）:
      1. 扳手 ID (独占一行)
      2. 标准值 + 公差 + 范围 (一行)
      3. 操作员工号 (卡片)
      4. 当前扭矩 | 本次峰值 (大号、居中)
      5. 合格/不合格 结果卡片
      6. 校验记录表 (紧凑 5 行)
      7. 控制按钮
    """

    start_calibration = pyqtSignal()
    retest_current = pyqtSignal()
    scan_qr = pyqtSignal()
    save_to_wrench_db = pyqtSignal(str, float, float)
    search_wrench = pyqtSignal(str)
    next_step = pyqtSignal()  # V4: 用户点击"继续"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background: #0d1117;")
        self._setup_ui()

    def _setup_ui(self):
        v = QVBoxLayout()
        v.setSpacing(6)
        v.setContentsMargins(12, 10, 12, 10)

        # 1. 扳手 ID (独占一行)
        v.addWidget(self._build_id_row())

        # 2. 标准值 + 公差 + 范围 (一行)
        v.addWidget(self._build_params_row())

        # 3. 操作员卡片
        v.addWidget(self._build_operator_card())

        # 4. 扭矩大号并排 (居中)
        v.addWidget(self._build_torque_row(), 1)

        # 5. 合格/不合格 结果卡片
        v.addWidget(self._build_result_card())

        # 6. 校验记录 (紧凑)
        v.addWidget(self._build_table())

        # 7. 控制按钮
        v.addLayout(self._build_controls())

        # 状态条 (进度/次数/峰值)
        v.addLayout(self._build_status_bar())

        v.addStretch()
        self.setLayout(v)

    # -----------------------------------------------------------
    # 1. 扳手 ID 行
    # -----------------------------------------------------------
    def _build_id_row(self) -> QGroupBox:
        g = QGroupBox("扳手信息")
        g.setStyleSheet(SCOPE)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.setContentsMargins(4, 2, 4, 2)

        row.addWidget(self._lbl("扳手 ID"))
        self.wrench_id_input = QLineEdit()
        self.wrench_id_input.setPlaceholderText("扫码或手动输入")
        self.wrench_id_input.setStyleSheet(INP)
        row.addWidget(self.wrench_id_input, 1)

        self.scan_btn = QPushButton("📷 扫码")
        self.scan_btn.setStyleSheet(BTN2)
        row.addWidget(self.scan_btn)

        g.setLayout(row)
        return g

    # -----------------------------------------------------------
    # 2. 标准值 + 公差 + 范围
    # -----------------------------------------------------------
    def _build_params_row(self) -> QFrame:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        row.addWidget(self._lbl("标准值"))
        self.standard_value_input = QLineEdit()
        self.standard_value_input.setPlaceholderText("N·m")
        self.standard_value_input.setFixedWidth(90)
        self.standard_value_input.setStyleSheet(INP)
        row.addWidget(self.standard_value_input)

        row.addWidget(self._lbl("公差"))
        self.tolerance_input = QLineEdit()
        self.tolerance_input.setPlaceholderText("%")
        self.tolerance_input.setFixedWidth(60)
        self.tolerance_input.setStyleSheet(INP)
        row.addWidget(self.tolerance_input)

        self.range_label = QLabel("范围: ---")
        self.range_label.setStyleSheet("color: #6a7a8a; font-size: 13px; padding: 0 4px;")
        row.addWidget(self.range_label)

        self.save_wrench_btn = QPushButton("💾 保存")
        self.save_wrench_btn.setStyleSheet(BTN2)
        row.addWidget(self.save_wrench_btn)

        row.addStretch()

        f = QFrame()
        f.setLayout(row)
        return f

    # -----------------------------------------------------------
    # 3. 操作员卡片
    # -----------------------------------------------------------
    def _build_operator_card(self) -> QFrame:
        card = QFrame()
        card.setFixedHeight(44)
        card.setStyleSheet("""
            QFrame {
                background: #161b22;
                border: 1px solid #2d3a4a;
                border-radius: 6px;
            }
        """)
        row = QHBoxLayout()
        row.setContentsMargins(12, 0, 12, 0)
        row.setSpacing(8)

        row.addWidget(self._lbl("👤 操作员"))
        self.operator_input = QLineEdit()
        self.operator_input.setPlaceholderText("工号")
        self.operator_input.setFixedWidth(100)
        self.operator_input.setStyleSheet(INP)
        row.addWidget(self.operator_input)

        self.operator_name_label = QLabel("")
        self.operator_name_label.setStyleSheet("color: #8b949e; font-size: 12px;")
        row.addWidget(self.operator_name_label)

        row.addStretch()
        card.setLayout(row)
        return card

    # -----------------------------------------------------------
    # 4. 大号扭矩显示 (居中)
    # -----------------------------------------------------------
    def _build_torque_row(self) -> QFrame:
        f = QFrame()
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)

        self.current_torque_display = DigitalDisplay(6, "N·m")
        self.current_torque_display.set_label("当前扭矩")
        row.addWidget(self.current_torque_display, 1)

        self.peak_torque_display = DigitalDisplay(6, "N·m")
        self.peak_torque_display.set_label("本次峰值")
        self.peak_torque_display.set_color(QColor("#00d4ff"))
        row.addWidget(self.peak_torque_display, 1)

        f.setLayout(row)
        return f

    # -----------------------------------------------------------
    # 5. 合格/不合格 结果卡片
    # -----------------------------------------------------------
    def _build_result_card(self) -> ResultCard:
        self.result_card = ResultCard()
        return self.result_card

    # -----------------------------------------------------------
    # 6. 校验记录 (紧凑表格)
    # -----------------------------------------------------------
    def _build_table(self) -> QGroupBox:
        g = QGroupBox("校验记录")
        g.setStyleSheet(SCOPE)

        v = QVBoxLayout()
        v.setContentsMargins(2, 2, 2, 2)
        v.setSpacing(2)

        self.peak_table = QTableWidget(5, 3)
        self.peak_table.setHorizontalHeaderLabels(["#", "峰值 (N·m)", "结果"])
        self.peak_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.peak_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.peak_table.verticalHeader().setVisible(False)
        # 紧凑: 刚好 5 行
        self.peak_table.setFixedHeight(168)
        self.peak_table.setStyleSheet(TBL)
        self._init_table()
        v.addWidget(self.peak_table)

        g.setLayout(v)
        return g

    # -----------------------------------------------------------
    # 7. 控制按钮
    # -----------------------------------------------------------
    def _build_controls(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        row.setContentsMargins(0, 2, 0, 2)

        self.start_btn = QPushButton("▶  开始校验")
        self.start_btn.setStyleSheet(BTN1)
        self.start_btn.setMinimumHeight(42)
        self.start_btn.setEnabled(False)  # 等待 ROI 检测完成后激活

        self.retest_btn = QPushButton("↺  重测")
        self.retest_btn.setEnabled(False)
        self.retest_btn.setStyleSheet(BTN2)
        self.retest_btn.setMinimumHeight(42)

        self.next_btn = QPushButton("▶  继续下一次")
        self.next_btn.setStyleSheet(BTN1)
        self.next_btn.setMinimumHeight(42)
        self.next_btn.setVisible(False)  # 默认隐藏

        self.screenshot_cb = QCheckBox("截图")
        self.screenshot_cb.setChecked(True)
        self.screenshot_cb.setStyleSheet(CHK)

        row.addWidget(self.start_btn)
        row.addWidget(self.retest_btn)
        row.addWidget(self.next_btn)
        row.addStretch()
        row.addWidget(self.screenshot_cb)
        self.start_btn.clicked.connect(self._on_start)
        self.next_btn.clicked.connect(self._on_next_step)
        self.scan_btn.clicked.connect(self.scan_qr.emit)
        self.save_wrench_btn.clicked.connect(self._on_save_wrench)
        self.standard_value_input.textChanged.connect(self._update_range)
        self.tolerance_input.textChanged.connect(self._update_range)

        return row

    # -----------------------------------------------------------
    # 8. 底部状态条
    # -----------------------------------------------------------
    def _build_status_bar(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(6)
        row.setContentsMargins(0, 0, 0, 0)

        self._sd = StatusDot("#8b949e")
        self._st = QLabel("就绪")
        self._st.setStyleSheet("color: #8b949e; font-size: 11px;")
        row.addWidget(self._sd)
        row.addWidget(self._st)

        self.round_label = QLabel("0/5")
        self.round_label.setStyleSheet("color: #e8eaed; font-size: 12px; font-weight: bold;")
        row.addWidget(self.round_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximum(1)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(4)
        self.progress_bar.setStyleSheet(PROG)
        row.addWidget(self.progress_bar, 1)

        self._pd = StatusDot("#8b949e")
        self._pl = QLabel("峰值: ---")
        self._pl.setStyleSheet("color: #00d4ff; font-size: 11px;")
        row.addWidget(self._pd)
        row.addWidget(self._pl)

        row.addStretch()

        return row

    # -----------------------------------------------------------
    # 辅助
    # -----------------------------------------------------------
    def _lbl(self, text: str, color: str = "#8b949e") -> QLabel:
        l = QLabel(text)
        l.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 500;")
        return l

    def _init_table(self):
        for i in range(5):
            self.peak_table.setItem(i, 0, QTableWidgetItem(str(i + 1)))
            self.peak_table.setItem(i, 1, QTableWidgetItem("---"))
            it = QTableWidgetItem("等待")
            it.setForeground(QColor("#2d3a4a"))
            self.peak_table.setItem(i, 2, it)
        for i in range(5):
            self.peak_table.setRowHeight(i, 24)

    def _update_range(self):
        try:
            std = float(self.standard_value_input.text() or 0)
            tol = float(self.tolerance_input.text() or 0)
            if std > 0 and tol > 0:
                lo = std * (1 - tol / 100)
                hi = std * (1 + tol / 100)
                self.range_label.setText(f"范围: {lo:.1f} ~ {hi:.1f} N·m")
            else:
                self.range_label.setText("范围: ---")
        except ValueError:
            self.range_label.setText("范围: ---")

    def _on_start(self):
        self.start_calibration.emit()

    def _on_next_step(self):
        self.next_step.emit()

    def _on_save_wrench(self):
        wid = self.wrench_id_input.text().strip()
        try:
            std = float(self.standard_value_input.text())
            tol = float(self.tolerance_input.text())
        except ValueError:
            return
        if wid and std > 0:
            self.save_to_wrench_db.emit(wid, std, tol)

    # ---- 公共接口 ----
    def get_wrench_info(self) -> dict:
        return {
            "wrench_id": self.wrench_id_input.text().strip(),
            "standard_value": float(self.standard_value_input.text() or 0),
            "tolerance": float(self.tolerance_input.text() or 0),
        }

    def get_operator_id(self) -> str:
        return self.operator_input.text().strip()

    def set_wrench_info(self, wid, std, tol):
        self.wrench_id_input.setText(wid)
        self.standard_value_input.setText(f"{std:.1f}")
        self.tolerance_input.setText(f"{tol:.1f}")

    def set_operator(self, oid, name=""):
        self.operator_input.setText(oid)
        self.operator_name_label.setText(name)

    def update_peak(self, seq, value, passed):
        if 0 <= seq < 5:
            self.peak_table.setItem(seq, 1, QTableWidgetItem(f"{value:.1f}"))
            t = "✔ 合格" if passed else "✘ 不合格"
            it = QTableWidgetItem(t)
            it.setForeground(QColor("#4caf50" if passed else "#f44336"))
            it.setTextAlignment(Qt.AlignCenter)
            self.peak_table.setItem(seq, 2, it)
            for c in range(3):
                cell = self.peak_table.item(seq, c)
                if cell:
                    cell.setBackground(QColor("#0a3d2e" if passed else "#3d1a1a"))

    def update_current(self, seq, total):
        self.round_label.setText(f"{seq}/{total}")
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(seq)

    def update_torque(self, value):
        self.current_torque_display.set_value(f"{value:.1f}" if value is not None else "---")

    def update_peak_candidate(self, value):
        self.peak_torque_display.set_value(f"{value:.1f}" if value > 0 else "---")

    def set_result(self, result: str, passed: bool = None):
        """设置合格/不合格结果卡片"""
        self.result_card.set_result(result, passed)

    def reset_result(self):
        self.result_card.reset()

    def set_start_ready(self, ready: bool):
        """V4: 控制「继续下一次」按钮的显示"""
        self.next_btn.setVisible(ready)
        self.start_btn.setVisible(not ready)
        if ready:
            self._st.setText("请继续")
            self._st.setStyleSheet("color: #4caf50; font-size: 11px; font-weight: bold;")

    def set_state(self, state):
        if state == "idle":
            self.start_btn.setText("▶  开始校验")
            self.start_btn.setEnabled(True)
            self.retest_btn.setEnabled(False)
            self.next_btn.setVisible(False)
            self.start_btn.setVisible(True)
            self._sd.set_color("#8b949e")
            self._st.setText("就绪")
            self._st.setStyleSheet("color: #8b949e; font-size: 11px;")
            self.reset_result()
        elif state == "running":
            self.start_btn.setText("■  采集中...")
            self.start_btn.setEnabled(False)
            self.retest_btn.setEnabled(False)
            self.next_btn.setVisible(False)
            self.start_btn.setVisible(True)
            self._sd.set_color("#f5a623")
            self._st.setText("采集中")
            self._st.setStyleSheet("color: #f5a623; font-size: 11px; font-weight: bold;")
            self.set_result("检测中...")
        elif state == "done":
            self.start_btn.setText("▶  开始校验")
            self.start_btn.setEnabled(True)
            self.retest_btn.setEnabled(True)
            self.next_btn.setVisible(False)
            self.start_btn.setVisible(True)
            self._sd.set_color("#4caf50")
            self._st.setText("完成")
            self._st.setStyleSheet("color: #4caf50; font-size: 11px; font-weight: bold;")

    def reset_peaks(self):
        self._init_table()
        self.round_label.setText("0/5")
        self.current_torque_display.set_value("---")
        self.peak_torque_display.set_value("---")
        self.progress_bar.setValue(0)
        self.reset_result()
