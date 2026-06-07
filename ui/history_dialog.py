"""历史记录查询对话框 — 暗色风格重设计"""

from PyQt5.QtCore import Qt, QDate
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QLineEdit, QPushButton, QTableWidget, QTableWidgetItem,
    QHeaderView, QDateEdit, QFileDialog, QMessageBox,
    QCheckBox, QGridLayout,
)
import csv
import os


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

STYLE_BUTTON = """
    QPushButton {
        background: #1e2a3a;
        color: #c9d1d9;
        font-size: 12px;
        padding: 8px 16px;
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

STYLE_BUTTON_PRIMARY = """
    QPushButton {
        background: #f5a623;
        color: #0d1117;
        font-size: 12px;
        font-weight: bold;
        padding: 8px 16px;
        border: none;
        border-radius: 6px;
    }
    QPushButton:hover {
        background: #ffb840;
    }
    QPushButton:pressed {
        background: #c47e10;
    }
"""

STYLE_INPUT = """
    QLineEdit, QDateEdit {
        padding: 6px 10px;
        border: 1px solid #2d3a4a;
        border-radius: 6px;
        background: #0d1117;
        color: #e8eaed;
        font-size: 12px;
    }
    QLineEdit:focus, QDateEdit:focus {
        border-color: #f5a623;
    }
    QDateEdit {
        padding-right: 24px;
    }
    QDateEdit::drop-down {
        border: none;
        background: #1e2a3a;
        border-radius: 0 6px 6px 0;
    }
"""

STYLE_TABLE = """
    QTableWidget {
        background: #0d1117;
        border: 1px solid #2d3a4a;
        border-radius: 6px;
        gridline-color: #1e2a3a;
        font-size: 12px;
        color: #e8eaed;
        selection-background-color: #1e2a3a;
        selection-color: #f5a623;
    }
    QTableWidget::item {
        padding: 6px 10px;
    }
    QHeaderView::section {
        background: #161b22;
        color: #8b949e;
        font-weight: 600;
        font-size: 11px;
        padding: 8px 10px;
        border: none;
        border-bottom: 1px solid #2d3a4a;
        border-right: 1px solid #1e2a3a;
    }
"""


class HistoryDialog(QDialog):
    """校验历史查询对话框 (Redesigned)"""

    def __init__(self, calibration_db, parent=None):
        super().__init__(parent)
        self.calibration_db = calibration_db
        self.setWindowTitle("校验历史记录")
        self.setMinimumSize(900, 600)
        self.setStyleSheet("""
            QDialog {
                background: #0d1117;
            }
            QLabel {
                color: #8b949e;
                font-size: 11px;
            }
            QDateEdit {
                padding: 6px 10px;
                border: 1px solid #2d3a4a;
                border-radius: 6px;
                background: #0d1117;
                color: #e8eaed;
            }
            QDateEdit:focus {
                border-color: #f5a623;
            }
            QDateEdit::drop-down {
                border: none;
                background: #1e2a3a;
                border-top-right-radius: 6px;
                border-bottom-right-radius: 6px;
            }
            QCalendarWidget {
                background: #161b22;
                color: #e8eaed;
            }
        """)

        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout()
        layout.setSpacing(12)
        layout.setContentsMargins(16, 12, 16, 12)

        # === 标题 ===
        title = QLabel("📋  校验历史记录")
        title.setStyleSheet("color: #e8eaed; font-size: 16px; font-weight: bold; padding: 4px 0;")
        layout.addWidget(title)

        # === 筛选条件 ===
        filter_group = QGroupBox("查询条件")
        filter_group.setStyleSheet(STYLE_GROUPBOX)

        filter_layout = QGridLayout()
        filter_layout.setSpacing(10)

        filter_layout.addWidget(self._make_label("起始日期:"), 0, 0)
        self.start_date = QDateEdit()
        self.start_date.setCalendarPopup(True)
        self.start_date.setDate(QDate.currentDate().addDays(-30))
        self.start_date.setStyleSheet(STYLE_INPUT)
        filter_layout.addWidget(self.start_date, 0, 1)

        filter_layout.addWidget(self._make_label("结束日期:"), 0, 2)
        self.end_date = QDateEdit()
        self.end_date.setCalendarPopup(True)
        self.end_date.setDate(QDate.currentDate())
        self.end_date.setStyleSheet(STYLE_INPUT)
        filter_layout.addWidget(self.end_date, 0, 3)

        filter_layout.addWidget(self._make_label("扳手 ID:"), 1, 0)
        self.wrench_filter = QLineEdit()
        self.wrench_filter.setPlaceholderText("留空=全部")
        self.wrench_filter.setStyleSheet(STYLE_INPUT)
        filter_layout.addWidget(self.wrench_filter, 1, 1)

        filter_layout.addWidget(self._make_label("操作员:"), 1, 2)
        self.operator_filter = QLineEdit()
        self.operator_filter.setPlaceholderText("留空=全部")
        self.operator_filter.setStyleSheet(STYLE_INPUT)
        filter_layout.addWidget(self.operator_filter, 1, 3)

        # 操作按钮
        btn_row = QHBoxLayout()
        query_btn = QPushButton("🔍  查询")
        query_btn.setStyleSheet(STYLE_BUTTON_PRIMARY)
        query_btn.clicked.connect(self._query)
        btn_row.addWidget(query_btn)

        export_btn = QPushButton("📥  导出 CSV")
        export_btn.setStyleSheet(STYLE_BUTTON)
        export_btn.clicked.connect(self._export)
        btn_row.addWidget(export_btn)

        btn_row.addStretch()
        filter_layout.addLayout(btn_row, 2, 0, 1, 4)

        filter_group.setLayout(filter_layout)
        layout.addWidget(filter_group)

        # === 结果摘要 ===
        self._summary_label = QLabel("共 0 条记录")
        self._summary_label.setStyleSheet("color: #8b949e; font-size: 11px; padding: 2px 0;")
        layout.addWidget(self._summary_label)

        # === 结果表格 ===
        self.table = QTableWidget()
        self.table.setColumnCount(8)
        self.table.setHorizontalHeaderLabels([
            "日期", "扳手 ID", "操作员", "轮次",
            "不合格数", "结果", "标准值", "范围",
        ])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(self.table.SelectRows)
        self.table.setEditTriggers(self.table.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setStyleSheet(STYLE_TABLE)
        self.table.doubleClicked.connect(self._show_detail)

        layout.addWidget(self.table)

        self.setLayout(layout)

    def _make_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet("color: #8b949e; font-size: 11px;")
        return label

    def _query(self):
        start = self.start_date.date().toString("yyyy-MM-dd")
        end = self.end_date.date().toString("yyyy-MM-dd")
        wrench = self.wrench_filter.text().strip() or None
        operator = self.operator_filter.text().strip() or None

        records = self.calibration_db.get_history(
            start_date=start, end_date=end,
            wrench_id=wrench, operator_id=operator,
            limit=500,
        )

        self._summary_label.setText(f"共 {len(records)} 条记录")
        self.table.setRowCount(len(records))
        for row, rec in enumerate(records):
            self.table.setItem(row, 0, QTableWidgetItem(
                rec.get("created_at", "")[:19]))
            self.table.setItem(row, 1, QTableWidgetItem(
                rec.get("wrench_id", "")))
            self.table.setItem(row, 2, QTableWidgetItem(
                rec.get("operator_name", rec.get("operator_id", ""))))
            self.table.setItem(row, 3, QTableWidgetItem(
                "初测" if rec.get("test_round") == 0 else "复测"))

            fail_count = rec.get("fail_count", "")
            fail_item = QTableWidgetItem(str(fail_count))
            if isinstance(fail_count, int) and fail_count > 1:
                fail_item.setForeground(QColor("#f44336"))
            else:
                fail_item.setForeground(QColor("#e8eaed"))
            self.table.setItem(row, 4, fail_item)

            result = rec.get("final_result", "")
            result_item = QTableWidgetItem(result)
            if result == "合格" or "合格" in str(result):
                result_item.setForeground(QColor("#4caf50"))
            elif "不合格" in str(result):
                result_item.setForeground(QColor("#f44336"))
            else:
                result_item.setForeground(QColor("#ff9800"))
            self.table.setItem(row, 5, result_item)

            std = rec.get("standard_value", "")
            self.table.setItem(row, 6, QTableWidgetItem(
                f"{std}" if std else ""))

            lo = rec.get("min_limit", "")
            hi = rec.get("max_limit", "")
            self.table.setItem(row, 7, QTableWidgetItem(
                f"{lo}~{hi}" if lo and hi else ""))

    def _show_detail(self, index):
        row = index.row()
        session_id = self.table.item(row, 0).data(Qt.UserRole)
        if session_id is None:
            return

        session = self.calibration_db.get_session(session_id)
        peaks = self.calibration_db.get_peaks(session_id)

        if not session:
            return

        detail = QMessageBox(self)
        detail.setWindowTitle(f"校验详情 - {session['wrench_id']}")
        detail.setStyleSheet("""
            QMessageBox {
                background: #161b22;
            }
            QLabel {
                color: #e8eaed;
                font-size: 12px;
            }
            QPushButton {
                background: #1e2a3a;
                color: #c9d1d9;
                font-size: 12px;
                padding: 6px 16px;
                border: 1px solid #2d3a4a;
                border-radius: 6px;
                min-width: 60px;
            }
            QPushButton:hover {
                background: #2d3a4a;
            }
        """)

        peak_lines = []
        for p in peaks:
            status = p.get("result", "?")
            value = p.get("peak_value", "")
            peak_lines.append(f"  第{p['seq']}次: {value} N·m → {status}")

        detail.setText(
            f"扳手: {session['wrench_id']}\n"
            f"操作员: {session.get('operator_name', session['operator_id'])}\n"
            f"轮次: {'初测' if session['test_round']==0 else '复测'}\n"
            f"标准值: {session['standard_value']} ± {session['tolerance']}%\n"
            f"范围: {session['min_limit']} ~ {session['max_limit']} N·m\n"
            f"不合格数: {session['fail_count']}\n"
            f"结果: {session['final_result']}\n"
            f"\n峰值:\n" + "\n".join(peak_lines)
        )
        detail.exec_()

    def _export(self):
        if self.table.rowCount() == 0:
            QMessageBox.warning(self, "导出失败", "当前没有数据可导出")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "导出 CSV", "calibration_history.csv",
            "CSV 文件 (*.csv)")
        if not path:
            return

        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                headers = [self.table.horizontalHeaderItem(i).text()
                          for i in range(self.table.columnCount())]
                writer.writerow(headers)
                for row in range(self.table.rowCount()):
                    row_data = []
                    for col in range(self.table.columnCount()):
                        item = self.table.item(row, col)
                        row_data.append(item.text() if item else "")
                    writer.writerow(row_data)
            QMessageBox.information(self, "导出成功",
                                    f"已导出 {self.table.rowCount()} 条记录到:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", str(e))
