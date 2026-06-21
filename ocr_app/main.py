"""OCR 数字识别 — 基于 HOG + KNN 的实时数字分类器

处理流程:
1. 每0.2秒从摄像头提取一帧
2. 截取ROI区域 → 灰度 → OTSU二值化
3. 垂直投影切分单个数字
4. HOG特征 + KNN分类器识别每个数字
5. 组装数值 → 显示 → 峰值分析
"""

import sys
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, List
from collections import deque
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont, QFontDatabase
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFrame, QSplitter, QStatusBar, QMessageBox,
)

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from utils.logger import get_logger, setup_logging


# ====================== HOG + KNN 数字分类器 ======================
class DigitClassifier:
    """基于 HOG 特征 + KNN 的数字分类器（0-9）
    
    使用项目已有的 templates (Red-7-segment-digit-recognition-with-opencv-main/data/*.png)
    生成 HOG 特征训练 KNN 模型。
    """

    def __init__(self):
        self._log = get_logger("DigitClassifier")
        self._knn = None
        self._hog = cv2.HOGDescriptor(
            _winSize=(20, 30),
            _blockSize=(10, 10),
            _blockStride=(5, 5),
            _cellSize=(5, 5),
            _nbins=9
        )
        self._train()

    def _train(self):
        """从模板图片训练 KNN 分类器"""
        template_dir = ROOT / "Red-7-segment-digit-recognition-with-opencv-main" / "data"
        if not template_dir.exists():
            self._log.warning("模板目录不存在: %s", template_dir)
            return

        train_data = []
        train_labels = []

        for digit in range(10):
            img_path = template_dir / f"{digit}.png"
            if not img_path.exists():
                self._log.warning("模板缺失: %s", img_path)
                continue
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            # 统一缩放到 20x30
            resized = cv2.resize(img, (20, 30), interpolation=cv2.INTER_AREA)
            _, binary = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)

            # 数据增强
            variations = self._augment(binary)
            for var in variations:
                feat = self._hog.compute(var)
                train_data.append(feat.flatten())
                train_labels.append(float(digit))

            self._log.info("数字 %d 加载完成, 生成 %d 个样本", digit, len(variations))

        if not train_data:
            self._log.error("无训练数据")
            return

        train_data = np.float32(train_data)
        train_labels = np.float32(train_labels).reshape(-1, 1)

        # 创建 KNN 并训练
        self._knn = cv2.ml.KNearest_create()
        self._knn.train(train_data, cv2.ml.ROW_SAMPLE, train_labels)
        self._knn.setDefaultK(3)
        self._log.info("KNN 训练完成: %d 个样本", len(train_data))

    def _augment(self, img: np.ndarray) -> List[np.ndarray]:
        """数据增强生成多个变体（所有输出保持 20x30）"""
        h, w = 30, 20  # 标准尺寸
        results = [img]

        # 平移 ±1 像素
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            results.append(shifted)

        # 缩放（直接 resize 到 20x30）
        for scale in [0.92, 0.96, 1.04, 1.08]:
            new_w, new_h = max(4, int(w * scale)), max(4, int(h * scale))
            if new_w > w or new_h > h:
                # 放大：直接 resize，不 pad
                scaled = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
                results.append(scaled)
            else:
                scaled = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
                padded = np.zeros((h, w), dtype=np.uint8)
                ox, oy = (w - new_w) // 2, (h - new_h) // 2
                padded[oy:oy + new_h, ox:ox + new_w] = scaled
                results.append(padded)

        return results

    def predict(self, char_img: np.ndarray) -> Optional[tuple]:
        """预测单个字符
        
        Returns:
            (digit, confidence) 或 None
        """
        if self._knn is None or char_img is None or char_img.size < 20:
            return None

        try:
            # 统一尺寸
            resized = cv2.resize(char_img, (20, 30), interpolation=cv2.INTER_AREA)
            feat = self._hog.compute(resized).flatten().reshape(1, -1)
            feat = np.float32(feat)

            ret, results, neighbours, dists = self._knn.findNearest(feat, 3)

            # 置信度：基于最近邻的距离
            avg_dist = np.mean(dists)
            confidence = max(0.0, min(1.0, 1.0 - avg_dist / 5000.0))

            digit = int(results[0][0])
            return (digit, confidence)

        except Exception as e:
            self._log.debug("预测异常: %s", e)
            return None

    def is_ready(self) -> bool:
        return self._knn is not None


# ====================== 多数字识别器 ======================
class MultiDigitRecognizer:
    """从 ROI 中识别多位数字"""

    def __init__(self):
        self._log = get_logger("DigitRecognizer")
        self._classifier = DigitClassifier()
        self._char_widths = []  # 字符宽度统计

    def recognize(self, gray_roi: np.ndarray) -> Optional[float]:
        """识别 ROI 中的多位数字"""
        if gray_roi is None or gray_roi.size < 30 or not self._classifier.is_ready():
            return None

        # 1. CLAHE 增强
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray_roi)

        # 2. 高斯去噪
        blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)

        # 3. OTSU 二值化
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

        # 4. 形态学清理
        kernel = np.ones((2, 2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        # 5. 取反（确保数字是白色前景）
        if np.mean(binary > 0) > 0.5:
            binary = 255 - binary

        # 6. 垂直投影切分字符
        chars = self._segment_chars(binary)
        if len(chars) < 2:
            return None

        # 7. 识别每个字符
        digits = []
        confs = []
        for char_img in chars:
            result = self._classifier.predict(char_img)
            if result:
                digit, conf = result
                digits.append(str(digit))
                confs.append(conf)
            else:
                digits.append("?")
                confs.append(0)

        # 8. 校验有效数字
        valid = [d for d in digits if d != "?"]
        if len(valid) < 2:
            return None

        # 9. 组装配数值
        value_str = "".join(d.replace("?", "0") for d in digits)
        try:
            value = float(value_str)
            avg_conf = np.mean(confs) if confs else 0
            self._log.debug("识别: %s = %.1f (置信度: %.2f)", value_str, value, avg_conf)
            return value if avg_conf > 0.2 else None
        except ValueError:
            return None

    def _segment_chars(self, binary: np.ndarray) -> List[np.ndarray]:
        """垂直投影切分字符"""
        h, w = binary.shape
        proj = np.sum(binary > 0, axis=0) / max(h, 1)
        threshold = max(np.max(proj) * 0.12, 0.05)

        # 找连续列区域
        regions = []
        in_char = False
        start = 0
        for x in range(w):
            if proj[x] > threshold:
                if not in_char:
                    start = x
                    in_char = True
            else:
                if in_char:
                    gap = x - start
                    if gap >= 4:  # 至少 4 像素宽
                        regions.append((start, x))
                    in_char = False
        if in_char and w - start >= 4:
            regions.append((start, w))

        # 过滤：太宽（粘连）或太窄
        chars = []
        for s, e in regions:
            cw = e - s
            if cw > w * 0.55:
                continue
            if cw > h * 1.3:
                continue

            char_img = binary[:, s:e]
            # 水平投影裁剪（去除上下空白）
            h_proj = np.sum(char_img > 0, axis=1)
            h_thresh = np.max(h_proj) * 0.10
            rows = np.where(h_proj > h_thresh)[0]
            if len(rows) > 0:
                char_img = char_img[rows[0]:rows[-1] + 1, :]

            if char_img.size > 20:
                chars.append(char_img)

        return chars


# ====================== ROI 检测 ======================
class ROIFinder:
    def __init__(self):
        self._roi = None
        self._log = get_logger("ROIFinder")
        self._retry_counter = 0

    def find(self, frame: np.ndarray) -> Optional[tuple]:
        """检测ROI区域 - 优化版"""
        if self._roi is not None:
            self._retry_counter += 1
            # 每 300 帧重新检测一次（约60秒）
            if self._retry_counter < 300:
                return self._roi
            self._retry_counter = 0

        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        all_candidates = []
        
        # 尝试更多HSV范围组合
        hsv_configs = [
            (0, 10, 30, 30),
            (0, 10, 40, 40),
            (0, 10, 50, 50),
            (0, 15, 30, 30),
            (0, 15, 40, 40),
            (0, 20, 30, 30),
        ]
        
        for h_min, h_max, s_min, v_min in hsv_configs:
            m1 = cv2.inRange(hsv, np.array([h_min, s_min, v_min]), np.array([h_max, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([165, s_min, v_min]), np.array([180, 255, 255]))
            mask = cv2.bitwise_or(m1, m2)

            # 增加更多形态学核尺寸
            for ksize in [(7, 7), (11, 11), (15, 15), (21, 21), (31, 31)]:
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, ksize)
                closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                
                # 开运算去噪
                opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN,
                                         cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
                
                cnts, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for c in cnts:
                    area = cv2.contourArea(c)
                    bx, by, bw, bh = cv2.boundingRect(c)
                    
                    # 放宽过滤条件
                    if area < max(h * w * 0.0003, 20):  # 降低面积阈值
                        continue
                    
                    aspect = bw / max(bh, 1)
                    if aspect < 0.15 or aspect > 8.0:  # 放宽宽高比
                        continue
                    
                    # 过滤贴边
                    if bx < 2 or by < 2 or bx + bw > w - 2 or by + bh > h - 2:
                        continue
                    
                    all_candidates.append((area, bx, by, bw, bh))
        
        if not all_candidates:
            return self._roi
        
        # 按面积排序
        all_candidates.sort(key=lambda c: c[0], reverse=True)
        
        # 去重
        seen = set()
        valid_regions = []
        
        for area, bx, by, bw, bh in all_candidates[:30]:  # 取前30个
            key = (bx // 15, by // 15, bw // 15, bh // 15)
            if key in seen:
                continue
            seen.add(key)
            valid_regions.append((bx, by, bw, bh))
            
            if len(valid_regions) >= 15:
                break
        
        if not valid_regions:
            return self._roi
        
        # 合并所有候选区域
        min_x = min(r[0] for r in valid_regions)
        min_y = min(r[1] for r in valid_regions)
        max_x = max(r[0] + r[2] for r in valid_regions)
        max_y = max(r[1] + r[3] for r in valid_regions)
        
        merged_w = max_x - min_x
        merged_h = max_y - min_y
        
        # 增加边界扩展
        px = int(merged_w * 0.25)
        py = int(merged_h * 0.30)
        
        fx = max(0, min_x - px)
        fy = max(0, min_y - py)
        fw = min(w - fx, merged_w + px * 2)
        fh = min(h - fy, merged_h + py * 2)
        
        self._roi = (fx, fy, fw, fh)
        self._log.info("ROI: (%d,%d,%d,%d), 候选数: %d", fx, fy, fw, fh, len(valid_regions))
        self._retry_counter = 0
        
        return self._roi

    def reset(self):
        self._roi = None
        self._retry_counter = 0


# ====================== 峰值检测 ======================
class PeakDetector:
    def __init__(self):
        self._vals = deque(maxlen=20)
        self._max_val = 0.0
        self._rising = False

    def feed(self, v: float) -> Optional[float]:
        self._vals.append(v)
        if v > 3.0 and len(self._vals) >= 5:
            recent = list(self._vals)[-5:]
            if not self._rising and all(recent[i] <= recent[i+1] for i in range(4)):
                self._rising = True
        if v > self._max_val:
            self._max_val = v
        if self._rising and self._max_val > 3.0 and len(self._vals) >= 5:
            recent = list(self._vals)[-3:]
            if np.mean(recent) < self._max_val * 0.97:
                peak = self._max_val
                self.reset()
                return peak
        return None

    def reset(self):
        self._vals.clear()
        self._max_val = 0.0
        self._rising = False


# ====================== 数字显示 ======================
class DigitDisplay(QFrame):
    def __init__(self, label: str, unit: str = "N·m", color: str = "#f5a623"):
        super().__init__()
        self.setMinimumHeight(115)
        self.setMaximumHeight(150)
        self.setStyleSheet("DigitDisplay { background: #0d1117; border: 2px solid #2d3a4a; border-radius: 10px; }")
        l = QVBoxLayout()
        l.setContentsMargins(14, 8, 14, 10)
        lbl = QLabel(label)
        lbl.setStyleSheet("color:#8b949e;font-size:12px;font-weight:600;")
        lbl.setAlignment(Qt.AlignCenter)
        l.addWidget(lbl)
        self._v = QLabel("---")
        self._v.setAlignment(Qt.AlignCenter)
        f = QFont("Consolas", 36, QFont.Bold)
        self._v.setFont(f)
        self._v.setStyleSheet(f"color:{color};")
        l.addWidget(self._v)
        u = QLabel(unit)
        u.setStyleSheet("color:#5a6a7a;font-size:12px;")
        u.setAlignment(Qt.AlignCenter)
        l.addWidget(u)
        self.setLayout(l)

    def set_value(self, v: float):
        self._v.setText(f"{v:.1f}")

    def set_color(self, c: str):
        self._v.setStyleSheet(f"color:{c};font-size:36px;font-weight:bold;")


# ====================== 主窗口 ======================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self._log = get_logger("MainWindow")
        self._collecting = False
        self._current_value = None
        self._peak_count = 0

        self._recognizer = MultiDigitRecognizer()
        self._roi_finder = ROIFinder()
        self._peak_detector = PeakDetector()
        self._camera = None

        self._setup_ui()
        self._open_camera()
        self._setup_timer()

    def _setup_ui(self):
        self.setWindowTitle("扭矩峰值采集系统 — HOG+KNN 识别")
        self.setMinimumSize(1050, 650)
        self.setStyleSheet("""
            QMainWindow { background: #0d1117; }
            QWidget { color: #e8eaed; }
            QStatusBar { background: #161b22; color: #8b949e;
                border-top: 1px solid #2d3a4a; font-size: 12px; padding: 2px 8px; }
        """)
        cw = QWidget()
        root = QHBoxLayout()
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)
        sp = QSplitter(Qt.Horizontal)
        sp.setHandleWidth(1)

        left = QWidget()
        lv = QVBoxLayout()
        lv.setContentsMargins(0, 0, 0, 0)
        self._preview = QLabel("摄像头画面")
        self._preview.setAlignment(Qt.AlignCenter)
        self._preview.setMinimumSize(540, 420)
        self._preview.setStyleSheet("background:#000;border:1px solid #2d3a4a;border-radius:6px;color:#2d3a4a;font-size:16px;")
        lv.addWidget(self._preview, 1)
        self._roi_label = QLabel("⏳ ROI 检测中...")
        self._roi_label.setStyleSheet("color:#f5a623;font-size:11px;padding:3px 0;font-weight:600;")
        self._roi_label.setAlignment(Qt.AlignCenter)
        lv.addWidget(self._roi_label)
        left.setLayout(lv)

        right = QWidget()
        rv = QVBoxLayout()
        rv.setContentsMargins(8, 0, 0, 0)
        rv.setSpacing(10)
        self._cur = DigitDisplay("当前扭矩", "N·m", "#f5a623")
        rv.addWidget(self._cur)
        self._peak = DigitDisplay("最大扭矩", "N·m", "#00d4ff")
        rv.addWidget(self._peak)
        self._hint = QLabel("点击「开始采集」启动")
        self._hint.setStyleSheet("color:#5a6a7a;font-size:12px;padding:4px;")
        self._hint.setAlignment(Qt.AlignCenter)
        rv.addWidget(self._hint)
        rv.addStretch()

        btn = QHBoxLayout()
        btn.setSpacing(10)
        self._start_btn = QPushButton("▶  开始采集")
        self._start_btn.setStyleSheet("QPushButton{background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #f5a623, stop:1 #ff8c00);color:#000;font-weight:bold;border:none;border-radius:6px;padding:12px 28px;font-size:15px;}QPushButton:hover{background:#ffb84d;}")
        self._start_btn.clicked.connect(self._toggle)
        btn.addWidget(self._start_btn)
        self._reset_btn = QPushButton("↺  重置")
        self._reset_btn.setStyleSheet("QPushButton{background:#1e2a3a;color:#c9d1d9;border:1px solid #2d3a4a;border-radius:6px;padding:12px 20px;font-size:14px;}QPushButton:hover{background:#2d3a4a;}")
        self._reset_btn.clicked.connect(self._reset)
        btn.addWidget(self._reset_btn)
        rv.addLayout(btn)
        right.setLayout(rv)

        sp.addWidget(left)
        sp.addWidget(right)
        sp.setStretchFactor(0, 7)
        sp.setStretchFactor(1, 4)
        sp.setSizes([580, 370])
        root.addWidget(sp)
        cw.setLayout(root)
        self.setCentralWidget(cw)
        self._sb = QStatusBar()
        self._sb.showMessage("就绪")
        self.setStatusBar(self._sb)

        # 显示引擎状态
        if self._recognizer._classifier.is_ready():
            self._roi_label.setText("识別引擎: HOG+KNN ✓ (0-9 模板已加载)")
            self._roi_label.setStyleSheet("color:#4caf50;font-size:11px;padding:3px 0;font-weight:600;")

    def _open_camera(self):
        try:
            from frame_source.camera_source import CameraSource
            self._camera = CameraSource(device_id=0, width=640, height=480)
            if not self._camera.open():
                QMessageBox.warning(self, "错误", "无法打开摄像头")
                self._camera = None
            else:
                self._log.info("摄像头已打开")
        except Exception as e:
            self._log.error("摄像头初始化失败: %s", e)

    def _setup_timer(self):
        self._timer = QTimer()
        self._timer.timeout.connect(self._process_one_frame)
        self._timer.start(200)

    def _process_one_frame(self):
        if self._camera is None:
            return
        try:
            ret, frame = self._camera.read()
            if not ret or frame is None:
                return
        except Exception as e:
            self._log.error("读取摄像头失败: %s", e)
            return

        roi = self._roi_finder.find(frame)
        if roi is None:
            self._refresh_preview(frame, None)
            return

        x, y, w, h = roi
        roi_img = frame[y:y + h, x:x + w]

        gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
        value = self._recognizer.recognize(gray)

        if value is not None:
            self._current_value = value
            self._cur.set_value(value)
            self._log.debug("识别值: %.1f", value)
            if self._collecting:
                peak = self._peak_detector.feed(value)
                if peak is not None:
                    self._on_peak_captured(peak)

        self._refresh_preview(frame, roi)

    def _refresh_preview(self, frame: np.ndarray, roi: Optional[tuple]):
        display = frame.copy()
        h, w = frame.shape[:2]
        if roi:
            x, y, rw, rh = roi
            cv2.rectangle(display, (x, y), (x + rw, y + rh), (0, 255, 0), 2)
            cv2.putText(display, "ROI", (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        if self._current_value is not None:
            cv2.putText(display, f"{self._current_value:.1f} N·m", (w - 220, h - 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        status = "● 采集中" if self._collecting else "○ 待机"
        color = (0, 255, 0) if self._collecting else (180, 180, 180)
        cv2.putText(display, status, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        qi = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        px = QPixmap.fromImage(qi)
        self._preview.setPixmap(px.scaled(self._preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        if roi:
            self._roi_label.setText(f"ROI: ({roi[0]},{roi[1]},{roi[2]},{roi[3]})")
            self._roi_label.setStyleSheet("color:#4caf50;font-size:11px;padding:3px 0;font-weight:600;")

    def _on_peak_captured(self, peak_value: float):
        self._peak_count += 1
        self._peak.set_value(peak_value)
        self._peak.set_color("#00d4ff")
        self._hint.setText(f"✅ 第{self._peak_count}次峰值: {peak_value:.1f} N·m")
        self._hint.setStyleSheet("color:#4caf50;font-size:13px;padding:4px;font-weight:bold;")
        self._stop_collecting()
        QTimer.singleShot(100, lambda: QMessageBox.information(
            self, "峰值捕获",
            f"第 {self._peak_count} 次测试完成\n最大扭矩: {peak_value:.1f} N·m\n\n"
            f"点击「确定」后，再次点击「开始采集」进行下一次测试"
        ))

    def _toggle(self):
        if self._collecting:
            self._stop_collecting()
        else:
            self._start_collecting()

    def _start_collecting(self):
        self._collecting = True
        self._peak_detector.reset()
        self._hint.setText("● 峰值采集中...")
        self._hint.setStyleSheet("color:#f5a623;font-size:12px;padding:4px;font-weight:bold;")
        self._sb.showMessage("采集中，等待峰值捕获...")
        self._start_btn.setText("■  停止采集")
        self._start_btn.setStyleSheet("QPushButton{background:#c0392b;color:#fff;font-weight:bold;border:none;border-radius:6px;padding:12px 28px;font-size:15px;}QPushButton:hover{background:#e74c3c;}")

    def _stop_collecting(self):
        self._collecting = False
        self._hint.setText("点击「开始采集」进行下一次测试")
        self._hint.setStyleSheet("color:#5a6a7a;font-size:12px;padding:4px;")
        self._sb.showMessage("就绪")
        self._start_btn.setText("▶  开始采集")
        self._start_btn.setStyleSheet("QPushButton{background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #f5a623, stop:1 #ff8c00);color:#000;font-weight:bold;border:none;border-radius:6px;padding:12px 28px;font-size:15px;}QPushButton:hover{background:#ffb84d;}")

    def _reset(self):
        self._current_value = None
        self._peak_count = 0
        self._collecting = False
        self._cur.set_value(0)
        self._peak.set_value(0)
        self._peak_detector.reset()
        self._roi_finder.reset()
        self._hint.setText("已重置")
        self._hint.setStyleSheet("color:#5a6a7a;font-size:12px;padding:4px;")
        self._sb.showMessage("已重置")

    def closeEvent(self, event):
        self._timer.stop()
        if self._camera:
            self._camera.release()
        event.accept()


def main():
    setup_logging()
    app = QApplication(sys.argv)
    f = QFontDatabase.systemFont(QFontDatabase.GeneralFont)
    f.setPointSize(10)
    app.setFont(f)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
