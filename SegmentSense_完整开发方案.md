# SegmentSense — 扭矩扳手校验自动识别记录系统 完整开发方案

> 版本: v2.0 ｜ 基于原始方案 + 评估反馈修订 ｜ 2026-06-07

---

## 一、需求概述

### 1.1 使用场景

工业扭矩扳手校验测试台。操作流程:

1. 电脑开机，打开 SegmentSense 软件
2. 调整好固定摄像头对准检测仪显示屏
3. 扫描扳手上的二维码（或手动输入扳手 ID）
4. 点击"开始校验"，摄像头自动连续采集扭矩数据
5. 系统自动完成 5 次施力的峰值捕获，操作员无需在旁值守
6. 5 次测试完成后，操作员回到电脑前：
   - 查看测试结果（合格/不合格）
   - 操作数据（保存、重测、修改备注等）
   - 点击下一个扳手，重复流程

### 1.2 关键设计约束

| 约束项 | 说明 |
|--------|------|
| 单人操作 | 但非实时交互——施力时无需看屏幕，完成后统一处理 |
| 摄像头 | 固定支架安装，对准检测仪数码管显示区域 |
| 识别格式 | 红色 7 段数码管，`888.8` 类格式，但小数点位置不固定 |
| ROI 方式 | 支持手动框选 + 自动识别两种模式 |
| 扳手信息 | 二维码扫码 / 手动输入 / 扳手信息库查询 |
| 开发验证 | 先用本地视频文件开发测试，后期切换到 USB 摄像头 |
| 运行平台 | Windows 10/11 + Python 3.10+ |

---

## 二、系统架构

### 2.1 整体架构图

```
┌──────────────────────────────────────────────────────────┐
│                    GUI (PyQt5, 主线程)                      │
│  - 摄像头预览 / 视频播放                                  │
│  - 用户交互（按钮、输入框、状态面板）                      │
│  - 结果展示（峰值列表、趋势图）                            │
│  - 设置界面（ROI配置、摄像头选择、系统参数）               │
└────────────────────┬─────────────────────────────────────┘
                     │ Signal/Slot (跨线程通信)
                     ▼
┌──────────────────────────────────────────────────────────┐
│                    Core Engine (Worker 线程)               │
│                                                            │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────┐  │
│  │  帧源管理      │  │  图像处理     │  │  峰值捕获         │  │
│  │  FrameSource  │→ │  Pipeline    │→ │  PeakDetector   │  │
│  │              │  │              │  │                  │  │
│  │  - 摄像头     │  │  - 红色增强  │  │  - 上升/稳定/下降 │  │
│  │  - 视频文件   │  │  - 抗频闪    │  │  - 峰值锁定       │  │
│  │  - 单帧图片   │  │  - ROI裁剪   │  │  - 超时保护       │  │
│  └──────┬───────┘  │  - 7段码解码  │  └────────┬────────┘  │
│         │          └──────────────┘           │            │
│         │                                     │            │
│         ▼                                     ▼            │
│  ┌────────────────────────────────────────────────────┐    │
│  │                数据管理层 (DataManager)               │    │
│  │  - 扳手信息库 (dict + JSON)                        │    │
│  │  - 校验记录 (SQLite)                               │    │
│  │  - 截图保存                                        │    │
│  └────────────────────────────────────────────────────┘    │
└──────────────────────────────────────────────────────────┘
```

### 2.2 模块划分

| 模块 | 职责 | 关键类/文件 |
|------|------|------------|
| `frame_source/` | 帧源抽象，支持摄像头/视频文件/图片 | `FrameSource`(基类), `CameraSource`, `VideoFileSource` |
| `processing/` | 图像处理流水线 | `RedEnhancer`, `AntiFlicker`, `SevenSegmentDecoder` |
| `peak_detection/` | 峰值捕获算法 | `PeakDetector`, `TorqueStateMachine` |
| `data/` | 数据持久化 | `WrenchDB`, `CalibrationDB`, `ScreenshotManager` |
| `audio/` | 音频反馈 | `AudioFeedback` (TTS + 提示音) |
| `ui/` | PyQt5 界面 | `MainWindow`, `CalibrationPanel`, `SettingsDialog` |
| `config/` | 配置管理 | `ConfigManager`, `config.yaml` |
| `utils/` | 工具函数 | `logging_setup`, `image_utils` |

---

## 三、帧源抽象层（视频开发验证支持）

### 3.1 FrameSource 接口

统一帧源接口, 开发时用视频文件, 部署时切到摄像头:

```python
from abc import ABC, abstractmethod
import numpy as np

class FrameSource(ABC):
    @abstractmethod
    def open(self) -> bool: ...
    @abstractmethod
    def read(self) -> tuple[bool, np.ndarray | None]: ...
    @abstractmethod
    def release(self): ...
    @property
    @abstractmethod
    def fps(self) -> float: ...
    @property
    @abstractmethod
    def frame_count(self) -> int: ...
```

### 3.2 实现类

| 类 | 后端 | 用途 |
|-----|------|------|
| `CameraSource` | `cv2.VideoCapture(device_id)` | 生产环境 USB 摄像头 |
| `VideoFileSource` | `cv2.VideoCapture(file_path)` | 开发环境录制好的测试视频 |
| `ImageSequenceSource` | 帧序列列表 | 测试/调试工具 |

切换方式：配置文件一行修改 `frame_source.type: "video" | "camera"`

### 3.3 开发流程建议

```
第1步: 使用手机/USB摄像头录制一段真实校验过程的视频
       - 包含完整5次施力过程
       - 不同光照条件、不同角度各录一段

第2步: 用 VideoFileSource 开发所有算法模块
       - 7段码识别
       - 峰值捕获
       - 流程控制

第3步: 切到 CameraSource 上线验证
       - 调整曝光参数
       - 验证实时性能
```

---

## 四、图像处理流水线

### 4.1 整体流程

```
原始帧
  │
  ▼
┌─────────────────────┐
│  1. ROI裁剪           │  ← 根据配置区域的坐标裁剪
│     (Crop to ROI)    │     支持手动/自动两种模式
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  2. 红色增强          │  ← HSV 红色掩膜 + 红色通道加权
│     (Red Enhance)    │     大幅降低绿色/蓝色背景干扰
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  3. 抗频闪合成        │  ← 连续 N 帧逐像素取最大值
│     (AntiFlicker)    │     消除 PWM 频闪导致数字残缺
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  4. 二值化            │  ← OTSU 自适应阈值
│     (Binarization)   │     将数码管转为纯黑白
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  5. 数字区域定位      │  ← 投影法 + 轮廓检测
│     (Digit Locate)   │     找到每个数字的精确边界
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  6. 7段码解码         │  ← 每数字提取7段状态
│     (Segment Decode) │     → 查表得到数字
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  7. 小数点检测        │  ← 小数点位独立检测
│     (DP Detection)   │     确定数值精度
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  8. 格式校验          │  ← 正则约束 + 合理性检查
│     (Validation)     │     丢弃异常值
└─────────────────────┘
```

### 4.2 红色增强模块

```python
def enhance_red(frame: np.ndarray) -> np.ndarray:
    """红色数码管增强"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # HSV 红色范围（红在 HSV 中分布在 0° 附近和 180° 附近两个区间）
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(mask1, mask2)

    # 形态学去噪
    kernel = np.ones((3,3), np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)

    # 提取红色区域（保留原始亮度，增强对比度）
    enhanced = cv2.bitwise_and(frame, frame, mask=red_mask)

    # 转为灰度
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

    # CLAHE 局部对比度增强
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    return clahe.apply(gray)
```

### 4.3 抗频闪合成

```python
from collections import deque

class AntiFlicker:
    """多帧最大值合成抗频闪"""
    def __init__(self, buffer_size: int = 4):
        self.buffer = deque(maxlen=buffer_size)

    def process(self, gray_frame: np.ndarray) -> np.ndarray:
        self.buffer.append(gray_frame)
        if len(self.buffer) < 2:
            return gray_frame
        # 逐像素取最大值
        result = np.maximum.reduce(list(self.buffer))
        return result
```

### 4.4 7 段码解码（核心算法）

这是整个系统最核心的算法。7 段数码管的标准布局：

```
   ╔══╗       ╔══╗       ╔══╗       ╔══╗
  ║    ║     ║    ║     ║    ║     ║    ║
   ╚══╝       ╚══╝       ╚══╝       ╚══╝
  段位编号:
    --- a ---
   |         |
   f         b
   |         |
    --- g ---
   |         |
   e         c
   |         |
    --- d ---  (dp 小数点)
```

**算法步骤：**

```
Step 1: 从二值化 ROI 中, 通过水平投影找到数字行区域
Step 2: 在数字行区域内, 通过垂直投影切割每个字符
Step 3: 对每个切割出的字符:
   a. 划分 7 段检测区域 (利用数字 bounding box 的比例)
   b. 对每段区域, 计算前景像素比例
   c. 比例 > 阈值 → 该段亮起 (1), 否则灭 (0)
   d. 7 位 bit → 查表得到数字 0-9
Step 4: 检测小数点位置（在数字间隙底部查找小圆点）
Step 5: 根据小数点位置确定数值精度
```

**段码查表：**

```python
# 7 段码 [a, b, c, d, e, f, g] → 数字映射
SEGMENT_MAP = {
    (1,1,1,1,1,1,0): 0,
    (0,1,1,0,0,0,0): 1,
    (1,1,0,1,1,0,1): 2,
    (1,1,1,1,0,0,1): 3,
    (0,1,1,0,0,1,1): 4,
    (1,0,1,1,0,1,1): 5,
    (1,0,1,1,1,1,1): 6,
    (1,1,1,0,0,0,0): 7,
    (1,1,1,1,1,1,1): 8,
    (1,1,1,1,0,1,1): 9,
}
```

**双模验证（替代 EasyOCR + 笔划）：**

真正的双模互补方案，无需任何 ML 模型：

| 模式 | 方法 | 优点 | 缺点 | 适用场景 |
|------|------|------|------|---------|
| **主路：7段码解码** | 检测 7 段灯位 → 查表 | 极快 (<3ms), 极准 | 对严重残缺敏感 | 常规画面 |
| **辅路：数字模板匹配** | 预生成各数字模板 → NCC 匹配 | 对残缺容错强 | 精度稍低 | 部分段损坏/遮挡 |

**裁决逻辑：**

```python
def decode_value(roi_binary):
    """双模数字识别"""
    # 主路: 7段码解码
    seg_result = decode_seven_segment(roi_binary)

    # 辅路: 模板匹配
    tmpl_result = match_templates(roi_binary)

    if seg_result.confidence > 0.95:
        return seg_result.value  # 主路高置信度，直接采纳

    if tmpl_result.confidence > 0.95:
        return tmpl_result.value  # 辅路高置信度，直接采纳

    if seg_result.value == tmpl_result.value:
        return seg_result.value  # 两路一致

    # 两路不一致，取置信度高者
    chosen = seg_result if seg_result.confidence >= tmpl_result.confidence else tmpl_result
    if chosen.confidence > 0.85:
        return chosen.value

    return None  # 识别失败
```

### 4.5 小数点位置处理（关键）

因为不同检测仪的小数点位置可能不同（如 `888.8`、`888.8`、`88.88`），需要动态检测：

```python
def detect_decimal_point(digit_rects: list, roi_binary: np.ndarray) -> int:
    """
    检测小数点位，返回小数点应在的位置（从右数第几位之后）。
    例如 888.8 → 返回 1（右边第1位后）
         88.88 → 返回 2（右边第2位后）

    检测方法：
    1. 在两个数字垂直切割区域之间的底部区域
    2. 查找小圆形白色区域（3-5 像素直径）
    3. 如果存在 → 小数点在此间隙
    """
    for i in range(len(digit_rects) - 1):
        x1 = digit_rects[i][0] + digit_rects[i][2]  # 前数字右边界
        x2 = digit_rects[i+1][0]                     # 后数字左边界
        gap_region = roi_binary[:, x1:x2]

        # 在底部 1/3 区域查找圆形轮廓
        h, w = gap_region.shape
        bottom_third = gap_region[int(h*0.6):, :]

        contours, _ = cv2.findContours(bottom_third, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 2 < area < 30:  # 小数点面积范围
                (cx, cy), radius = cv2.minEnclosingCircle(cnt)
                if 1 < radius < 4:
                    return len(digit_rects) - 1 - i  # 从右数的位置

    return 0  # 未检测到小数点
```

---

## 五、峰值捕获算法（细化版）

### 5.1 状态机

```
          ┌──────────┐
    ┌────→│  IDLE    │←──────────────┐
    │     └─────┬────┘               │
    │           │  torque > 5.0      │
    │           ▼                     │
    │     ┌──────────┐               │
    │     │  RISING   │←── (再次上升)  │
    │     └─────┬────┘               │
    │           │ 连续 3 帧上升       │
    │           ▼                     │
    │     ┌──────────┐               │
    │     │ PEAK_CONFIRM│            │
    │     └─────┬────┘               │
    │           │ 1 帧下降(>0.2)      │
    │           ▼                     │
    │     ┌──────────┐               │
    │     │ DECLINING │              │
    │     └─────┬────┘               │
    │           │ 连续 2 帧 < 98%    │
    │           ▼                     │
    │     ┌──────────┐               │
    │     │  LOCKED   │─→ 记录峰值     │
    │     └──────────┘               │
    │                                │
    │  [超时 20 秒] ──→ 取当前最大值    │
    └────────────────────────────────┘
```

### 5.2 算法参数表

| 参数 | 值 | 说明 |
|------|-----|------|
| 历史队列长度 | 15 帧 | ~0.5 秒 @ 30fps |
| 最小有效扭矩 | 5.0 N·m | 低于此值忽略 |
| 上升检测 | 连续 3 帧递增 | 标记为上升趋势 |
| 噪声阈值 | 0.2 N·m | 小于此视为噪声 |
| 下降确认阈值 | 峰值 × 98% | 低于此视为确认下降 |
| 下降确认帧数 | 连续 2 帧 | 确认下降趋势持续 |
| 超时时间 | 20 秒 | 单次施力超时保护 |
| 稳定窗口 | 5 帧 | 峰值附近取平均 |

### 5.3 边界场景处理

| 场景 | 处理方式 |
|------|---------|
| **抖动峰值** | 锁定后 1 秒内不重复触发（去抖锁定期） |
| **快降场景** | 单帧降幅 > 5 N·m 视为"紧急下降"，跳过 2 帧确认直接锁定 |
| **假性上升** | 历史最大值更新在上升标记后才生效，避免初始微动误触 |
| **连续平顶** | 平顶持续 3 帧以上 → 直接确认当前值为峰值（硬件峰值保持信号） |
| **断帧恢复** | 连续 3 帧识别失败 → 告警, 峰值状态保持不变, 恢复后继续 |

### 5.4 完整算法逻辑

```python
class PeakDetector:
    def __init__(self, config: dict):
        self.history = deque(maxlen=15)
        self.state = "IDLE"
        self.peak_candidate = 0.0
        self.rise_count = 0
        self.decline_count = 0
        self.lock_until = 0  # 去锁时间戳
        self.config = config

    def feed(self, torque: float | None, timestamp: float) -> DetectionResult:
        """输入当前帧扭矩值，返回峰值检测结果"""
        if torque is None:
            return DetectionResult.DETECTING

        # 去锁检查
        if self.state == "LOCKED" and timestamp - self.lock_until < 1.0:
            return DetectionResult.DETECTING

        # 过滤无效值
        if torque < self.config["min_valid_torque"]:
            if self.state in ("RISING", "PEAK_CONFIRM", "DECLINING"):
                pass  # 可能已经拉高扭矩，继续检测
            else:
                return DetectionResult.DETECTING

        self.history.append(torque)

        if self.state == "IDLE":
            if self._is_rising() and self.rise_count >= 3:
                self.state = "RISING"

        elif self.state == "RISING":
            # 上升阶段，持续更新候选峰值
            self.peak_candidate = max(self.peak_candidate, torque)
            if self._is_rising():
                self.rise_count += 1
            elif self._is_falling(torque):
                # 出现下降 → 进入候选确认
                self.state = "PEAK_CONFIRM"
            else:
                self.rise_count = 0

        elif self.state == "PEAK_CONFIRM":
            # 取最近 10 帧最大值作为候选
            self.peak_candidate = max(list(self.history)[-10:])
            if self._is_falling(torque):
                self.decline_count += 1
                if self.decline_count >= 2:
                    self.state = "DECLINING"
                    return self._lock_peak(timestamp)
            elif self._is_rising():
                # 重新上升 → 回到 RISING
                self.state = "RISING"
                self.decline_count = 0

        elif self.state == "DECLINING":
            # 已锁定峰值，等待状态重置
            pass

        # 超时检测
        if self.state in ("RISING", "PEAK_CONFIRM"):
            elapsed = timestamp - self._get_first_rise_time()
            if elapsed > self.config["timeout"]:
                return self._lock_peak(timestamp)

        return DetectionResult.DETECTING

    def _is_rising(self) -> bool:
        if len(self.history) < 3:
            return False
        return (self.history[-3] < self.history[-2] < self.history[-1])

    def _is_falling(self, current: float) -> bool:
        return current < (self.peak_candidate * self.config["decline_ratio"])

    def _lock_peak(self, timestamp):
        self.state = "LOCKED"
        self.lock_until = timestamp
        return DetectionResult(
            peak=self.peak_candidate,
            locked=True,
            timestamp=timestamp
        )
```

---

## 六、三线程架构（详细设计）

### 6.1 线程职责

| 线程 | 职责 | 关键点 |
|------|------|--------|
| **主线程 (GUI)** | PyQt5 界面渲染、按钮、表格、状态显示 | 绝不阻塞 |
| **采集线程 (Capture)** | FrameSource 循环读帧，打时间戳，放入处理队列 | 纯推入，不解耦 |
| **处理线程 (Processing)** | 从队列取帧 → 图像处理 → 识别 → 峰值检测 → 发信号回 GUI | 跟不上自动丢帧 |

### 6.2 通信机制

```
采集线程                   处理线程                    GUI 主线程
   │                        │                          │
   │── push(frame,ts) ─────→│                          │
   │                        │── process() ──→          │
   │                        │                          │
   │                        │← signal: frame_ready ───→│  (预览画面)
   │                        │← signal: torque_update ─→│  (实时扭矩)
   │                        │← signal: peak_locked ───→│  (峰值锁定)
   │                        │← signal: status_change ─→│  (状态更新)
   │                        │← signal: error ─────────→│  (异常上报)
```

### 6.3 伪代码实现

```python
class CaptureWorker(QThread):
    """采集线程"""
    def __init__(self, frame_source: FrameSource, queue: Queue):
        super().__init__()
        self.source = frame_source
        self.queue = queue
        self.running = False

    def run(self):
        self.running = True
        while self.running:
            ret, frame = self.source.read()
            if not ret:
                self.msleep(10)
                continue
            timestamp = time.time()
            # 如果队列满了，丢弃旧帧（处理跟不上时）
            if not self.queue.full():
                self.queue.put((frame, timestamp))
            else:
                try:
                    self.queue.get_nowait()  # 丢弃最旧的一帧
                    self.queue.put((frame, timestamp))
                except Empty:
                    pass

class ProcessingWorker(QThread):
    """处理线程"""
    # 信号
    frame_ready = pyqtSignal(np.ndarray, float)   # 预览帧
    torque_update = pyqtSignal(float, float)       # 当前扭矩, 时间戳
    peak_locked = pyqtSignal(float, float)         # 锁定峰值, 时间戳
    status_change = pyqtSignal(str)                # 状态文字

    def __init__(self, queue: Queue, config: dict):
        super().__init__()
        self.queue = queue
        self.pipeline = ImagePipeline(config)
        self.detector = PeakDetector(config)
        self.running = False

    def run(self):
        self.running = True
        while self.running:
            try:
                frame, ts = self.queue.get(timeout=0.1)
            except Empty:
                continue

            # 1. 图像处理
            enhanced = self.pipeline.process(frame)

            # 2. 数字识别
            torque = self.pipeline.decode(enhanced)

            # 3. 峰值捕获
            result = self.detector.feed(torque, ts)

            # 4. 发射信号
            self.torque_update.emit(torque or 0.0, ts)
            if result.locked:
                self.peak_locked.emit(result.peak, ts)
                self.status_change.emit("PEAK_LOCKED")
```

### 6.4 队列设计

```python
import queue

# 主队列：采集→处理
frame_queue = queue.Queue(maxsize=2)

# 处理策略
# - maxsize=2: 最多保留最新 + 当前处理中的帧
# - 满了就丢弃最旧的: 保证处理的是最新帧（低延迟）
# - 适合 30fps 采集，10fps 处理的场景
```

---

## 七、ROI 配置子系统

### 7.1 两种模式

#### 模式 A：手动框选（默认推荐）

```
流程:
1. 进入"摄像头配置"界面
2. 实时画面显示
3. 鼠标在画面上拖拽选框（红色矩形）
4. 松开确认区域
5. 实时预览识别效果（绿色数字叠加）
6. 点击"确认保存"，ROI 写入配置文件
```

#### 模式 B：自动识别

```python
def auto_find_roi(frame: np.ndarray) -> tuple:
    """
    自动检测数码管区域

    算法:
    1. 转 HSV + 红色掩膜
    2. 形态学闭运算（连接邻近的红色像素）
    3. 查找最大轮廓
    4. 根据长宽比（数字显示屏通常是宽 > 3 倍高）筛选
    5. 返回该轮廓的 bounding box
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)

    kernel = np.ones((15, 15), np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # 取面积最大的轮廓
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)

    # 长宽比 > 2 才接受（数字显示区域通常宽大于高）
    if w / h < 2:
        return None

    return (x, y, w, h)
```

### 7.2 ROI 配置持久化

```yaml
# config.yaml - ROI 相关
roi:
  mode: "manual"        # manual / auto
  manual_rect: [320, 240, 200, 60]  # x, y, w, h (手动设定)
  auto_retry_interval: 2  # 自动模式检测间隔（秒）
  display_overlay: true    # 画面上显示 ROI 框

camera:
  device_id: 0
  resolution: [1280, 720]
  fps: 30
  manual_exposure: -5
```

---

## 八、数据库与数据管理

### 8.1 完整表结构

```sql
-- 操作员表
CREATE TABLE IF NOT EXISTS operators (
    operator_id TEXT PRIMARY KEY,     -- 工号
    name        TEXT NOT NULL,        -- 姓名
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 扳手信息库
CREATE TABLE IF NOT EXISTS wrenches (
    wrench_id      TEXT PRIMARY KEY,  -- 扳手编号（二维码内容）
    standard_value REAL NOT NULL,     -- 标准值 (N·m)
    tolerance      REAL NOT NULL,     -- 公差 (%)
    model          TEXT,              -- 扳手型号/规格
    min_torque     REAL,              -- 量程下限 (N·m)
    max_torque     REAL,              -- 量程上限 (N·m)
    cert_date      DATE,              -- 上次校准日期
    cert_due_date  DATE,              -- 校准有效期
    notes          TEXT,              -- 备注
    created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 校验主记录（每次校验一条）
CREATE TABLE IF NOT EXISTS calibration_sessions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    wrench_id      TEXT NOT NULL,
    operator_id    TEXT NOT NULL,
    test_round     INTEGER DEFAULT 0,   -- 0=初测, 1=复测
    final_result   TEXT,                -- '合格' / '不合格'
    total_peaks    INTEGER DEFAULT 5,
    fail_count     INTEGER DEFAULT 0,
    standard_value REAL,
    tolerance      REAL,
    min_limit      REAL,
    max_limit      REAL,
    created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (wrench_id) REFERENCES wrenches(wrench_id),
    FOREIGN KEY (operator_id) REFERENCES operators(operator_id)
);

-- 每次峰值记录
CREATE TABLE IF NOT EXISTS calibration_peaks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL,
    seq         INTEGER NOT NULL,      -- 第几次(1-5)
    peak_value  REAL,                  -- 峰值 (N·m)
    result      TEXT,                  -- '合格' / '不合格' / '超时' / '识别失败'
    screenshot  TEXT,                  -- 截图路径 (NULL 表示未保存)
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES calibration_sessions(id)
);

-- 索引
CREATE INDEX IF NOT EXISTS idx_sessions_wrench ON calibration_sessions(wrench_id);
CREATE INDEX IF NOT EXISTS idx_sessions_date  ON calibration_sessions(created_at);
CREATE INDEX IF NOT EXISTS idx_peaks_session  ON calibration_peaks(session_id);
```

### 8.2 截图管理

```python
class ScreenshotManager:
    def __init__(self, base_dir: str, enabled: bool = True):
        self.base_dir = Path(base_dir) / "screenshots"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.enabled = enabled

    def save(self, wrench_id: str, seq: int, frame: np.ndarray) -> str | None:
        """保存峰值截图，返回相对路径"""
        if not self.enabled:
            return None
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{wrench_id}_{timestamp}_{seq}.png"
        filepath = self.base_dir / filename
        cv2.imwrite(str(filepath), frame)
        return str(filepath)

    def check_disk_space(self, min_mb: int = 100) -> bool:
        """检查磁盘空间，不足时自动禁用截图并报警"""
        stat = shutil.disk_usage(self.base_dir)
        free_mb = stat.free / (1024 * 1024)
        if free_mb < min_mb:
            self.enabled = False
            return False
        return True
```

### 8.3 历史记录导出

```python
def export_to_csv(start_date: str, end_date: str, wrench_id: str = None) -> str:
    """
    按条件导出校验记录到 CSV 文件

    导出的列:
    日期, 扳手ID, 操作员工号, 操作员姓名, 轮次,
    第1次峰值, 第2次峰值, ..., 第5次峰值,
    标准值, 公差, 下限, 上限, 不合格数, 最终结果
    """
    # 使用 SQL JOIN 将 session + peaks 转置为行
    sql = """
    SELECT cs.created_at, cs.wrench_id, cs.operator_id, o.name,
           cs.test_round, cp.seq, cp.peak_value, cp.result,
           cs.standard_value, cs.tolerance, cs.min_limit, cs.max_limit
    FROM calibration_sessions cs
    JOIN operators o ON cs.operator_id = o.operator_id
    LEFT JOIN calibration_peaks cp ON cs.id = cp.session_id
    WHERE cs.created_at BETWEEN ? AND ?
    """
    params = [start_date, end_date]
    if wrench_id:
        sql += " AND cs.wrench_id = ?"
        params.append(wrench_id)
    # ... 执行查询，转置透视，写入 CSV
```

---

## 九、界面设计（PyQt5）

### 9.1 主界面布局

```
┌──────────────────────────────────────────────────────────┐
│  SegmentSense - 扭矩扳手自动校验系统     [⚙设置] [📖帮助] │
├──────────────────────┬───────────────────────────────────┤
│  画面/视频预览区      │  扳手信息区                        │
│  ┌────────────────┐  │  ID:  [W-001______] [📷扫码]     │
│  │                │  │  标准值: [80.0] N·m               │
│  │   实时画面      │  │  公差:   [3.0] %                  │
│  │   ROI框(蓝线)   │  │  ── 范围: 77.6 ~ 82.4 N·m ──    │
│  │   识别数字叠加   │  │  操作员: [E001______] 姓名: 张三 │
│  │   (绿色大字)    │  │  [▼ 从数据库选择]                 │
│  └────────────────┘  ├───────────────────────────────────┤
│                       │  校验过程面板                      │
│                       │  [▶ 开始校验]  [↺ 重测本次]      │
│                       │                                  │
│                       │  第 3/5 次    ┌── 峰值列表 ──┐    │
│                       │  当前: 79.8  │ 1: 80.1 ✔    │    │
│                       │  峰值: 80.1  │ 2: 79.9 ✔    │    │
│                       │  ████████    │ 3: ---        │    │
│                       │              │ 4: ---        │    │
│                       │              │ 5: ---        │    │
│                       │              └───────────────┘    │
├──────────────────────┴───────────────────────────────────┤
│  状态: ● 测试中...  | ☑ 保存截图  |  [📊 历史]  [💾 保存] │
│  提示: "请开始第 3 次施力操作..."                         │
└──────────────────────────────────────────────────────────┘
```

### 9.2 关键交互流程（单人操作模式）

```
操作员流程:
  1. 放好扳手 → 点击 [📷扫码] / 手动输入扳手 ID
  2. 输入/选择操作员工号
  3. 点击 [▶ 开始校验]
     → 系统进入自动采集模式
     → 状态栏: "自动采集中，请施力..."
  4. 操作员走到检测台，开始施力
  5. 系统自动捕获 5 次峰值
     → 每次锁定: 播放短促"嘀"声
     → 5 次完成后: "全部完成"语音提示
  6. 操作员回到电脑前
     → 界面显示 5 次结果
     → 可 [↺ 重测本次] 或 [💾 保存]
  7. 下一个扳手 → 重复
```

### 9.3 设置对话框

```
┌─ 设置 ───────────────────────────────────┐
│  摄像头                                │
│  ┌─ 设备: [▼ USB Camera (ID: 0)] ──┐   │
│  │  分辨率: [1280×720]  曝光: [-5]   │   │
│  └───────────────────────────────────┘   │
│  帧源模式                              │
│  ● USB 摄像头  ○ 视频文件 [选择...]    │
│  视频循环播放: [☑]                      │
│                                        │
│  ROI 区域配置                          │
│  模式: ● 手动框选  ○ 自动识别          │
│  [重新配置ROI] [测试自动识别]           │
│                                        │
│  识别参数                              │
│  红色阈值: [0]~[10]  [170]~[180]      │
│  抗频闪帧数: [4]  噪声阈值: [0.2]      │
│                                        │
│  校验参数                              │
│  测试次数: [5]  超时: [20]秒           │
│  复测阈值: [2]次不合格                 │
│  最小有效扭矩: [5.0] N·m               │
│                                        │
│  保存                                  │
│  ☑ 保存峰值截图                        │
│  截图目录: [浏览...]                    │
│  数据库: [浏览...]                      │
│                                        │
│  [恢复默认]              [确认] [取消]   │
└────────────────────────────────────────┘
```

---

## 十、音频反馈系统

### 10.1 事件-音频映射

| 事件 | 音频 | 触发条件 |
|------|------|---------|
| 系统就绪 | — 静音 — | 软件启动完成 |
| 扫码成功 | "扳手 W-001 已识别" | 二维码解析完成 |
| 校验开始 | "请开始施力操作" | 点击开始校验 |
| 第 N 次锁定 | "嘀"（短促提示音） | 每次峰值锁定 |
| 5 次完成 | "全部 5 次测试已完成" | 第 5 次峰值锁定 |
| 合格 | "校验合格" | 判定通过 |
| 不合格 | "校验不合格，请检查" + 持续蜂鸣 | 判定不通过 |
| 超时 | "本次操作超时" | 超时 20 秒 |
| 需要复测 | "不合格，请准备复测" | fail_count >= 2 |

### 10.2 Windows TTS 实现

```python
import win32com.client
import threading

class AudioFeedback:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self._speaker = None
        self._lock = threading.Lock()

    def _get_speaker(self):
        if self._speaker is None:
            self._speaker = win32com.client.Dispatch("SAPI.SpVoice")
            self._speaker.Rate = 0      # 语速
            self._speaker.Volume = 80   # 音量
        return self._speaker

    def speak(self, text: str, async_mode=True):
        """语音播报"""
        if not self.enabled:
            return
        def _say():
            with self._lock:
                speaker = self._get_speaker()
                speaker.Speak(text, 1 if async_mode else 0)  # 1 = 异步
        threading.Thread(target=_say, daemon=True).start()

    def beep(self, frequency=1000, duration=200):
        """短促提示音"""
        import winsound
        winsound.Beep(frequency, duration)
```

---

## 十一、错误处理与健壮性

### 11.1 异常场景矩阵

| 异常场景 | 检测方式 | 行为 |
|---------|---------|------|
| 摄像头断开 | `read()` 连续返回 False | 暂停 → 弹窗提示 → 自动重连（每 3 秒） |
| 视频文件结束 | `read()` 返回 False | 自动循环播放 / 停止（可配置） |
| 连续 N 帧识别失败 | 阈值 10 帧 | 语音告警 + 界面闪烁提示 |
| 峰值检测超时 | 20 秒计时器 | 自动取当前最大值为峰值，记录"超时" |
| 数据库写入失败 | `try/except` | 保存到内存队列 → 5 秒后重试 → 告警 |
| 磁盘空间不足 | 截图前检查 | 禁用截图 → 告警 |
| 二维码扫描失败 | `pyzbar` 异常 | 重试 3 次 → 提示手动输入 |
| 配置文件损坏 | `yaml.safe_load` 异常 | 自动重置为默认配置 |

### 11.2 日志系统

```python
import logging
from logging.handlers import RotatingFileHandler

def setup_logging(log_dir="logs", level=logging.INFO):
    log_dir = Path(log_dir)
    log_dir.mkdir(exist_ok=True)

    logger = logging.getLogger("SegmentSense")
    logger.setLevel(level)

    # 轮转文件日志 (每文件 5MB, 留 3 个备份)
    file_handler = RotatingFileHandler(
        log_dir / "segmentsense.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)

    # 控制台日志
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # 格式 - 含文件名、行号、线程名
    formatter = logging.Formatter(
        "%(asctime)s [%(threadName)s] %(levelname)s %(name)s "
        "(%(filename)s:%(lineno)d): %(message)s"
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger
```

---

## 十二、项目结构

```
SegmentSense/
├── main.py                       # 入口
├── config.yaml                   # 配置文件
├── config/
│   └── config_manager.py         # 配置管理
├── frame_source/
│   ├── __init__.py
│   ├── base.py                   # FrameSource 抽象基类
│   ├── camera_source.py          # 摄像头帧源
│   ├── video_source.py           # 视频文件帧源
│   └── image_source.py           # 单帧图片源
├── processing/
│   ├── __init__.py
│   ├── pipeline.py               # 图像处理流水线
│   ├── red_enhance.py            # 红色增强
│   ├── anti_flicker.py           # 抗频闪
│   ├── seven_segment.py          # 7段码解码
│   ├── template_matcher.py       # 模板匹配（辅路）
│   └── roi_finder.py             # ROI 自动定位
├── peak_detection/
│   ├── __init__.py
│   └── peak_detector.py          # 峰值捕获算法
├── data/
│   ├── __init__.py
│   ├── database.py               # SQLite 数据库操作
│   ├── wrench_db.py              # 扳手信息库
│   ├── calibration_db.py         # 校验记录
│   └── screenshot.py             # 截图管理
├── audio/
│   ├── __init__.py
│   └── audio_feedback.py         # 音频反馈
├── ui/
│   ├── __init__.py
│   ├── main_window.py            # 主窗口
│   ├── calibration_panel.py      # 校验面板
│   ├── preview_widget.py         # 视频预览控件
│   ├── history_dialog.py         # 历史记录对话框
│   ├── settings_dialog.py        # 设置对话框
│   └── resources/                # 图标、样式表
├── utils/
│   ├── __init__.py
│   ├── logger.py                 # 日志工具
│   └── image_utils.py            # 图像工具函数
├── tests/
│   ├── test_seven_segment.py     # 7段码解码测试
│   ├── test_peak_detector.py     # 峰值捕获测试
│   ├── test_red_enhance.py       # 红色增强测试
│   └── test_video_files/         # 测试视频资源
├── data/
│   ├── database.db               # SQLite 数据库文件
│   ├── screenshots/              # 截图目录
│   └── backups/                  # 数据备份
├── logs/                         # 日志目录
├── requirements.txt              # 依赖清单
└── README.md                     # 项目说明
```

---

## 十三、依赖清单

```
# requirements.txt

# 核心
opencv-python>=4.8.0              # 图像处理
numpy>=1.24.0                     # 数值计算

# GUI
PyQt5>=5.15.0                     # 界面框架

# 二维码扫码
pyzbar>=0.1.9                     # QR 解码（需额外安装 Visual C++ 运行库）

# 数据
pyyaml>=6.0                       # 配置文件

# 语音（可选, Windows TTS 也可用 win32com 替代）
pyttsx3>=2.90                     # 跨平台 TTS（备选）

# 开发者工具
pytest>=7.0                       # 测试

# 可选：如果不使用 win32com 做 TTS
# pypiwin32>=223                   # Windows API 访问（内置 TTS）
```

---

## 十四、分阶段实施计划

### 第一阶段：核心引擎验证（1-2 周）

**目标：** 跑通"视频 → 识别 → 峰值"的最小可用路径

1. 初始化项目结构、配置文件、日志系统
2. 实现 `VideoFileSource` + 拍摄一段测试视频
3. 实现 `SevenSegmentDecoder` 7 段码识别
4. 实现 `PeakDetector` 峰值捕获
5. 编写 `test_peak_detector.py` 用测试视频验证
6. 命令行工具：输入视频路径，输出峰值列表

**交付物：** 命令行版峰值识别工具 + 测试视频 + 精度报告

### 第二阶段：GUI + 流程集成（1-2 周）

**目标：** 完整的可操作桌面应用

1. 实现 PyQt5 主界面框架
2. 实现 ROI 配置（手动框选界面）
3. 实现三线程架构（FrameSource → Queue → Processing）
4. 集成音频反馈（Windows TTS）
5. 实现 SQLite 数据持久化
6. 集成 QR 码扫描
7. 实现完整校验流程（5 次 + 判定 + 复测状态机）

**交付物：** 可运行的桌面应用（视频文件模式）

### 第三阶段：摄像头 + 生产部署（1 周）

**目标：** 切换到实际摄像头，生产环境部署

1. 实现 `CameraSource` 切换
2. 摄像头参数调节（曝光、白平衡等）
3. 自动 ROI 识别（可选备选）
4. 性能调优（确保 >15fps 处理速度）
5. 错误处理全量覆盖
6. PyInstaller 打包为单 exe
7. 现场部署测试

**交付物：** 生产级 exe 程序 + 使用手册

---

## 十五、技术决策总结

| 决策点 | 选择 | 理由 |
|--------|------|------|
| 识别引擎 | 7 段码 CV 解码 | 最快、最准、零依赖，专为红色数码管优化 |
| 双模互补 | 7 段码 + 模板匹配 | 无需 ML 模型，简单可靠 |
| 线程模型 | 三线程（GUI/采集/处理） | 解耦采集速度与处理速度 |
| 帧队列 | `Queue(maxsize=2)` | 自动丢弃旧帧，保证低延迟 |
| 帧源抽象 | FrameSource 接口 | 开发用视频，部署切摄像头 |
| GUI 框架 | PyQt5 | 成熟稳定，原生 Windows 风格 |
| 数据库 | SQLite | 单机够用，零部署成本 |
| 语音 | Windows SAPI TTS | 零额外依赖，中文语音质量好 |
| 二维码 | pyzbar | 成熟稳定，工业场景验证 |
| 配置 | YAML | 可读性好，支持注释 |
| 日志 | RotatingFileHandler | 标准方案，自动轮转 |
| ROI 模式 | 手动框选（主）+ 自动识别（备） | 满足不同部署场景 |
| 测试策略 | 录制视频离线开发 → 切摄像头上线 | 快速迭代，减少现场调试 |

---

## 十六、风险点与缓解措施

| 风险 | 概率 | 影响 | 缓解措施 |
|------|------|------|---------|
| 7 段码识别精度不足 | 低 | 高 | 主路+辅路双模验证，可加模板匹配/多帧投票 |
| 频闪导致数字残缺 | 中 | 中 | 4 帧最大值合成，代码中已设计 |
| 红色反光/偏色 | 中 | 中 | HSV 阈值可配置，支持现场调参 |
| 峰值捕获误判 | 中 | 高 | 抖动锁定、快降检测、多种边界场景覆盖 |
| 摄像头安装偏移 | 低 | 高 | ROI 可重配，自动模式可重新检测 |
| Windows 兼容性 | 低 | 中 | 锁定 Python 3.10+，PyInstaller 打包测试 |
| 不同检测仪数码管差异 | 中 | 中 | 段码间距、字间距可配置，预留校准流程 |
