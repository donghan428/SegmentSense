# SegmentSense — 扭矩扳手校验自动识别记录系统

工业扭矩扳手校验测试台。通过 USB 摄像头自动识别检测仪红色数码管读数，软件捕获峰值扭矩，自动判定合格/不合格，记录校验数据。

## 系统要求

- Windows 10/11 64 位
- Python 3.10+
- USB 摄像头（支持手动曝光调节更佳）

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备测试数据

准备一段测试视频（用手机/摄像头录制检测仪施力过程），放在 `data/` 目录下。

### 3. 修改配置

编辑 `config.yaml`：

```yaml
frame_source:
  type: "video"                # 开发阶段用 video
  video_path: "data/test_calibration.mp4"
```

### 4. 启动

```bash
python main.py
```

### 5. 配置 ROI

菜单 → 工具 → 配置 ROI 区域 → 在画面上拖拽框选数码管显示区域

### 6. 开始校验

输入扳手 ID、标准值、公差 → 操作员工号 → 点击"开始校验"

## 命令行模式

```bash
# 批量分析视频，输出峰值
python main.py --cli --video data/test.mp4 --output results.csv

# 指定 ROI
python main.py --cli --video data/test.mp4 --roi 200,150,400,120
```

## 生产部署

### 切换到摄像头

编辑 `config.yaml`：

```yaml
frame_source:
  type: "camera"
  camera:
    device_id: 0
    manual_exposure: -5
```

### 打包为 exe

```bash
pip install pyinstaller
pyinstaller --onefile --windowed --name SegmentSense main.py
```

## 项目结构

```
SegmentSense/
├── main.py                     # 入口
├── config.yaml                 # 配置文件
├── config/
│   └── config_manager.py       # 配置管理
├── frame_source/               # 帧源（摄像头/视频）
├── processing/                 # 图像处理引擎（7段码识别）
├── peak_detection/             # 峰值捕获算法
├── data/                       # 数据库与数据管理
├── audio/                      # 音频反馈
├── ui/                         # PyQt5 界面
├── tests/                      # 单元测试
└── data/                       # 运行数据（数据库、截图）
```

## 使用流程

1. 打开软件，调整摄像头对准检测仪显示屏
2. 扫描/输入扳手二维码获取扳手信息
3. 选择操作员
4. 点击"开始校验"
5. 系统自动采集 5 次施力峰值（操作员可不在电脑前）
6. 5 次完成后语音提示
7. 操作员回到电脑前查看结果、保存、操作数据
8. 下一个扳手，重复流程

## 开发计划

- [x] 方案设计与评估
- [ ] 第一阶段：核心引擎（7段码识别 + 峰值捕获 + 命令行验证）
- [ ] 第二阶段：GUI 界面 + 完整流程
- [ ] 第三阶段：摄像头切换 + 生产部署
