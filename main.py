#!/usr/bin/env python3
"""SegmentSense — 扭矩扳手校验自动识别记录系统

用法:
    python main.py              # 启动 GUI
    python main.py --cli --video path/to/video.mp4   # 命令行批量处理
    python main.py --help       # 查看全部选项

依赖安装:
    pip install -r requirements.txt

开发阶段:
    1. 准备一段测试视频，修改 config.yaml 中的 video_path
    2. 运行 python main.py 启动界面
    3. 在设置中配置 ROI 区域
    4. 点击"开始校验"测试识别流程

生产阶段:
    1. 修改 config.yaml 中 frame_source.type = "camera"
    2. 调整摄像头参数
    3. 打包为 exe: pyinstaller --onefile --windowed main.py
"""

import sys
import os
import argparse
import time
from pathlib import Path


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="SegmentSense - 扭矩扳手校验自动识别记录系统"
    )
    parser.add_argument("--cli", action="store_true",
                       help="命令行模式（无 GUI）")
    parser.add_argument("--video", type=str, default=None,
                       help="测试视频路径（CLI 模式）")
    parser.add_argument("--roi", type=str, default=None,
                       help="ROI 区域 x,y,w,h（CLI 模式）")
    parser.add_argument("--output", type=str, default="peaks_output.csv",
                       help="峰值输出文件（CLI 模式）")
    parser.add_argument("--config", type=str, default=None,
                       help="配置文件路径")
    return parser.parse_args()


def run_gui(config_path: str = None):
    """启动 GUI 主程序"""
    from PyQt5.QtWidgets import QApplication
    from ui.main_window import MainWindow
    from utils.logger import setup_logging

    # 初始化日志
    logger = setup_logging(level="DEBUG")

    # 创建应用
    app = QApplication(sys.argv)
    app.setApplicationName("SegmentSense")
    app.setStyle("Fusion")

    # 全局暗色主题样式（各子控件已在相应类中定义更具体的样式）
    app.setStyleSheet("""
        QMainWindow {
            background: #0d1117;
        }
        QWidget {
            color: #e8eaed;
            font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
            font-size: 12px;
        }
        QToolTip {
            background: #161b22;
            color: #e8eaed;
            border: 1px solid #2d3a4a;
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 11px;
        }
        QScrollBar:vertical {
            background: #0d1117;
            width: 8px;
            border: none;
        }
        QScrollBar::handle:vertical {
            background: #2d3a4a;
            border-radius: 4px;
            min-height: 30px;
        }
        QScrollBar::handle:vertical:hover {
            background: #3d4a5a;
        }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
            height: 0;
        }
    """)

    window = MainWindow()
    window.show()

    logger.info("SegmentSense GUI 启动完成")
    sys.exit(app.exec_())


def run_cli(args):
    """命令行模式 — 批量处理视频文件"""
    from utils.logger import setup_logging
    from config.config_manager import ConfigManager
    from frame_source.video_source import VideoFileSource
    from processing.pipeline import ImagePipeline
    from peak_detection.peak_detector import PeakDetector
    from data.database import Database
    from data.calibration_db import CalibrationDB

    logger = setup_logging(level="INFO")
    config = ConfigManager(args.config)

    # 视频路径
    video_path = args.video or config.get("frame_source", "video_path")
    if not video_path or not Path(video_path).exists():
        print(f"错误: 视频文件不存在: {video_path}")
        return 1

    # ROI
    if args.roi:
        roi = tuple(int(x) for x in args.roi.split(","))
    else:
        roi = tuple(config.get("roi", "manual_rect", default=[200, 150, 400, 120]))

    # 初始化
    source = VideoFileSource(video_path, loop=False)
    pipeline = ImagePipeline(config.get_all())
    pipeline.set_roi(roi)
    detector = PeakDetector(config.get_all())

    if not source.open():
        print(f"错误: 无法打开视频: {video_path}")
        return 1

    print(f"处理视频: {video_path}")
    print(f"ROI: {roi}")
    print("-" * 50)

    frame_count = 0
    peaks = []
    detector.reset()

    while True:
        ret, frame = source.read()
        if not ret:
            break

        frame_count += 1
        result, _ = pipeline.process_frame(frame)
        timestamp = time.time()

        detection = detector.feed(result.torque, timestamp)

        if detection.locked:
            peaks.append({
                "frame": frame_count,
                "peak": detection.peak,
                "timestamp": time.strftime("%H:%M:%S", time.localtime(timestamp)),
            })
            print(f"峰值 #{len(peaks)}: {detection.peak:.1f} N·m  "
                  f"(帧 {frame_count}, {peaks[-1]['timestamp']})")

        # 进度
        if frame_count % 100 == 0:
            print(f"  处理中... 已分析 {frame_count} 帧, "
                  f"捕获 {len(peaks)} 个峰值")

    source.release()

    # 输出结果
    print("-" * 50)
    print(f"视频分析完成: {frame_count} 帧, {len(peaks)} 个峰值")
    for i, p in enumerate(peaks):
        print(f"  #{i + 1}: {p['peak']:.1f} N·m ({p['timestamp']})")

    # 写入 CSV
    if peaks and args.output:
        import csv
        with open(args.output, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["序号", "峰值(N·m)", "帧号", "时间"])
            writer.writeheader()
            for i, p in enumerate(peaks):
                writer.writerow({
                    "序号": i + 1,
                    "峰值(N·m)": f"{p['peak']:.1f}",
                    "帧号": p["frame"],
                    "时间": p["timestamp"],
                })
        print(f"结果已导出: {args.output}")

    return 0


if __name__ == "__main__":
    args = parse_args()

    if args.cli:
        sys.exit(run_cli(args))
    else:
        run_gui()
