"""单图测试工具 — 一键测试 7 段数码管识别

用法:
    python tools/test_image.py test_image.jpg
    python tools/test_image.py test_image.jpg --save output_dir

输出:
    - 控制台打印识别结果和每步指标
    - --save 保存中间过程图
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="单图 7 段数码管识别测试")
    parser.add_argument("image", type=str, help="图片路径")
    parser.add_argument("--save", type=str, default="", help="保存中间结果到目录")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"错误: 图片不存在 {args.image}")
        sys.exit(1)

    save_dir = args.save
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    img = cv2.imread(args.image)
    if img is None:
        print(f"错误: 无法读取图片 {args.image}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  文件: {args.image}")
    print(f"  尺寸: {img.shape[1]}x{img.shape[0]}")
    print(f"{'='*60}")

    # 1. ROI 定位
    from processing.roi_finder import ROIFinder
    finder = ROIFinder()
    roi = finder.find(img)

    if roi is None:
        print("\n  [失败] 未找到红色 ROI (红色数码管区域)")
        print("  可能原因: 图片中无红色区域 / 红色阈值不匹配")
        if save_dir:
            cv2.imwrite(str(Path(save_dir) / "00_input.jpg"), img)
        sys.exit(1)

    x, y, rw, rh = roi
    print(f"\n  ROI: ({x}, {y}, {rw}x{rh})")
    roi_frame = img[y:y+rh, x:x+rw]

    if save_dir:
        cv2.imwrite(str(Path(save_dir) / "01_roi.jpg"), roi_frame)

    # 2. 清晰度评估
    roi_gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(roi_gray, cv2.CV_64F).var()
    clarity = "清晰" if lap_var >= 50 else ("轻微模糊" if lap_var >= 20 else "极模糊")
    print(f"  清晰度: {lap_var:.0f} [{clarity}]")

    # 3. Pipeline 识别
    from processing.pipeline import ImagePipeline
    pipe = ImagePipeline()
    pipe.set_roi(roi)
    result = pipe.process_frame(img)

    print(f"  Pipeline: {result.torque} (conf={result.confidence:.2f}, method={result.method})")

    # 4. 直接解码 (跳过清晰度门控和格式校验, 看原始识别结果)
    from processing.red_enhance import RedEnhancer
    from processing.seven_segment import SevenSegmentDecoder

    enhancer = RedEnhancer()
    enhanced = enhancer.process(roi_frame)
    decoder = SevenSegmentDecoder()
    decode = decoder.decode(enhanced)

    if decode.value is not None:
        print(f"  直接解码: {decode.value} (conf={decode.confidence:.2f}, raw={decode.raw_text})")
        if decode.digits:
            for i, d in enumerate(decode.digits):
                segs = "".join(str(s) for s in d.segments)
                print(f"    数字{i}: val={d.value} segs={segs} conf={d.confidence:.2f}")
    else:
        print(f"  直接解码: 失败 (raw={decode.raw_text})")

    # 5. 形态学修复后识别
    morphed = pipe._morphological_cleanup(enhanced)
    if save_dir:
        cv2.imwrite(str(Path(save_dir) / "02_enhanced.jpg"), enhanced)
        cv2.imwrite(str(Path(save_dir) / "03_morphological.jpg"), morphed)

    decoder2 = SevenSegmentDecoder()
    decode2 = decoder2.decode(morphed)
    if decode2.value is not None:
        print(f"  形态学修复后: {decode2.value} (conf={decode2.confidence:.2f}, raw={decode2.raw_text})")
        if decode2.digits:
            for i, d in enumerate(decode2.digits):
                segs = "".join(str(s) for s in d.segments)
                print(f"    数字{i}: val={d.value} segs={segs} conf={d.confidence:.2f}")
    else:
        print(f"  形态学修复后: 失败 (raw={decode2.raw_text})")

    # 6. 结果叠加图
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x+rw, y+rh), (0, 255, 0), 2)
    text = f"Val: {result.torque or decode.value or '?'}"
    cv2.putText(overlay, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    if save_dir:
        cv2.imwrite(str(Path(save_dir) / "04_result.jpg"), overlay)

    print(f"\n  结果保存至: {save_dir or '(未保存)'}")


if __name__ == "__main__":
    main()
