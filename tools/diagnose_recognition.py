"""识别诊断工具 V2 — 分步显示每级处理结果 + 质量评估指标

用法:
    python tools/diagnose_recognition.py                    # 使用摄像头
    python tools/diagnose_recognition.py --video xxx.mp4    # 使用视频
    python tools/diagnose_recognition.py --image test.png   # 使用单张图片
    python tools/diagnose_recognition.py --save debug       # 保存结果到 debug/ 目录
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import argparse
from pathlib import Path


def assess_quality_metrics(gray: np.ndarray, label: str = ""):
    """输出图像质量评估指标"""
    if gray is None or gray.size == 0:
        print(f"  [{label}] 空图像")
        return

    # 1. 清晰度 = 拉普拉斯方差 (越大越清晰)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    clarity = "清晰" if lap_var >= 50 else ("模糊" if lap_var >= 20 else "极模糊")
    print(f"  [{label}] 清晰度(拉普拉斯方差): {lap_var:.1f} [{clarity}]")

    # 2. 亮度分布
    mean_val = np.mean(gray)
    std_val = np.std(gray)
    print(f"  [{label}] 亮度: mean={mean_val:.0f}  std={std_val:.0f}")

    # 3. 若为二值图, 前景占比
    if len(gray.shape) == 2:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        fg_ratio = np.mean(binary > 0)
        fg_status = "正常" if 0.05 <= fg_ratio <= 0.60 else ("过少" if fg_ratio < 0.05 else "过多")
        print(f"  [{label}] 前景比: {fg_ratio*100:.1f}% [{fg_status}]")
        return binary, fg_ratio

    return None, 0


def diagnose_frame(frame_bgr: np.ndarray, save_dir: str = None):
    """对单帧运行完整诊断, 显示/保存每步结果"""
    from processing.red_enhance import RedEnhancer
    from processing.anti_flicker import AntiFlicker
    from processing.seven_segment import SevenSegmentDecoder, SEGMENT_MAP, SEGMENT_ZONES

    enhancer = RedEnhancer()
    decoder = SevenSegmentDecoder()

    h, w = frame_bgr.shape[:2]
    step = 0

    def save_step(name, img):
        nonlocal step
        step += 1
        fname = f"{step:02d}_{name}.png"
        if save_dir:
            cv2.imwrite(str(Path(save_dir) / fname), img)
        return fname

    print(f"\n{'='*60}")
    print(f"  帧尺寸: {w}x{h}")
    print(f"{'='*60}")

    # Step 1: 原图 + 清晰度评估
    gray_orig = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    assess_quality_metrics(gray_orig, "原图")
    save_step("01_original", frame_bgr)

    # Step 2: 通道差分 (R - max(G,B))
    b, g, r = cv2.split(frame_bgr)
    diff = r.astype(np.int16) - np.maximum(g.astype(np.int16), b.astype(np.int16))
    diff = np.clip(diff, 0, 255).astype(np.uint8)
    assess_quality_metrics(diff, "通道差分")
    save_step("02_channel_diff", diff)

    # Step 3: HSV 掩膜
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0, 50, 50], dtype=np.uint8)
    upper1 = np.array([10, 255, 255], dtype=np.uint8)
    lower2 = np.array([165, 50, 50], dtype=np.uint8)
    upper2 = np.array([180, 255, 255], dtype=np.uint8)
    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    hsv_mask = cv2.bitwise_or(mask1, mask2)
    hsv_ratio = np.sum(hsv_mask > 0) / hsv_mask.size
    print(f"  [HSV掩膜] 前景比: {hsv_ratio*100:.1f}%")
    save_step("03_hsv_mask", hsv_mask)

    # Step 4: 增强灰度 (RedEnhancer 自动选择)
    gray_enhanced = enhancer.process(frame_bgr)
    assess_quality_metrics(gray_enhanced, "增强灰度")
    save_step("04_enhanced_gray", gray_enhanced)

    # Step 5: OTSU 二值化
    bin_otsu, fg_ratio = assess_quality_metrics(gray_enhanced, "OTSU二值")
    save_step("05_otsu_binary", bin_otsu)

    # Step 6: 形态学修复 (模拟 pipeline 流程)
    from processing.pipeline import ImagePipeline
    pipe = ImagePipeline()
    pipe.set_roi((0, 0, w, h))
    morphed = pipe._morphological_cleanup(gray_enhanced)
    assess_quality_metrics(morphed, "形态学修复")
    save_step("06_morphological_cleanup", morphed)

    # Step 7: 垂直投影可视化 (修复后)
    if np.mean(morphed > 0) > 0.5 and np.max(morphed) > 0:
        fg = morphed
    else:
        _, bin_m = cv2.threshold(morphed, 1, 255, cv2.THRESH_BINARY)
        if np.mean(bin_m > 0) > 0.5:
            fg = bin_m
        else:
            fg = 255 - bin_m
    v_proj = np.sum(fg > 0, axis=0)
    proj_viz = np.zeros((100, w, 3), dtype=np.uint8)
    max_v = max(np.max(v_proj), 1)
    for x in range(w):
        h_px = int(v_proj[x] / max_v * 95)
        cv2.line(proj_viz, (x, 99), (x, 99 - h_px), (0, 255, 0), 1)
    # 标记投影阈值
    th = 60 * 0.06
    cv2.putText(proj_viz, f"thresh={th:.0f}  peaks={np.sum(v_proj > th)}",
                (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    save_step("07_vertical_projection", proj_viz)
    print(f"  垂直投影峰值: {np.max(v_proj)}  阈值: {th:.0f}")

    # Step 8: 识别
    result = decoder.decode(gray_enhanced)
    print(f"\n  识别结果 (增强灰度): {result.value}")
    if result.digits:
        for i, d in enumerate(result.digits):
            segs_str = "".join(str(s) for s in d.segments)
            print(f"    数字{i}: val={d.value} segs={segs_str} conf={d.confidence:.2f}")

    # Step 9: 用形态学修复后的图再识一次
    decoder2 = SevenSegmentDecoder()
    result2 = decoder2.decode(morphed)
    print(f"  识别结果 (形态学修复): {result2.value}")
    if result2.digits:
        for i, d in enumerate(result2.digits):
            segs_str = "".join(str(s) for s in d.segments)
            print(f"    数字{i}: val={d.value} segs={segs_str} conf={d.confidence:.2f}")

    # Step 10: 通道差分直接识别
    decoder3 = SevenSegmentDecoder()
    result3 = decoder3.decode(diff)
    print(f"  识别结果 (通道差分): {result3.value}")

    # Step 11: ROI 标记原图
    from processing.roi_finder import ROIFinder
    finder = ROIFinder()
    roi = finder.find(frame_bgr)
    debug_frame = frame_bgr.copy()
    if roi:
        x, y, rw, rh = roi
        cv2.rectangle(debug_frame, (x, y), (x + rw, y + rh), (0, 255, 0), 2)
        cv2.putText(debug_frame, f"ROI: {rw}x{rh}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    save_step("08_roi_overlay", debug_frame)
    print(f"  ROI: {roi}")

    # Step 12: 最终对比图
    final = frame_bgr.copy()
    t1 = f"Raw: {result.value}  Mold: {result2.value}  Diff: {result3.value}"
    cv2.putText(final, t1, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 0), 2)
    if roi:
        x, y, rw, rh = roi
        cv2.rectangle(final, (x, y), (x + rw, y + rh), (0, 255, 0), 2)
    save_step("09_final_result", final)

    # === ROI 裁剪后的分析 ===
    if roi:
        print(f"\n{'='*60}")
        print(f"  ROI 裁剪后分析 ({roi})")
        print(f"{'='*60}")
        x, y, rw, rh = roi
        roi_frame = frame_bgr[y:y + rh, x:x + rw]

        # 清晰度
        roi_gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
        lap_var = cv2.Laplacian(roi_gray, cv2.CV_64F).var()
        print(f"  ROI 清晰度: {lap_var:.1f} (>=50 清晰, <20 极模糊)")

        # 通道差分
        b_r, g_r, r_r = cv2.split(roi_frame)
        diff_r = r_r.astype(np.int16) - np.maximum(g_r.astype(np.int16), b_r.astype(np.int16))
        diff_r = np.clip(diff_r, 0, 255).astype(np.uint8)
        save_step("10_roi_channel_diff", diff_r)
        print(f"  ROI 通道差分 >20: {np.sum(diff_r > 20) / diff_r.size * 100:.1f}%")

        # 增强灰度
        enhanced_roi = enhancer.process(roi_frame)
        assess_quality_metrics(enhanced_roi, "ROI增强灰度")
        save_step("11_roi_enhanced_gray", enhanced_roi)

        # 形态学修复
        morphed_roi = pipe._morphological_cleanup(enhanced_roi)
        assess_quality_metrics(morphed_roi, "ROI形态学修复")
        save_step("12_roi_morphological", morphed_roi)

        # 识别
        decoder4 = SevenSegmentDecoder()
        result4 = decoder4.decode(enhanced_roi)
        print(f"  ROI 增强识别: {result4.value}")
        if result4.digits:
            for i, d in enumerate(result4.digits):
                segs_str = "".join(str(s) for s in d.segments)
                print(f"    数字{i}: val={d.value} segs={segs_str} conf={d.confidence:.2f}")

        # 形态学修复后识别
        decoder5 = SevenSegmentDecoder()
        result5 = decoder5.decode(morphed_roi)
        print(f"  ROI 形态学修复识别: {result5.value}")
        if result5.digits:
            for i, d in enumerate(result5.digits):
                segs_str = "".join(str(s) for s in d.segments)
                print(f"    数字{i}: val={d.value} segs={segs_str} conf={d.confidence:.2f}")

        # Pipeline 完整流程
        pipe2 = ImagePipeline()
        pipe2.set_roi(roi)
        result6 = pipe2.process_frame(frame_bgr)
        print(f"  Pipeline 识别: {result6.torque} (conf={result6.confidence:.2f}, method={result6.method})")

        # V-Proj 叠加在 ROI 上
        if np.mean(morphed_roi > 0) > 0:
            _, bin_mr = cv2.threshold(morphed_roi, 1, 255, cv2.THRESH_BINARY)
            fg_r = bin_mr if np.mean(bin_mr > 0) <= 0.5 else 255 - bin_mr
            vp = np.sum(fg_r > 0, axis=0)
            vp_viz = np.zeros((60, rw, 3), dtype=np.uint8)
            max_vp = max(np.max(vp), 1)
            for cx in range(rw):
                hp = int(vp[cx] / max_vp * 55)
                cv2.line(vp_viz, (cx, 59), (cx, 59 - hp), (0, 255, 0), 1)
            save_step("13_roi_vertical_projection", vp_viz)
            # 标记切分位置
            th_r = 60 * 0.06
            in_d = False
            for cx in range(rw):
                above = vp[cx] > th_r
                if above and not in_d:
                    cv2.line(vp_viz, (cx, 0), (cx, 59), (255, 0, 0), 1)
                    in_d = True
                elif not above and in_d:
                    cv2.line(vp_viz, (cx, 0), (cx, 59), (0, 0, 255), 1)
                    in_d = False
            save_step("14_roi_projection_cuts", vp_viz)

        # 数字级可视化: 在 ROI 上标注每个数字的识别结果
        if result5.digits and len(result5.digits) >= 2:
            roi_debug = roi_frame.copy()
            fg_r = None
            if np.mean(morphed_roi > 0) > 0:
                _, bin_mr = cv2.threshold(morphed_roi, 1, 255, cv2.THRESH_BINARY)
                fg_r = bin_mr if np.mean(bin_mr > 0) <= 0.5 else 255 - bin_mr
            if fg_r is not None:
                vp = np.sum(fg_r > 0, axis=0)
                th_r = 60 * 0.06
                in_d = False; regions = []; start_x = 0
                for cx in range(rw):
                    if vp[cx] > th_r:
                        if not in_d: start_x = cx; in_d = True
                    else:
                        if in_d: regions.append((start_x, cx)); in_d = False
                if in_d: regions.append((start_x, rw - 1))
                for idx, (sx, ex) in enumerate(regions):
                    if idx < len(result5.digits):
                        d = result5.digits[idx]
                        label = str(d.value) if d.value >= 0 else "?"
                        cv2.rectangle(roi_debug, (sx, 0), (ex, rh - 1), (0, 255, 0), 1)
                        cv2.putText(roi_debug, label, (sx, 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                save_step("15_roi_digit_annotations", roi_debug)

    print(f"\n  结果已保存到: {save_dir or '(未保存)'}")
    return result.value or result2.value or result3.value


def main():
    parser = argparse.ArgumentParser(description="识别诊断工具")
    parser.add_argument("--video", type=str, help="视频文件路径")
    parser.add_argument("--image", type=str, help="图片文件路径")
    parser.add_argument("--save", type=str, default="debug_output",
                       help="保存目录 (默认: debug_output)")
    parser.add_argument("--camera", type=int, default=0,
                       help="摄像头ID (默认: 0)")
    parser.add_argument("--frame", type=int, default=30,
                       help="处理的帧号 (默认: 30)")
    args = parser.parse_args()

    save_dir = args.save
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"错误: 无法读取图片 {args.image}")
            sys.exit(1)
        diagnose_frame(frame, save_dir)
        if not save_dir:
            cv2.imshow("Frame", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    if args.video:
        source = cv2.VideoCapture(args.video)
    else:
        source = cv2.VideoCapture(args.camera)

    if not source.isOpened():
        print("错误: 无法打开摄像头/视频")
        sys.exit(1)

    total = int(source.get(cv2.CAP_PROP_FRAME_COUNT))
    target = args.frame

    if total > 0 and target > total:
        target = total // 2

    frame = None
    for i in range(target + 1):
        ret, frame = source.read()
        if not ret:
            break

    source.release()

    if frame is None:
        print("错误: 无法读取帧")
        sys.exit(1)

    print(f"处理第 {target} 帧...")
    diagnose_frame(frame, save_dir)

    if not save_dir:
        cv2.imshow("Frame", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
