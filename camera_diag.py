#!/usr/bin/env python3
"""SegmentSense — 摄像头诊断工具
独立运行:  python camera_diag.py
在 SegmentSense 项目根目录运行，诊断所有 OpenCV 后端组合。
"""
import os, sys, ctypes, json

def check_privacy():
    """检查 Windows 摄像头隐私设置"""
    try:
        import winreg
        keys = [
            (r"SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam", "Value"),
            (r"SOFTWARE\Microsoft\Windows\CurrentVersion\Camera", "CameraAccess"),
            (r"SOFTWARE\Policies\Microsoft\Camera", "CameraEnabled"),
        ]
        results = []
        for path, name in keys:
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path) as k:
                    v, _ = winreg.QueryValueEx(k, name)
                    results.append(f"  {path}\\{name} = {v}")
            except Exception:
                pass
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as k:
                    v, _ = winreg.QueryValueEx(k, name)
                    results.append(f"  HKLM\\{path}\\{name} = {v}")
            except Exception:
                pass
        return results
    except Exception:
        return ["  (无法读取注册表)"]

def probe_silent():
    """静默探测所有后端组合"""
    import cv2

    backends = [
        ("ANY",    0),
        ("DShow",  700),
        ("MSMF",   1400),
        ("FFMPEG", 1900),
        ("GST",    1800),
        ("V4L2",   200),
    ]

    # 先检查 OpenCV 版本
    print(f"OpenCV 版本: {cv2.__version__}")
    print(f"Python 版本: {sys.version}")
    print()

    # 检查可用后端
    print("="*60)
    print("可用后端 (cv2.videoio_registry):")
    print("="*60)
    try:
        if hasattr(cv2, 'videoio_registry'):
            backends_available = cv2.videoio_registry.getBackends()
            for b in backends_available:
                name = cv2.videoio_registry.getBackendName(b)
                print(f"  [{b}] {name}")
        else:
            print("  (无 videoio_registry, 尝试常量)")
            for name, val in backends:
                print(f"  CAP_{name} = {val}")
    except Exception as e:
        print(f"  读取失败: {e}")
    print()

    # 尝试所有组合
    print("="*60)
    print("探测器: 遍历设备 ID 0~8 × 所有后端")
    print("="*60)

    found = []
    for dev in range(9):
        for bname, bval in backends:
            try:
                if bval == 0:
                    cap = cv2.VideoCapture(dev)
                else:
                    cap = cv2.VideoCapture(dev, bval)
                opened = cap.isOpened() if cap else False

                if opened:
                    # 尝试读帧
                    got = False
                    for _ in range(5):
                        ret, frame = cap.read()
                        if ret and frame is not None and frame.size > 0:
                            got = True
                            break

                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    status = "✓" if got else "✗(黑帧)"

                    entry = (dev, bname, w, h, fps, got)
                    found.append(entry)

                    print(f"  ID={dev:1d} {bname:6s} → isOpened=✓  size={w}x{h}  "
                          f"fps={fps:.0f}  frame={status}")
                else:
                    print(f"  ID={dev:1d} {bname:6s} → isOpened=✗")

                if cap:
                    cap.release()
            except Exception as e:
                print(f"  ID={dev:1d} {bname:6s} → 异常: {e}")

    print()

    if not found:
        print("结论: 未找到任何可用摄像头组合!")
        print()
        print("可能原因:")
        print("  1. 摄像头驱动未安装")
        print("  2. 被其他程序独占 (相机App、Teams、Zoom等)")
        print("  3. Windows 隐私设置阻止访问")
        print("  4. OpenCV 编译时未包含需要的后端")
        print()
        print("Windows 摄像头隐私设置:")
        for line in check_privacy():
            print(line)
        return

    print("="*60)
    print(f"共找到 {len(found)} 个可用组合:")
    print("="*60)
    for dev, bname, w, h, fps, got in found:
        print(f"  ID={dev}  {bname:6s}  {w}x{h}  @{fps:.0f}fps  {'✓帧' if got else '✗帧'}")

    # 给出最佳建议
    print()
    print("="*60)
    print("推荐配置:")
    print("="*60)
    # 优先级: MSMF > DShow > ANY > 高分辨率优先
    priority = {"MSMF":0, "DShow":1, "ANY":2, "FFMPEG":3, "GST":4, "V4L2":5}
    found.sort(key=lambda x: (priority.get(x[1], 99), -x[2]))
    if found:
        best = found[0]
        print(f"  摄像头 ID={best[0]}, 后端={best[1]}, "f"{best[2]}x{best[3]}")
        print()
        print("在 config.yaml 中设置:")
        print(f"  frame_source:")
        print(f"    type: camera")
        print(f"    camera:")
        print(f"      device_id: {best[0]}")
        print(f"      width: {best[2]}")
        print(f"      height: {best[3]}")

if __name__ == "__main__":
    probe_silent()
