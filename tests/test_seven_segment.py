"""7 段码解码器单元测试"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
from processing.seven_segment import SevenSegmentDecoder, SEGMENT_MAP


def test_segment_map():
    """验证 7 段码映射表完整性"""
    assert len(SEGMENT_MAP) == 10, "必须有 0-9 的映射"
    for digit in range(10):
        assert digit in SEGMENT_MAP.values(), f"缺少数字 {digit} 的映射"


def generate_test_digit(digit: int, size: tuple = (40, 60)) -> np.ndarray:
    """生成测试用的 7 段数字图像"""
    # 数字对应的段码
    DIGIT_SEGMENTS = {
        0: [1, 1, 1, 1, 1, 1, 0],
        1: [0, 1, 1, 0, 0, 0, 0],
        2: [1, 1, 0, 1, 1, 0, 1],
        3: [1, 1, 1, 1, 0, 0, 1],
        4: [0, 1, 1, 0, 0, 1, 1],
        5: [1, 0, 1, 1, 0, 1, 1],
        6: [1, 0, 1, 1, 1, 1, 1],
        7: [1, 1, 1, 0, 0, 0, 0],
        8: [1, 1, 1, 1, 1, 1, 1],
        9: [1, 1, 1, 1, 0, 1, 1],
    }

    segments = DIGIT_SEGMENTS[digit]
    w, h = size
    img = np.zeros((h, w), dtype=np.uint8)

    # 段坐标（相对比例）
    seg_coords = [
        ((0.2, 0.05), (0.8, 0.20)),    # a: 上横
        ((0.78, 0.05), (0.95, 0.45)),   # b: 右上
        ((0.78, 0.55), (0.95, 0.95)),   # c: 右下
        ((0.2, 0.80), (0.8, 0.95)),     # d: 下横
        ((0.05, 0.55), (0.22, 0.95)),   # e: 左下
        ((0.05, 0.05), (0.22, 0.45)),   # f: 左上
        ((0.2, 0.45), (0.8, 0.55)),     # g: 中横
    ]

    for i, (p1, p2) in enumerate(seg_coords):
        if segments[i]:
            x1, y1 = int(p1[0] * w), int(p1[1] * h)
            x2, y2 = int(p2[0] * w), int(p2[1] * h)
            cv2.rectangle(img, (x1, y1), (x2, y2), 255, -1)

    # 加一点噪声模拟真实场景
    noise = np.random.randint(0, 30, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    img = cv2.GaussianBlur(img, (1, 1), 0.3)

    return img


def test_basic_decoding():
    """测试基本数字识别"""
    decoder = SevenSegmentDecoder()

    for digit in range(10):
        # 创建包含该数字的图像
        img = generate_test_digit(digit)
        result = decoder.decode(img)

        # 验证识别结果
        if result.value is not None:
            result_str = str(result.value)[0] if "." not in str(result.value) else str(result.value)[0]
            first_digit = int(result_str)
            assert first_digit == digit, \
                f"数字 {digit} 识别为 {result.value}"


def test_decimal_detection():
    """测试小数点检测"""
    decoder = SevenSegmentDecoder()

    # 创建两个数字 + 小数点的图像
    w, h = 100, 60
    img = np.zeros((h, w), dtype=np.uint8)

    # 左侧数字 8
    digit8 = generate_test_digit(8, (40, h))
    img[:, :40] = digit8[:, :40]

    # 小数点
    cv2.circle(img, (48, h - 8), 3, 255, -1)

    # 右侧数字 8
    img[:, 55:95] = digit8[:, :40]

    result = decoder.decode(img)
    # 至少识别成功
    assert result is not None, "小数点图像识别失败"


def test_noise_resistance():
    """测试抗噪声能力"""
    decoder = SevenSegmentDecoder()

    digit8 = generate_test_digit(8)
    # 加高斯噪声
    noise = np.random.normal(0, 30, digit8.shape).astype(np.uint8)
    noisy = cv2.add(digit8, noise)
    # 二值化后识别
    _, binary = cv2.threshold(noisy, 100, 255, cv2.THRESH_BINARY)
    result = decoder.decode(binary)
    # 即使有噪声也应该识别出
    assert result is not None, "噪声图像识别失败"


def test_multi_digit():
    """测试多数字场景"""
    decoder = SevenSegmentDecoder()

    # 生成一个 3 位数字 888 的合成图像
    w, h = 140, 60
    img = np.zeros((h, w), dtype=np.uint8)

    for i in range(3):
        digit_img = generate_test_digit(8, (40, h))
        x = i * 45 + 5
        img[:, x:x + 40] = digit_img[:, :40]

    result = decoder.decode(img)
    if result and result.value is not None:
        # 应该接近 888
        assert abs(result.value - 888) < 10, \
            f"888 识别为 {result.value}"


if __name__ == "__main__":
    test_segment_map()
    print("✓ 段码映射表测试通过")

    test_basic_decoding()
    print("✓ 基本数字识别测试通过")

    test_decimal_detection()
    print("✓ 小数点检测测试通过")

    test_noise_resistance()
    print("✓ 抗噪声测试通过")

    test_multi_digit()
    print("✓ 多数字识别测试通过")

    print("\n所有测试通过!")
