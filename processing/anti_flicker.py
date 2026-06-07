"""抗频闪合成 — 多帧逐像素取最大值"""

from collections import deque
import numpy as np


class AntiFlicker:
    """抗 LED PWM 频闪合成器
    通过连续 N 帧逐像素取最大值，合成出完整的数字画面。
    """

    def __init__(self, buffer_size: int = 4):
        """
        Args:
            buffer_size: 缓存帧数，推荐 3-6 帧
                         数值越大抗频闪越好，但延迟越高
        """
        self.buffer_size = buffer_size
        self.buffer = deque(maxlen=buffer_size)

    def process(self, gray_frame: np.ndarray) -> np.ndarray:
        """输入当前帧（灰度），返回合成帧"""
        self.buffer.append(gray_frame)

        if len(self.buffer) < 2:
            return gray_frame

        # 逐像素取最大值合成
        result = np.maximum.reduce(list(self.buffer))
        return result

    def reset(self):
        """清空缓存"""
        self.buffer.clear()
