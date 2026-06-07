"""FrameSource 抽象基类 — 统一摄像头/视频文件/图片三种帧源"""

from abc import ABC, abstractmethod
import numpy as np


class FrameSource(ABC):
    """帧源抽象接口
    开发时用 VideoFileSource,
    部署时用 CameraSource,
    测试用 ImageSequenceSource
    """

    @abstractmethod
    def open(self) -> bool:
        """打开帧源，返回是否成功"""

    @abstractmethod
    def read(self) -> tuple:
        """读取一帧
        Returns:
            (True, frame) 成功
            (False, None) 失败/结束
        """

    @abstractmethod
    def release(self):
        """释放帧源资源"""

    @property
    @abstractmethod
    def fps(self) -> float:
        """帧率"""

    @property
    @abstractmethod
    def frame_count(self) -> int:
        """总帧数（摄像头返回 0）"""

    @property
    @abstractmethod
    def is_opened(self) -> bool:
        """是否已打开"""

    @property
    def frame_size(self) -> tuple:
        """返回 (width, height)"""
        return (0, 0)
