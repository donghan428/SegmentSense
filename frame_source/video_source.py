"""视频文件帧源 — 开发阶段使用"""

import cv2
import numpy as np
from .base import FrameSource
from utils.logger import get_logger


class VideoFileSource(FrameSource):
    """从本地视频文件读取帧"""

    def __init__(self, path: str, loop: bool = True):
        self.path = path
        self.loop = loop
        self._cap = None
        self._fps = 0.0
        self._frame_count = 0
        self._frame_width = 0
        self._frame_height = 0
        self._log = get_logger("VideoFileSource")

    def open(self) -> bool:
        try:
            self._cap = cv2.VideoCapture(self.path)
            if not self._cap.isOpened():
                self._log.error("无法打开视频文件: %s", self.path)
                return False
            self._fps = self._cap.get(cv2.CAP_PROP_FPS)
            self._frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self._frame_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self._frame_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self._log.info(
                "视频已加载: %s (%dx%d, %.1f fps, %d 帧)",
                self.path, self._frame_width, self._frame_height,
                self._fps, self._frame_count,
            )
            return True
        except Exception as e:
            self._log.exception("打开视频文件异常: %s", e)
            return False

    def read(self) -> tuple:
        if self._cap is None:
            return False, None
        ret, frame = self._cap.read()
        if not ret and self.loop:
            # 循环播放
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self._cap.read()
        if ret:
            return True, frame
        return False, None

    def release(self):
        if self._cap:
            self._cap.release()
            self._cap = None

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def frame_size(self) -> tuple:
        return (self._frame_width, self._frame_height)
