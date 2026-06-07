"""音频反馈系统 — Windows TTS + 提示音

提供语音播报和简单提示音，用于单人操作场景。
当用户不在电脑前时，语音提示知晓系统状态。
"""

import threading
import time
from typing import Optional
from utils.logger import get_logger


class AudioFeedback:
    """音频反馈管理器

    使用方法:
        audio = AudioFeedback(enabled=True)
        audio.speak("测试开始")
        audio.beep()  # 短促提示音
    """

    def __init__(self, enabled: bool = True, volume: int = 80, rate: int = 0):
        """
        Args:
            enabled: 是否启用
            volume: TTS 音量 (0-100)
            rate: TTS 语速 (-10 ~ 10)
        """
        self.enabled = enabled
        self.volume = volume
        self.rate = rate
        self._speaker = None
        self._lock = threading.Lock()
        self._log = get_logger("AudioFeedback")
        self._tts_available = self._check_tts()

    def _check_tts(self) -> bool:
        """检查 TTS 是否可用"""
        try:
            import win32com.client
            speaker = win32com.client.Dispatch("SAPI.SpVoice")
            if speaker:
                return True
        except Exception:
            pass
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.stop()
            return True
        except Exception:
            pass
        self._log.warning("TTS 不可用，语音播报已禁用")
        return False

    def speak(self, text: str, wait: bool = False):
        """语音播报文本

        Args:
            text: 要播报的文本
            wait: 是否等待播报完成（阻塞）
        """
        if not self.enabled or not self._tts_available:
            return

        def _speak():
            with self._lock:
                try:
                    # 优先使用 Windows SAPI（更稳定）
                    import win32com.client
                    if self._speaker is None:
                        self._speaker = win32com.client.Dispatch("SAPI.SpVoice")
                        self._speaker.Rate = self.rate
                        self._speaker.Volume = self.volume
                    self._speaker.Speak(text, 1 if not wait else 0)
                except Exception:
                    try:
                        # 备选 pyttsx3
                        import pyttsx3
                        engine = pyttsx3.init()
                        engine.say(text)
                        if wait:
                            engine.runAndWait()
                        else:
                            engine.startLoop(False)
                            engine.iterate()
                    except Exception as e:
                        self._log.warning("语音播报失败: %s", e)

        if wait:
            _speak()
        else:
            threading.Thread(target=_speak, daemon=True).start()

    def beep(self, frequency: int = 1000, duration: int = 200):
        """播放短促提示音

        Args:
            frequency: 频率 (Hz)
            duration: 持续 (ms)
        """
        if not self.enabled:
            return
        try:
            import winsound
            winsound.Beep(frequency, duration)
        except Exception:
            pass

    def beep_ok(self):
        """合格提示音（短促2声）"""
        self.beep(1200, 150)
        time.sleep(0.1)
        self.beep(1500, 200)

    def beep_fail(self):
        """不合格提示音（长3声）"""
        self.beep(400, 300)
        time.sleep(0.2)
        self.beep(400, 300)
        time.sleep(0.2)
        self.beep(600, 500)

    def beep_locked(self):
        """峰值锁定提示音（短1声）"""
        self.beep(1000, 100)

    def speak_test_start(self, seq: int):
        """播报测试开始"""
        self.speak(f"请开始第 {seq} 次施力")

    def speak_peak_locked(self, seq: int, value: float, result: str):
        """播报峰值锁定"""
        self.speak(f"第 {seq} 次，{value:.1f} 牛顿米，{result}")

    def speak_session_done(self, passed: bool):
        """播报全部完成"""
        if passed:
            self.speak("全部五次测试已完成")
        else:
            self.speak("全部五次测试已完成，请查看结果")

    def speak_retest(self):
        """播报需要复测"""
        self.speak("不合格，请准备复测")
