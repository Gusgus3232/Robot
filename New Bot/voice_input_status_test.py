import unittest
from unittest.mock import patch

from voice_input import IpWebcamVoiceInput


class FakeThread:
    def is_alive(self):
        return True


class FakeProcess:
    def poll(self):
        return None


class VoiceInputStatusTests(unittest.TestCase):
    def make_voice_input(self):
        voice = IpWebcamVoiceInput(
            audio_url="http://example.invalid/audio.wav",
            model_path="models/test",
        )
        voice._thread = FakeThread()
        return voice

    def test_active_listener_and_stream_are_reported_available(self):
        voice = self.make_voice_input()
        voice._process = FakeProcess()
        with patch("voice_input.shutil.which", return_value="ffmpeg"), patch(
            "voice_input.importlib.util.find_spec", return_value=object()
        ):
            status = voice.get_status()
        self.assertTrue(status["available"])
        self.assertTrue(status["listener_running"])
        self.assertTrue(status["stream_process_running"])

    def test_listener_without_stream_is_not_reported_available(self):
        voice = self.make_voice_input()
        with patch("voice_input.shutil.which", return_value="ffmpeg"), patch(
            "voice_input.importlib.util.find_spec", return_value=object()
        ):
            status = voice.get_status()
        self.assertFalse(status["available"])
        self.assertFalse(status["stream_process_running"])

    def test_missing_ffmpeg_is_reported(self):
        voice = self.make_voice_input()
        voice._process = FakeProcess()
        with patch("voice_input.shutil.which", return_value=None), patch(
            "voice_input.importlib.util.find_spec", return_value=object()
        ):
            status = voice.get_status()
        self.assertFalse(status["ffmpeg_available"])
        self.assertFalse(status["available"])


if __name__ == "__main__":
    unittest.main()
