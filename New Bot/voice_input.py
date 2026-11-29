"""Wake-word voice input from the Android IP Webcam audio stream.

Requires ffmpeg on PATH and the Vosk Python package. The small English Vosk
model is downloaded automatically on first launch. Audio remains local:
the phone streams to this computer and Vosk performs recognition offline.
"""
import json
import importlib.util
from array import array
import shutil
import subprocess
import threading
import time
import urllib.request
import zipfile
from pathlib import Path


class IpWebcamVoiceInput:
    def __init__(
        self,
        audio_url,
        model_path,
        wake_phrase="hey robot",
        on_command=None,
    ):
        self.audio_url = audio_url
        self.model_path = Path(model_path)
        self.wake_phrase = wake_phrase.lower().strip()
        self.on_command = on_command
        self._thread = None
        self._stop_event = threading.Event()
        self._process = None

    def start(self, on_command=None):
        if on_command is not None:
            self.on_command = on_command
        if not self.audio_url:
            print("[Voice] Disabled: no IP Webcam audio URL configured.")
            return False
        # The Vosk model is not stored in Git. Bootstrap it locally on first
        # launch instead of silently disabling voice when the folder is absent.
        if shutil.which("ffmpeg") is None:
            print("[Voice] Disabled: FFmpeg was not found on PATH.")
            print("       See New Bot/VOICE_INPUT.md for one-time setup.")
            return False
        try:
            import vosk  # noqa: F401
        except ImportError:
            print("[Voice] Disabled: install dependencies with pip install -r requirements.txt")
            return False
        if self._thread and self._thread.is_alive():
            return True

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._listen_loop,
            name="ip-webcam-voice",
            daemon=True,
        )
        self._thread.start()
        print(
            f"[Voice] Listener starting; wake phrase is '{self.wake_phrase}'. "
            "If needed, the Vosk model will be installed automatically."
        )
        return True

    def get_status(self):
        """Return read-only status for the configured speech-input interface."""
        process = self._process
        stream_process_running = (
            process is not None and process.poll() is None
        )
        ffmpeg_available = shutil.which("ffmpeg") is not None
        try:
            vosk_available = importlib.util.find_spec("vosk") is not None
        except (ImportError, ValueError):
            vosk_available = False
        listener_running = (
            self._thread is not None and self._thread.is_alive()
        )
        return {
            "configured": bool(self.audio_url),
            "ffmpeg_available": ffmpeg_available,
            "vosk_available": vosk_available,
            "listener_running": listener_running,
            "stream_process_running": stream_process_running,
            "available": (
                bool(self.audio_url)
                and ffmpeg_available
                and vosk_available
                and listener_running
                and stream_process_running
            ),
        }

    def stop(self):
        self._stop_event.set()
        process = self._process
        if process and process.poll() is None:
            process.terminate()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _download_model(self):
        archive_url = (
            "https://alphacephei.com/vosk/models/"
            "vosk-model-small-en-us-0.15.zip"
        )
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        archive_path = self.model_path.parent / (
            self.model_path.name + ".zip"
        )
        partial_path = archive_path.with_suffix(archive_path.suffix + ".part")

        print(
            "[Voice] Vosk model is missing. Downloading the small English "
            "offline speech model (one-time setup)..."
        )
        try:
            with urllib.request.urlopen(archive_url, timeout=30) as response:
                with partial_path.open("wb") as output:
                    while not self._stop_event.is_set():
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)

            if self._stop_event.is_set():
                partial_path.unlink(missing_ok=True)
                return False

            if not partial_path.is_file() or partial_path.stat().st_size == 0:
                raise RuntimeError("The Vosk model download was empty.")

            partial_path.replace(archive_path)
            root = self.model_path.parent.resolve()
            with zipfile.ZipFile(archive_path, "r") as archive:
                for member in archive.infolist():
                    destination = (root / member.filename).resolve()
                    if destination != root and root not in destination.parents:
                        raise RuntimeError(
                            "The Vosk model archive contains an unsafe path."
                        )
                archive.extractall(root)

            if not self.model_path.is_dir():
                raise RuntimeError(
                    f"Archive extracted, but expected model folder "
                    f"was not created: {self.model_path}"
                )

            archive_path.unlink(missing_ok=True)
            print(f"[Voice] Vosk model installed at {self.model_path}")
            return True
        except Exception:
            partial_path.unlink(missing_ok=True)
            print(
                "[Voice] Automatic Vosk setup failed. Check internet access "
                "and see New Bot/VOICE_INPUT.md for manual installation."
            )
            raise

    def _listen_loop(self):
        try:
            from vosk import KaldiRecognizer, Model
        except ImportError:
            print("[Voice] Disabled: install dependencies with pip install -r requirements.txt")
            return

        if not self.model_path.is_dir():
            try:
                if not self._download_model():
                    return
            except Exception as error:
                print(f"[Voice] Could not prepare Vosk model: {error}")
                return

        try:
            model = Model(str(self.model_path))
        except Exception as error:
            print(f"[Voice] Could not load Vosk model: {error}")
            return

        while not self._stop_event.is_set():
            try:
                self._stream_session(model, KaldiRecognizer)
            except Exception as error:
                if not self._stop_event.is_set():
                    print(f"\n[Voice] Audio stream unavailable: {error}")
                    print("[Voice] Retrying in 3 seconds...")
                    self._stop_event.wait(3)

    def _stream_session(self, model, recognizer_type):
        command = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", self.audio_url,
            "-vn", "-f", "s16le", "-acodec", "pcm_s16le",
            "-ar", "16000", "-ac", "1", "pipe:1",
        ]
        self._process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )

        wake_recognizer = recognizer_type(
            model, 16000, json.dumps([self.wake_phrase, "[unk]"])
        )
        command_recognizer = None
        command_started_at = None
        last_voice_at = None
        command_has_audio = False
        silence_seconds = 1.4
        no_speech_timeout = 8.0
        print("[Voice] Listening for wake phrase...")

        try:
            while not self._stop_event.is_set():
                audio = self._process.stdout.read(4000)
                if not audio:
                    raise RuntimeError("IP Webcam audio stream ended")

                now = time.monotonic()
                if command_recognizer is None:
                    if wake_recognizer.AcceptWaveform(audio):
                        heard = json.loads(wake_recognizer.Result()).get("text", "")
                    else:
                        heard = json.loads(wake_recognizer.PartialResult()).get("partial", "")

                    if self.wake_phrase in heard.lower():
                        command_recognizer = recognizer_type(model, 16000)
                        command_started_at = now
                        last_voice_at = None
                        command_has_audio = False
                        print("\n[Voice] Wake phrase detected. Say your command.")
                    continue

                # IP Webcam streams may not produce a clean Vosk endpoint.
                # A quiet-gap fallback ensures we return to wake-word mode.
                samples = array("h")
                samples.frombytes(audio[:len(audio) - (len(audio) % 2)])
                average_level = (
                    sum(abs(sample) for sample in samples) / len(samples)
                    if samples else 0
                )
                if average_level >= 300:
                    command_has_audio = True
                    last_voice_at = now

                if command_recognizer.AcceptWaveform(audio):
                    recognized = json.loads(command_recognizer.Result()).get("text", "").strip()
                    finished = True
                elif command_has_audio and last_voice_at is not None and now - last_voice_at >= silence_seconds:
                    recognized = json.loads(command_recognizer.FinalResult()).get("text", "").strip()
                    finished = True
                elif not command_has_audio and command_started_at is not None and now - command_started_at >= no_speech_timeout:
                    recognized = ""
                    finished = True
                else:
                    finished = False

                if finished:
                    if recognized and self.on_command:
                        self.on_command(recognized)
                        print(f"\n[Voice] Heard: {recognized}")
                    elif not recognized:
                        print("\n[Voice] No command detected.")
                    command_recognizer = None
                    command_started_at = None
                    last_voice_at = None
                    command_has_audio = False
                    wake_recognizer = recognizer_type(
                        model, 16000, json.dumps([self.wake_phrase, "[unk]"])
                    )
                    print("[Voice] Listening for wake phrase...")
        finally:
            if self._process and self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self._process.kill()
            self._process = None
