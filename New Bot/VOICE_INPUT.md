# IP Webcam voice input

The robot can listen to the Samsung phone's IP Webcam microphone stream and
recognize commands locally after hearing a wake phrase. Typed terminal input
continues to work.

## One-time computer setup

1. In IP Webcam, grant microphone permission and start the server.
2. Keep the phone and robot computer on the same Wi-Fi network.
3. Confirm the audio endpoint works by opening
   `http://PHONE_IP:8080/audio.wav` in VLC or another audio player.
4. Install the Python dependencies from the `New Bot` directory:

   ```powershell
   python -m pip install -r requirements.txt
   ```

5. Install FFmpeg and make sure `ffmpeg` is available on PATH. In a new
   PowerShell window, `ffmpeg -version` should print its version.
6. On first launch, the voice listener automatically downloads and extracts
   `vosk-model-small-en-us-0.15` into `New Bot/models/`. This is a one-time
   download (roughly 40 MB) and requires internet access. To install manually,
   download the model from https://alphacephei.com/vosk/models and extract it so
   this directory exists:

   ```
   New Bot/models/vosk-model-small-en-us-0.15/
   ```

## Configuration

In `robot_chat.py`, set `CAMERA_AUDIO_URL` to the same phone IP and port
used by `CAMERA_URL`, with the path `/audio.wav`.

The default wake phrase is `hey robot`. Change `VOICE_WAKE_PHRASE` in
`robot_chat.py` to customize it.

## Use

Start IP Webcam's server, then launch `Robot_Chat`. Say:

- "Hey robot" (pause for the wake confirmation)
- "Describe what you see"

The recognized command is sent through the same `RobotAgent.run()` path as
typed text. Voice recognition is offline after the model is installed; the
audio stream stays on your local network. If FFmpeg or the Python `vosk` package is missing, voice input reports the exact
prerequisite and typed input remains available. If only the model is missing, the
listener attempts the one-time automatic download.

This first version uses a phrase detector rather than a dedicated low-power
wake-word engine. It continuously decodes the phone's audio stream, so it
uses more CPU than a specialized wake-word detector.
