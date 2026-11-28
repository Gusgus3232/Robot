# YOLOE perception setup

The live detector is **YOLOE-26s text-prompted instance segmentation**. It replaces
RT-DETR and is the sole object detector. The robot supplies a broad, curated
vocabulary of everyday objects so detections use the exact prompted category names
instead of choosing among the prompt-free model's 4,585 tags. **ByteTrack provides the live object
identities and bounding-box tracking**; there is no optical-flow tracker or
Florence-2 fallback in the runtime.

## AMD Radeon RX 7700 XT

The RX 7700 XT is RDNA 3 / **gfx1101**. Use an AMD ROCm-enabled PyTorch build;
the ordinary PyPI PyTorch wheel will generally not expose this AMD GPU.

For a compatible Windows 11 system with ROCm 10.2.0 and Python 3.11-3.14,
install the AMD PyTorch build in the project's active virtual environment:

```powershell
python -m pip install -r requirements-vision-amd-rocm10.2.txt
```

Then install the remaining vision dependencies:

```powershell
python -m pip install -r requirements-vision.txt
```

AMD's supported GPU, OS, Python and wheel matrix can change. Confirm the current
RX 7700 XT / gfx1101 support and driver prerequisites in the official
[ROCm PyTorch installation guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)
before changing an existing working environment.

Verify that PyTorch can actually see the Radeon GPU:

```powershell
python -c "import torch; print('GPU available:', torch.cuda.is_available()); print('HIP:', torch.version.hip); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')"
```

The code intentionally reports and exposes its selected backend. If this prints
`GPU available: False`, YOLOE will fall back to CPU; do not treat that as a
successful GPU setup.

## Smoke test

From the `New Bot` directory, run:

```powershell
python yoloe_smoke_test.py
```

Optionally provide a local image to verify actual object detections and masks:

```powershell
python yoloe_smoke_test.py --image path\to\test-image.jpg
```

The first run downloads `yoloe-26s-seg.pt` and initializes the text-prompt encoder.
YOLOE may install its CLIP tokenizer dependency and download the MobileCLIP2 text
encoder on that first run. The robot then saves reusable prompt embeddings in
`%LOCALAPPDATA%/AutonomousRobot/models/robot_everyday_objects.npz`; later launches
reuse that profile and do not need to rebuild the vocabulary.

## Runtime tuning

Defaults are 640-pixel inference, confidence 0.18, and FP32 for initial stability.
The prompted vocabulary is defined by `FastPerception.CLASS_NAMES` in
`perception/fast_detector.py`; keep categories canonical and avoid adding many
near-duplicate synonyms because each prompt becomes a separate class.
Environment overrides:

- `ROBOT_YOLOE_IMAGE_SIZE=640`
- `ROBOT_YOLOE_CONFIDENCE=0.18`
- `ROBOT_YOLOE_MAX_DETECTIONS=100`
- `ROBOT_YOLOE_HALF=1` to try FP16 after the FP32 path is verified

The detector publishes boxes, ByteTrack IDs and per-instance masks. Color
matching uses pixels inside the segmentation mask rather than the entire
rectangular box. Navigation reads the newest YOLOE/ByteTrack box directly on
each control iteration. If a detection drops out, it pauses and attempts
reacquisition using the last ByteTrack identity and bounding-box overlap.

FPS and inference latency must be measured on the actual PC. No FPS target is
assumed from benchmark numbers published for other GPUs.
