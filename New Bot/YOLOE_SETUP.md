# YOLOE perception setup

The live detector is **YOLOE-26s prompt-free instance segmentation**. It replaces
RT-DETR as the continuous detector. ByteTrack and the optical-flow tracker remain
in place. Florence-2 is no longer preloaded; it remains an on-demand fallback for
queries the live detector does not match.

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

The first run downloads the YOLOE checkpoint. The prompt-free checkpoint uses
its built-in vocabulary and does not require a text encoder or `set_classes()`.

## Runtime tuning

Defaults are 640-pixel inference, confidence 0.18, and FP32 for initial stability.
Environment overrides:

- `ROBOT_YOLOE_IMAGE_SIZE=640`
- `ROBOT_YOLOE_CONFIDENCE=0.18`
- `ROBOT_YOLOE_MAX_DETECTIONS=100`
- `ROBOT_YOLOE_HALF=1` to try FP16 after the FP32 path is verified

The detector publishes boxes, ByteTrack IDs and per-instance masks. Color
matching uses pixels inside the segmentation mask rather than the entire
rectangular box. Navigation periodically re-anchors its flow tracker from the
latest YOLOE snapshot without launching another inference.

FPS and inference latency must be measured on the actual PC. No FPS target is
assumed from benchmark numbers published for other GPUs.
