# SegmentSense — 7-Segment LED Display Recognition for Torque Wrench Calibration

Real-time recognition of **red 7-segment LED digits** for torque wrench calibration testing. Captures display values from a torque wrench tester, decodes them via image processing, and automatically detects peak calibration values.

## Features

- **Red LED enhancement** — channel-difference (`R - max(G,B)`) with HSV fallback
- **Fixed-ROI architecture** — color-locate once, then pure recognition (no per-frame tracking)
- **7-segment decoder** — vertical-projection digit splitting + right-edge-aligned expansion + fixed-zone segment detection
- **Adaptive segment threshold** — auto-determines ON/OFF boundary per digit using cluster gap analysis
- **Anti-flicker synthesis** — multi-frame max-value fusion for LED PWM displays
- **Peak detection** — state-machine-based rise/fall/lock detection for calibration values
- **Morphological cleanup** — close to repair broken segments, vertical-open to separate decimal points, erode to reduce red glow
- **Image quality gating** — Laplacian variance skips blurry frames
- **Format validation** — regex `^\d{2}\.\d$` enforces calibration output format
- **Audio feedback** — Windows TTS voice prompts during calibration workflow
- **Full GUI** — PyQt5 calibration panel, live preview, history, settings

## System Requirements

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| Python | 3.10+ | 3.11+ |
| Camera | USB camera 480p+ | 720p, manual exposure |
| OS | Windows 10/11 | Windows 11 |
| RAM | 4 GB | 8 GB |
| CPU | Any dual-core | Any quad-core |

## Installation

```bash
# 1. Clone
git clone https://github.com/YOUR_USER/SegmentSense.git
cd SegmentSense

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python main.py
```

### Camera Setup

If your camera is not detected, run the diagnostic tool:

```bash
python tools/diagnose_recognition.py --camera 0 --save debug
```

This saves all intermediate processing stages to `debug/` for visual inspection.

### Single Image Test

Test recognition on a static image:

```bash
python tools/test_image.py path/to/image.jpg --save output
```

Or drag the image onto `tools/test_image.bat`.

## Project Structure

```
SegmentSense/
├── main.py                    # Application entry point
├── config.yaml                # Main configuration (camera, OCR, peaks, etc.)
├── requirements.txt
│
├── processing/                # Core image processing pipeline
│   ├── pipeline.py            # ProcessFrame orchestration (clarity gate → enhance → morph → decode → validate)
│   ├── seven_segment.py       # 7-segment decoder (projection split + segment detection + template match)
│   ├── red_enhance.py         # Red LED enhancement (channel-diff primary, HSV fallback)
│   ├── anti_flicker.py        # Multi-frame max-value fusion for LED PWM
│   ├── roi_finder.py          # Color-based ROI detection (red mask → bounding box)
│   └── template_matcher.py    # Optional template-matching engine
│
├── peak_detection/            # Peak detection state machine
│   └── peak_detector.py       # Rise/fall/lock detection for calibration values
│
├── frame_source/              # Frame acquisition abstraction
│   ├── camera_source.py       # USB camera reader
│   └── video_source.py        # Video file reader
│
├── ui/                        # PyQt5 GUI
│   ├── main_window.py         # Main application window
│   ├── calibration_panel.py   # Calibration test panel
│   ├── preview_widget.py      # Live camera preview
│   ├── settings_dialog.py     # Settings editor
│   ├── history_dialog.py      # Calibration history viewer
│   └── qr_scanner.py          # QR code scanner for wrench identification
│
├── data/                      # Data persistence
│   ├── database.py            # SQLite database manager
│   ├── calibration_db.py      # Calibration records
│   ├── wrench_db.py           # Wrench info library
│   └── screenshot.py          # Peak frame capture
│
├── audio/
│   └── audio_feedback.py      # Windows TTS voice prompts
│
├── ocr_app/                   # Standalone OCR application (alternative entry point)
│   └── main.py
│
├── utils/
│   ├── logger.py              # Logging configuration
│   └── image_utils.py         # Image helper functions
│
├── config/
│   └── config_manager.py      # YAML config loader
│
├── tests/
│   └── test_seven_segment.py  # Unit tests for 7-segment decoder
│
└── tools/
    ├── diagnose_recognition.py  # Step-by-step diagnostic tool
    ├── test_image.py            # Single-image test script
    └── test_image.bat           # Drag-and-drop batch wrapper
```

## How It Works

### Recognition Pipeline

```
Frame → Clarity Gate → Red Enhance → Morphological Cleanup → Anti-Flicker → Decode → Format Validate
```

1. **Clarity Gate** — Laplacian variance < 50 → frame skipped (motion blur rejection)
2. **Red Enhance** — `R - max(G,B)` channel difference isolates red LED glow; HSV fallback for dim scenes
3. **Morphological Cleanup** — close to repair broken segments, vertical-open to separate decimal points from digits, erode to reduce glow halo
4. **Anti-Flicker** — max-value fusion over N frames defeats LED PWM partial-illumination
5. **Decode** — OTSU binarize → vertical projection split (right-edge-aligned expansion) → fixed-zone segment detection (adaptive threshold per digit) → template matching fallback
6. **Format Validate** — output must match `^\d{2}\.\d$` or frame is rejected

### 7-Segment Decoder (`seven_segment.py`)

**Core innovation:** Right-edge-aligned digit expansion preserves segment positional context.

- Projection finds digit regions (foreground columns)
- Digit width estimated from wide regions (`> max_width * 0.5`) or inter-digit pitch (`pitch * 0.85`)
- Each region expanded leftward from its right edge to full digit width
- Segment detection uses 7 fixed relative zones with adaptive ON/OFF thresholding per digit

Segment detection threshold is computed per-digit: the 7 zone brightness ratios are sorted, and the largest gap (> 0.25, with ON cluster > 0.50 and OFF cluster < 0.30) determines the boundary. This eliminates sensitivity to global brightness changes.

## Configuration

See `config.yaml`. Key sections:

| Section | Key Parameters |
|---------|---------------|
| `ocr` | `segment_threshold`, `red_hsv_lower/upper`, `antiflicker_frames`, `clarity_threshold` |
| `peak_detection` | `noise_threshold`, `rise_frames`, `decline_ratio`, `lock_cooldown` |
| `roi` | `mode` (auto/manual), `manual_rect` coordinates |
| `frame_source` | `type` (camera/video), `device_id`, `resolution` |

## Recognition Quality Assessment

Run the diagnostic tool on a captured frame:

```bash
python tools/diagnose_recognition.py --image test.jpg --save debug_output
```

Check these key quality indicators in the console output:

| Metric | Good | Marginal | Bad |
|--------|------|----------|-----|
| Laplacian clarity | ≥ 50 | 20–49 | < 20 |
| Foreground ratio | 5%–60% | — | < 5% or > 60% |
| Digit confidence | > 0.80 | 0.60–0.80 | < 0.60 |
| Segment detection match | dist=0 | dist=1 | dist≥2 |

## Known Limitations

- **Camera quality matters** — motion blur and low resolution are the #1 failure cause. Fix camera on a stable mount, use manual exposure.
- **Red LED only** — designed for red 7-segment displays (torque wrench calibration standard). Other colors need threshold adjustment.
- **Format-specific** — expects `XX.X` calibration output format. Other patterns need regex changes in `pipeline.py`.
- **Single ROI** — one display at a time. Multiple displays not supported.
- **Windows audio** — TTS uses `win32com.client` (Windows only).

## Development Status

| Component | Status | Notes |
|-----------|--------|-------|
| 7-segment decoder | ✅ Stable | V6 — projection + right-edge expansion + adaptive threshold |
| Red enhancement | ✅ Stable | Channel-diff primary, HSV fallback |
| Pipeline (process_frame) | ✅ Stable | Clarity gate, morph cleanup, anti-flicker, format validation |
| GUI | ✅ Functional | PyQt5 calibration panel, preview, history |
| Peak detection | ✅ Stable | State-machine with rise/fall/lock |
| Audio feedback | ✅ Stable | Windows TTS |
| Database | ✅ Stable | SQLite for wrench library + calibration records |
| Unit tests | ⚠️ Minimal | Only `test_seven_segment.py` (5 tests) |
| Real-camera validation | ❌ Not done | All testing on synthetic images |

## Contributing

This project is open for community improvement. Key areas where help is most valuable:

### High Priority

1. **Real-world camera testing** — test with actual torque wrench calibration display; collect failure cases
2. **Segment zone calibration** — the 7 fixed SEGMENT_ZONES assume standard 7-segment proportions. Real displays vary. Add auto-calibration that detects segment positions from the image.
3. **Robust digit splitting** — current projection split fails when digits are too close or the decimal point merges with a digit. A connected-component-aware split would be more robust.
4. **Adaptive template matching** — templates are synthetically generated. On real images, template NCC scores are low (0.4–0.6) for thin digits like '1'. Better: generate templates that match the actual display font by averaging many real digit crops.

### Medium Priority

5. **More unit tests** — add tests for `red_enhance.py`, `pipeline.py`, `peak_detector.py`, `roi_finder.py`
6. **Non-red display support** — generalize color enhancement for green/blue/white 7-segment displays
7. **Video file testing** — `test_multi_digit` in the test file only tests synthetic images. Add a test harness for real video files.
8. **Performance profiling** — profile `process_frame` latency; optimize slow paths (anti-flicker max-reduce, connected components)

### Low Priority

9. **Cross-platform audio** — replace `win32com.client` TTS with cross-platform solution
10. **Documentation** — add API docs, architecture decision records, config schema reference
11. **CI/CD** — GitHub Actions for automated testing
12. **Packaging** — PyInstaller or Nuitka for standalone .exe distribution

### How to Contribute

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-improvement`)
3. Commit your changes (`git commit -am 'Add my improvement'`)
4. Push to the branch (`git push origin feature/my-improvement`)
5. Open a Pull Request

Please include test cases for any new functionality and ensure existing tests pass:

```bash
python tests/test_seven_segment.py
```

## License

MIT License — see [LICENSE](LICENSE) (if applicable).
