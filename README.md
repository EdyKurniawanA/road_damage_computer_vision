# Road Damage Computer Vision — Real-Time PySide6 Desktop App (YOLO / ONNX)

A real-time **PySide6 (Qt) computer vision desktop application** for detecting road hazards (potholes and transverse cracks) from live DJI drone RTMP video streams using **YOLO / ONNX Runtime** inference, complete with live FPS/CPU/RAM metrics, serial GPS synchronization, and CSV logging.

> **Interactive Live Demo & Portfolio:** [edykurniawana.github.io](https://edykurniawana.github.io/) • **Full Unedited Drone Recordings:** [Google Drive Folder](https://drive.google.com/drive/folders/1QxLaQNnus46diHHplJTRjGXw7M42Tf07)

## Live Inference Captures (25–30 FPS on Real Indonesian Roads)
| Pothole Detection (29.4 FPS) | Transverse Cracks (25.3 FPS) | Aerial Inspection (26.6 FPS) |
| :---: | :---: | :---: |
| ![Pothole Detection](https://edykurniawana.github.io/assets/pothole-detection.png) | ![Transverse Cracks](https://edykurniawana.github.io/assets/transverse-crack.png) | ![Aerial Inspection](https://edykurniawana.github.io/assets/aerial-inspection.png) |

## Key Engineering Highlights
- **Real-Time Threaded Inference:** Background worker thread (`src/core/worker_thread.py`) decouples video decoding, YOLO/ONNX inference, and Qt UI updates to sustain **25–30 FPS**.
- **ONNX Optimization:** Includes conversion and runtime API utilities (`convert_model.py`, `onnx_api.py`) plus smoke & integration tests (`test_onnx_simple.py`, `test_onnx_integration.py`).
- **Live System & GPS Telemetry:** Displays live FPS, CPU/RAM usage, per-class hazard counters (`class_counter.py`), serial GPS diagnostics (`diagnose_serial.py`, `gps_data_export.py`), and automated CSV logging (`logger.py`).
- **Companion Repos:** [drone-yolo](https://github.com/EdyKurniawanA/drone-yolo) • [dji-yolo-detection](https://github.com/EdyKurniawanA/dji-yolo-detection) (Next.js 15 Web UI)

## Project Structure
```text
road_damage_computer_vision/
├── main.py                      # Application entry point
├── convert_model.py             # YOLO → ONNX model export
├── onnx_api.py                  # ONNX Runtime inference wrapper
├── gps_data_export.py           # GPS telemetry exporter
├── src/
│   ├── config/settings.py       # RTMP, ports, and model defaults
│   ├── core/
│   │   ├── class_counter.py     # Per-class detection counter
│   │   ├── logger.py            # Automated CSV logging
│   │   └── worker_thread.py     # Threaded inference + I/O
│   └── ui/
│       ├── home_screen.py       # Stream, model, and GPS configuration
│       ├── main_screen.py       # Live video + metrics dashboard
│       ├── performance_chart.py # Live performance widget
│       └── main_window.py       # Window orchestration
└── arduino_ide/                 # Companion GPS hardware sketches
```

## Quick Start
```bash
pip install PySide6 opencv-python onnxruntime ultralytics pyserial psutil
python main.py
```

---

### Author
**Edy Kurniawan Aksan** — Electrical Engineering | Computer Vision, Python Automation & Web Monitoring  
Portfolio: [edykurniawana.github.io](https://edykurniawana.github.io/) • LinkedIn: [edy-kurniawan-a-](https://www.linkedin.com/in/edy-kurniawan-a-/)
