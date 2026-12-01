# Ball Detector

C++ OpenCV-based system for detecting bingo balls and their numbers from video.

## Features

- **Ball Detection**: Uses Hough Circle Transform to detect circular balls
- **Settlement Detection**: Waits for balls to stop moving before scanning
- **Leftmost Ball Priority**: Detects the most outer left-side ball (as in real game)
- **Number Recognition**: Template matching to recognize numbers on balls
- **Tracking**: Maintains ball identity across frames
- **Visual Debugging**: Real-time display with annotations

## Requirements

- CMake 3.16+
- C++17 compiler (MSVC 2019+, GCC 7+, Clang 5+)
- OpenCV 4.5+

### Installing OpenCV on Windows

**Option 1: vcpkg (Recommended)**
```powershell
git clone https://github.com/microsoft/vcpkg
cd vcpkg
.\bootstrap-vcpkg.bat
.\vcpkg integrate install
.\vcpkg install opencv4:x64-windows
```

**Option 2: Prebuilt Binaries**
- Download from https://opencv.org/releases/
- Extract and set `OpenCV_DIR` environment variable to `<opencv_dir>/build`

## Building

```cmd
cd ball detector
build.bat
```

Or manually:
```cmd
mkdir build
cd build
cmake .. -G "Visual Studio 17 2022" -A x64
cmake --build . --config Release
```

## Usage

```cmd
# Run with default video
ball_detector.exe

# Run with custom video
ball_detector.exe "D:\path\to\video.mp4"
```

### Controls

| Key | Action |
|-----|--------|
| SPACE / P | Pause/Resume |
| S | Step frame (when paused) |
| R | Reset detector |
| V | Toggle preprocessed view |
| Q / ESC | Quit |

## Configuration

Adjust detection parameters in `src/main.cpp`:

```cpp
BallDetector::DetectionConfig config;
config.min_radius = 15;           // Minimum ball radius (pixels)
config.max_radius = 60;           // Maximum ball radius (pixels)
config.settle_frames_threshold = 8;  // Frames to wait before "settled"
config.max_movement_for_settle = 2.5f; // Max pixel movement for settled
config.left_scan_ratio = 0.35f;   // Left portion to scan (0.0-1.0)
config.number_confidence_threshold = 0.55f; // Min confidence for number
```

## Number Recognition

The system uses template matching. For better accuracy:

1. **Extract templates**: Crop number regions from your video frames
2. **Save as PNG**: Name them `1.png`, `2.png`, ..., `90.png`
3. **Place in folder**: e.g., `templates/`
4. **Load in code**:
   ```cpp
   recognizer.loadTemplates("templates");
   ```

## Output

- Real-time annotated video display
- Saved output video: `ball_detection_output.mp4`
- Console logs with detection stats

## Algorithm Overview

1. **Preprocessing**: CLAHE contrast enhancement + Gaussian blur
2. **Circle Detection**: Hough Circle Transform on preprocessed frame
3. **Tracking**: Match circles to previous frame by proximity
4. **Settlement**: Ball must stay stationary for N frames
5. **Leftmost Selection**: Among settled balls, pick minimum X coordinate
6. **Number Recognition**: Template matching on circular ROI
7. **Output**: Annotated frame with all detections

## Troubleshooting

**No balls detected:**
- Adjust `min_radius`/`max_radius` for your video resolution
- Check `param1`/`param2` in HoughCircles (edge detection thresholds)

**False positives:**
- Increase `settle_frames_threshold`
- Decrease `left_scan_ratio` to focus on left side only

**Numbers not recognized:**
- Lower `number_confidence_threshold`
- Provide custom templates for your specific font/style

## License

MIT