# YOLO Vehicle and Pedestrian Tracking System

A computer vision system for real-time detection, tracking, and counting of pedestrians, motorcycles, and cars using YOLO11 and ByteTrack.

## Features

### Detection and Tracking
- Multi-class object detection (persons, motorcycles, cars)
- Persistent tracking with unique IDs across frames
- Duplicate detection suppression using IoU-based filtering
- TTL-based object lifecycle management

### Rider Detection
- Automatic classification of pedestrians as walkers or riders
- Configurable rider zones for spatial detection
- Person-above-motorcycle overlap analysis
- Spatial grid-based duplicate prevention

### Line Crossing Analytics
- Bidirectional counting (in/out) for multiple counting lines
- Separate counts for walkers, riders, motorcycles, and cars
- Bottom-center point tracking for accurate crossing detection
- Directional crossing validation

### Visual Output
- Real-time bounding box annotations with IDs and confidence scores
- Color-coded visualization (walkers: blue, riders: green, motorcycles: orange, cars: orange)
- Configurable rider zones overlay
- Live count display on video frames

## System Requirements

### Hardware
- NVIDIA GPU recommended for real-time processing
- Minimum 8GB RAM
- Storage space for input videos and outputs

### Software
- Python 3.8+
- CUDA-compatible GPU drivers (for GPU acceleration)
- OpenCV 4.x
- Ultralytics YOLO

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd <project-directory>

# Install dependencies
pip install ultralytics opencv-python numpy

# Download YOLO models
# Place yolo11n.pt or yolo11x.pt in models/ directory
```

## Configuration

All settings are managed through `config.json`:

### Video Settings
```json
"video": {
  "input_path": "input.mp4",
  "output_fps": 30,
  "standard_width": 960,
  "standard_height": 960
}
```

### Model Parameters
```json
"model": {
  "path": "models/yolo11x.pt",
  "conf_threshold": 0.2,
  "iou_threshold": 0.7,
  "tracker": "bytetrack.yaml",
  "max_detections": 50
}
```

### Tracking Configuration
- `max_missing_frames`: Frames before object ID expires (default: 60)
- `person_iou_overlap_threshold`: Threshold for person duplicate detection (default: 0.5)
- `motorcycle_iou_overlap_threshold`: Threshold for motorcycle duplicate detection (default: 0.5)
- `duplicate_id_grace_period_frames`: Grace period for ID reassignment prevention (default: 120)
- `spatial_grid_size`: Grid cell size for spatial deduplication (default: 50)
- `spatial_distance_threshold`: Distance threshold for duplicate detection (default: 100)
- `spatial_time_window_frames`: Time window for spatial tracking (default: 30)

### Rider Detection
```json
"riding_detection": {
  "motorcycle_overlap_iou": 0.25,
  "rider_zones": [
    {
      "name": "entrance_area",
      "points": [[x1, y1], [x2, y2], ...],
      "enabled": true
    }
  ]
}
```

### Counting Lines
```json
"lines": [
  {
    "name": "Main Entrance",
    "start": [x1, y1],
    "end": [x2, y2],
    "in_direction": "down",
    "color": [0, 255, 255]
  }
]
```

**Direction options**: `down`, `up`, `left`, `right`

## Usage

### Basic Execution
```bash
python main.py
```

### During Execution
- Press `ESC` to stop processing and save output
- Video preview window shows real-time processing
- Counts are displayed on-screen and in terminal

### Output
- Processed video saved to `outputs/output<timestamp>.mp4`
- Terminal displays final crossing counts for all lines

## Algorithm Details

### Duplicate Suppression
1. **Same-frame deduplication**: Removes lower-confidence overlapping detections
2. **Cross-frame deduplication**: Prevents ID reassignment using IoU comparison with recent positions
3. **Spatial grid filtering**: Prevents multiple counts for same object using grid-based spatial tracking

### Rider Classification
1. Person detected in rider zone
2. Person positioned above motorcycle bounding box
3. Minimum 75% horizontal overlap with motorcycle top edge
4. Person overlaps significantly with existing rider

### Line Crossing Detection
1. Track bottom-center point of bounding box across frames
2. Detect line segment intersection between previous and current position
3. Determine crossing direction using cross product
4. Count only first crossing per object per line

### Object Lifecycle
- Objects tracked until `max_missing_frames` threshold
- Automatic cleanup of expired IDs and crossing history
- Recent position buffer maintained for duplicate detection

## Performance Optimization

### Model Selection
- `yolo11n.pt`: Fastest inference, lower accuracy
- `yolo11x.pt`: Higher accuracy, slower inference

### Processing Tips
- Reduce `standard_width` and `standard_height` for faster processing
- Increase `conf_threshold` to reduce false positives
- Adjust `max_detections` based on scene complexity
- Use GPU acceleration for real-time performance

## Troubleshooting

### High False Positives
- Increase `conf_threshold` in model settings
- Adjust `iou_threshold` for stricter tracking

### Missed Detections
- Lower `conf_threshold`
- Switch to larger model (yolo11x.pt)
- Verify input video quality

### Duplicate Counts
- Increase `spatial_time_window_frames`
- Decrease `spatial_distance_threshold`
- Adjust `person_iou_overlap_threshold`

### Incorrect Rider Detection
- Modify rider zone polygons
- Adjust `motorcycle_overlap_iou` threshold
- Review `check_person_above_bike` threshold

## Output Format

### Video Output
- Resolution: Configured `standard_width` x `standard_height`
- Codec: MP4V
- FPS: Configured `output_fps`
- Location: `outputs/output<timestamp>.mp4`

### Terminal Output
```
Line crossing counts:
  Main Entrance:
    Walkers  - In:  25, Out:  18
    Riders   - In:  12, Out:  15
    Motorcycles - In:  11, Out:  14
    Cars     - In:   8, Out:   9
```

## Technical Stack

- **Detection**: Ultralytics YOLO11
- **Tracking**: ByteTrack algorithm
- **Geometry**: Custom IoU, containment, and line intersection algorithms
- **Visualization**: OpenCV drawing functions
- **Configuration**: JSON-based parameter management

## Project Structure

```
.
├── config.json           # Configuration file
├── main.py              # Main processing script
├── models/              # YOLO model weights
│   ├── yolo11n.pt
│   └── yolo11x.pt
├── outputs/             # Processed video outputs
└── input.mp4           # Input video (configure path)
```

## License

This project uses the Ultralytics YOLO library, which is licensed under AGPL-3.0.

## Acknowledgments

- Ultralytics YOLO team for the detection framework
- ByteTrack for the tracking algorithm
- OpenCV community for computer vision tools
