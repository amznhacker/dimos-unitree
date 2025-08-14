# DIMOS Perception System

This document provides an overview of the DIMOS perception system architecture, components, and usage.

## System Overview

The perception system is built around these core components:
- Object detection and tracking
- Spatial perception and mapping
- Configuration management
- Performance monitoring and visualization

### Architecture

```
perception/
├── core/              # Core interfaces and base classes
│   ├── interfaces/    # Abstract interfaces
│   └── base/         # Base implementations
├── detection2d/       # 2D object detection
├── streams/          # Perception data streams
├── config/           # Configuration management
└── visualization/    # Visualization tools
```

## Components

### 1. Object Detection

The system supports multiple detection backends:
- Detic (open-vocabulary detection)
- YOLO (fast, lightweight detection)
- Custom detector implementations

Example usage:
```python
from dimos.perception.detection2d.detic_detector import DeticDetector

detector = DeticDetector(
    device="cuda",
    confidence_threshold=0.5,
    vocabulary=["person", "car"]
)
detections = detector.detect(frame)
```

### 2. Object Tracking

Built-in tracking capabilities:
- Multi-object tracking
- Track ID management
- Motion prediction
- Track persistence

Example usage:
```python
from dimos.perception.streams.detection_stream import ObjectDetectionStream

stream = ObjectDetectionStream(
    detector=detector,
    camera_intrinsics=[500.0, 500.0, 320.0, 240.0]
)
result = stream.process_frame(frame)
```

### 3. Configuration System

Flexible configuration management:
- YAML-based configuration
- Runtime configuration updates
- Configuration validation
- Multiple configuration profiles

Example configuration:
```yaml
detector:
  model_type: "detic"
  device: "cuda"
  confidence_threshold: 0.5
  vocabulary: "lvis"

stream:
  camera_intrinsics: [500.0, 500.0, 320.0, 240.0]
  gt_depth_scale: 1000.0
```

### 4. Visualization Tools

Comprehensive visualization capabilities:
- 2D/3D detection visualization
- Performance metrics overlay
- Real-time performance plots
- Video recording and playback

Example usage:
```python
from examples.visualize_perception import PerceptionVisualizer

visualizer = PerceptionVisualizer()
viz_frame = visualizer.draw_detections(frame, detections)
visualizer.plot_performance_history()
```

## Integration Examples

### Basic Pipeline
```python
from examples.perception_pipeline import setup_perception_pipeline

# Set up pipeline
pipeline = setup_perception_pipeline("config.yaml")

# Process frames
while True:
    frame = camera.read()
    result = pipeline['stream'].process_frame({
        'frame': frame
    })
    
    # Access results
    detections_2d = result['detections_2d']
    detections_3d = result['detections_3d']
```

### Performance Benchmarking
```python
from examples.benchmark_perception import PerceptionBenchmark

# Define configurations to test
configs = {
    'default': 'default_config.yaml',
    'high_performance': 'high_performance_config.yaml'
}

# Run benchmarks
benchmark = PerceptionBenchmark(configs)
benchmark.run_benchmark('test_video.mp4')
benchmark.print_results()
```

## Performance Optimization

See [Perception Optimization Guide](./perception_optimization.md) for detailed optimization strategies.

Key considerations:
1. Hardware utilization
2. Model optimization
3. Pipeline configuration
4. Memory management

## Testing

The perception system includes:
1. Unit tests for components
2. Integration tests for pipelines
3. Performance regression tests
4. Visualization tests

Run tests:
```bash
# Run all perception tests
python -m pytest tests/perception

# Run specific test suite
python -m pytest tests/perception/test_detic_detector.py
```

## Common Use Cases

### Person Tracking
```python
# Use person tracking configuration
pipeline = setup_perception_pipeline(
    'perception/config/examples/person_tracking_config.yaml'
)

# Process frames with visualization
visualizer = PerceptionVisualizer()
while True:
    result = pipeline['stream'].process_frame(frame)
    viz_frame = visualizer.draw_3d_detections(
        frame,
        result['detections_3d']
    )
```

### High-Performance Detection
```python
# Use optimized configuration
pipeline = setup_perception_pipeline(
    'perception/config/examples/high_performance_config.yaml'
)

# Enable performance monitoring
visualizer = PerceptionVisualizer()
while True:
    start_time = time.perf_counter()
    result = pipeline['stream'].process_frame(frame)
    frame_time = time.perf_counter() - start_time
    
    visualizer.update_performance_metrics(
        frame_time,
        len(result['detections_2d'])
    )
```

## Troubleshooting

Common issues and solutions:

1. Low FPS
   - Check GPU utilization
   - Reduce model complexity
   - Enable performance optimizations

2. Poor Detection Quality
   - Adjust confidence threshold
   - Check input image quality
   - Validate camera calibration

3. Memory Issues
   - Monitor memory usage
   - Reduce batch size
   - Enable memory optimizations

## Contributing

When adding new features:
1. Follow interface definitions
2. Add comprehensive tests
3. Update documentation
4. Benchmark performance impact

## Future Development

Planned improvements:
1. Additional detection backends
2. 3D object detection
3. Multi-camera fusion
4. Advanced tracking algorithms