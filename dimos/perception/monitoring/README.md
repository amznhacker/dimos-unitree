# Performance Monitoring System

The DIMOS Performance Monitoring System provides real-time monitoring and alerting for perception pipeline components. It tracks key metrics including FPS, latency, resource utilization, and detection counts to ensure optimal performance.

## Features

- Real-time performance metrics tracking
- Configurable alert thresholds
- GPU and CPU resource monitoring
- Rolling window statistics
- Thread-safe metric updates
- Automated performance reporting
- Configurable logging intervals

## Usage

### Basic Usage

```python
from dimos.perception.monitoring import PerformanceMonitor

# Create monitor instance
monitor = PerformanceMonitor(
    window_size=100,  # Keep last 100 samples
    log_interval=1.0  # Log every second
)

# Start monitoring
monitor.start()

# Update metrics in your perception pipeline
def process_frame(frame):
    start_time = time.time()
    detections = detector.detect(frame)
    frame_time = time.time() - start_time
    
    # Update monitor with frame processing time and detection count
    monitor.update_metrics(
        frame_time=frame_time,
        detection_count=len(detections)
    )
    
    return detections

# Stop monitoring when done
monitor.stop()
```

### Custom Alert Thresholds

```python
# Configure custom alert thresholds
monitor = PerformanceMonitor(
    alert_thresholds={
        'min_fps': 15.0,              # Minimum acceptable FPS
        'max_latency_ms': 100.0,      # Maximum acceptable latency
        'max_memory_gb': 4.0,         # Maximum memory usage
        'max_gpu_memory_gb': 4.0,     # Maximum GPU memory usage
        'max_gpu_utilization': 95.0,  # Maximum GPU utilization
        'max_cpu_utilization': 80.0   # Maximum CPU utilization
    }
)
```

## Metrics

The system tracks the following metrics:

| Metric | Description | Unit |
|--------|-------------|------|
| FPS | Frames processed per second | frames/sec |
| Latency | Frame processing time | milliseconds |
| Memory Usage | Process memory consumption | MB |
| GPU Memory | GPU memory consumption (if available) | MB |
| GPU Utilization | GPU utilization percentage (if available) | % |
| CPU Utilization | CPU utilization percentage | % |
| Detection Count | Number of detections per frame | count |

## Alert Configuration

Alerts are triggered when metrics exceed configured thresholds. The system supports:

- Low FPS alerts
- High latency alerts
- Memory usage alerts (CPU and GPU)
- Resource utilization alerts (CPU and GPU)

### Default Thresholds

```python
DEFAULT_THRESHOLDS = {
    'min_fps': 15.0,
    'max_latency_ms': 100.0,
    'max_memory_gb': 4.0,
    'max_gpu_memory_gb': 4.0,
    'max_gpu_utilization': 95.0,
    'max_cpu_utilization': 80.0
}
```

### Alert Handling

When a metric exceeds its threshold:
1. A warning is logged with details about the violation
2. The alert is included in performance reports
3. The system continues monitoring for threshold violations

## Best Practices

1. **Window Size**: Choose based on your requirements
   - Larger windows (e.g., 100-1000) provide smoother metrics but use more memory
   - Smaller windows (e.g., 10-50) provide more immediate feedback

2. **Log Interval**: Balance between visibility and log volume
   - 1.0 second is good for development
   - 5-10 seconds may be better for production

3. **Alert Thresholds**: Set based on your application's requirements
   - Consider hardware capabilities
   - Account for expected workload
   - Add margin for safety

4. **Resource Monitoring**: Enable GPU monitoring when using GPU acceleration
   - Helps identify resource bottlenecks
   - Enables proactive resource management

## Integration Examples

### With Detection Pipeline

```python
class DetectionPipeline:
    def __init__(self):
        self.monitor = PerformanceMonitor()
        self.detector = ObjectDetector()
        
    def start(self):
        self.monitor.start()
        
    def process_frame(self, frame):
        start_time = time.time()
        
        # Process frame
        detections = self.detector.detect(frame)
        
        # Update metrics
        self.monitor.update_metrics(
            frame_time=time.time() - start_time,
            detection_count=len(detections)
        )
        
        return detections
        
    def stop(self):
        self.monitor.stop()
```

### With Performance Testing

```python
def benchmark_detector(detector, test_frames):
    monitor = PerformanceMonitor(window_size=len(test_frames))
    monitor.start()
    
    for frame in test_frames:
        start_time = time.time()
        detections = detector.detect(frame)
        frame_time = time.time() - start_time
        
        monitor.update_metrics(frame_time, len(detections))
    
    metrics = monitor.get_current_metrics()
    monitor.stop()
    
    return metrics
```

## Thread Safety

The monitoring system is thread-safe and can be used in multi-threaded environments:

- Metric updates are protected by locks
- The monitoring thread is independent of metric updates
- Starting/stopping the monitor is thread-safe

## Error Handling

The system handles various error conditions:

- GPU metric collection failures (when GPU is unavailable)
- Invalid metric values
- Thread interruption
- Resource allocation failures

## Performance Impact

The monitoring system is designed to have minimal impact:

- Lightweight metric collection
- Efficient rolling window implementation
- Configurable logging frequency
- Background thread for monitoring

## Contributing

When extending the monitoring system:

1. Add new metrics to the PerformanceMetrics dataclass
2. Update the metric collection in update_metrics()
3. Add appropriate alert thresholds
4. Update the tests to cover new functionality
5. Document the changes in this README