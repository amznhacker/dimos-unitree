# Perception Configuration System

This document describes how to configure and validate perception components in DIMOS.

## Overview

The perception configuration system provides a centralized way to manage settings for:
- Object detectors
- Object trackers
- Perception streams
- Additional parameters

Configuration is handled through YAML files and validated through the `PerceptionConfigManager`.

## Configuration Structure

### Detector Configuration
```yaml
detector:
  model_type: str          # Required: "detic", "yolo"
  device: str              # Required: "cuda", "cpu"
  confidence_threshold: float  # Required: 0.0-1.0
  class_filter: List[str]  # Optional: List of classes to detect
  vocabulary: str          # Optional: "lvis", "objects365", "openimages", "coco"
  extra_params:           # Optional: Model-specific parameters
    use_fp16: bool
    batch_size: int
```

### Tracker Configuration
```yaml
tracker:
  max_age: int           # Required: Maximum frames to keep track
  min_hits: int         # Required: Minimum detections for track
  iou_threshold: float  # Required: 0.0-1.0
  extra_params:        # Optional: Tracker-specific parameters
    use_kalman_filter: bool
    motion_model: str
```

### Stream Configuration
```yaml
stream:
  camera_intrinsics: List[float]  # Required: [fx, fy, cx, cy]
  gt_depth_scale: float          # Required: Depth scaling factor
  min_depth: float              # Required: Minimum valid depth
  max_depth: float             # Required: Maximum valid depth
  extra_params:               # Optional: Stream-specific parameters
    enable_depth_filtering: bool
    depth_filter_threshold: float
```

## Validation Rules

The configuration system enforces the following validation rules:

1. Detector Configuration:
   - `model_type` must be one of the supported types
   - `confidence_threshold` must be between 0.0 and 1.0
   - `device` must be "cuda" or "cpu"

2. Tracker Configuration:
   - `max_age` must be positive
   - `min_hits` must be positive
   - `iou_threshold` must be between 0.0 and 1.0

3. Stream Configuration:
   - `camera_intrinsics` must have exactly 4 values
   - `min_depth` must be positive
   - `max_depth` must be greater than `min_depth`

## Usage Examples

### Loading Configuration
```python
from dimos.perception.config.perception_config import PerceptionConfigManager

# Load from file
config_manager = PerceptionConfigManager("config.yaml")

# Get current config
config = config_manager.get_config()

# Update config
new_config = {
    "detector": {
        "confidence_threshold": 0.7
    }
}
config_manager.update_config(new_config)
```

### Example Configurations

1. Default Configuration:
   - Uses Detic detector with LVIS vocabulary
   - Standard tracking parameters
   - Default camera intrinsics

2. Person Tracking Configuration:
   - Optimized for tracking people
   - Uses YOLO for faster detection
   - More lenient tracking parameters

3. High Performance Configuration:
   - Optimized for real-time processing
   - Uses lightweight models
   - Minimal processing overhead

See the `examples/` directory for complete configuration files.

## Best Practices

1. **Start with Example Configs**: Use the provided example configurations as starting points.

2. **Validate Changes**: Always validate configuration changes before deployment:
   ```python
   config_manager.validate_config()
   ```

3. **Document Custom Parameters**: When adding custom parameters, document them in the `extra_params` section.

4. **Version Control**: Keep configuration files in version control to track changes.

5. **Environment-Specific Configs**: Create separate configurations for different environments (development, production, etc.).

## Troubleshooting

Common configuration issues and solutions:

1. **Invalid Model Type**:
   - Check supported models in detector documentation
   - Verify model file paths if using custom models

2. **Performance Issues**:
   - Review high_performance_config.yaml for optimization settings
   - Adjust batch sizes and processing parameters

3. **Memory Errors**:
   - Check device memory limits
   - Reduce model size or batch size
   - Consider enabling FP16 inference

4. **Tracking Issues**:
   - Adjust `max_age` and `min_hits` based on frame rate
   - Fine-tune `iou_threshold` for your use case

## Contributing

When adding new configuration options:

1. Update the configuration interface
2. Add validation rules
3. Update documentation
4. Provide example configuration
5. Add tests for new parameters