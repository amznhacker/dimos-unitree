# Perception Pipeline Optimization Guide

This guide provides strategies and best practices for optimizing the performance of DIMOS perception pipelines.

## Performance Considerations

### Hardware Selection
- Use CUDA-capable GPUs for neural network inference
- Consider using multiple GPUs for parallel processing
- Ensure adequate CPU cores for non-GPU tasks
- Use fast storage (SSD) for model loading and data streaming

### Model Optimization
1. **Model Selection**
   - Use lightweight models for real-time applications
   - Consider model quantization (FP16, INT8)
   - Use TensorRT optimization where possible

2. **Batch Processing**
   - Adjust batch size based on available memory
   - Balance latency vs throughput requirements
   - Consider frame skipping for high-FPS streams

3. **Model Pruning**
   - Remove unused classes from detection models
   - Optimize model architecture for specific use cases
   - Use distillation for smaller, faster models

### Pipeline Optimization

1. **Memory Management**
   ```python
   # Use memory pinning for faster GPU transfers
   stream_config = {
       "pin_memory": True,
       "non_blocking": True
   }
   ```

2. **Multi-threading**
   ```python
   # Configure thread pool size based on CPU cores
   stream_config = {
       "num_workers": 4,
       "thread_pool_size": 2
   }
   ```

3. **CUDA Optimization**
   ```python
   # Enable CUDA graphs for static networks
   detector_config = {
       "enable_cuda_graphs": True,
       "cuda_stream_pool_size": 2
   }
   ```

## Configuration Examples

### High-Performance Configuration
```yaml
detector:
  model_type: "yolo"
  device: "cuda"
  confidence_threshold: 0.4
  extra_params:
    model_size: "yolov5s"
    use_fp16: true
    enable_tensorrt: true
    workspace_size: 4096

stream:
  downscale_factor: 2
  skip_frames: 1
  enable_async_processing: true
```

### Balanced Configuration
```yaml
detector:
  model_type: "detic"
  device: "cuda"
  confidence_threshold: 0.5
  extra_params:
    use_fp16: true
    batch_size: 1

stream:
  enable_temporal_filtering: true
  enable_cuda_streams: true
  thread_pool_size: 2
```

## Performance Monitoring

1. **Metrics to Track**
   - FPS (frames per second)
   - Latency (ms per frame)
   - GPU memory usage
   - CPU utilization
   - Detection accuracy

2. **Using the Benchmark Tool**
   ```bash
   # Run benchmarks with different configs
   python examples/benchmark_perception.py --video test.mp4 --frames 1000
   ```

3. **Profiling**
   ```python
   # Enable profiling in configuration
   config = {
     "extra_params": {
       "profiling_enabled": true,
       "log_fps": true,
       "log_latency": true
     }
   }
   ```

## Common Bottlenecks

1. **GPU Memory Transfer**
   - Use pinned memory
   - Minimize host-device transfers
   - Use asynchronous data loading

2. **CPU Processing**
   - Optimize pre/post-processing
   - Use vectorized operations
   - Enable multi-threading

3. **I/O Operations**
   - Use buffered streaming
   - Implement frame skipping
   - Consider memory-mapped files

## Best Practices

1. **Configuration**
   - Start with example configurations
   - Benchmark different settings
   - Document performance characteristics

2. **Resource Management**
   - Monitor memory usage
   - Implement proper cleanup
   - Use resource pools

3. **Testing**
   - Profile before optimizing
   - Test with realistic data
   - Validate accuracy impact

## Example Optimizations

### Frame Processing
```python
def optimize_frame_processing(frame, config):
    # Resize for faster processing
    if config.get("downscale_factor", 1) > 1:
        frame = cv2.resize(frame, None, 
                          fx=1/config["downscale_factor"],
                          fy=1/config["downscale_factor"])
    
    # Convert to float32 for GPU
    frame = frame.astype(np.float32)
    
    # Normalize in place
    frame /= 255.0
    
    return frame
```

### Batch Processing
```python
def process_batch(frames, detector, batch_size=4):
    results = []
    for i in range(0, len(frames), batch_size):
        batch = frames[i:i+batch_size]
        batch_results = detector.process_batch(batch)
        results.extend(batch_results)
    return results
```

## Troubleshooting

1. **Low FPS**
   - Check GPU utilization
   - Monitor memory transfers
   - Profile processing steps

2. **High Latency**
   - Reduce batch size
   - Optimize pre-processing
   - Check thread contention

3. **Memory Issues**
   - Monitor memory growth
   - Implement periodic cleanup
   - Check for memory leaks

## Further Reading

1. [NVIDIA Deep Learning Performance Guide](https://docs.nvidia.com/deeplearning/performance/)
2. [PyTorch Performance Tuning Guide](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
3. [DIMOS Configuration Documentation](./perception_config.md)