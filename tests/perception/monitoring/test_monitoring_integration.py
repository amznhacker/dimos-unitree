"""Integration tests for the performance monitoring system."""

import pytest
import time
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch

from dimos.perception.monitoring import PerformanceMonitor
from dimos.perception.monitoring.alerts import AlertManager
from dimos.perception.detection2d import DeticDetector
from dimos.perception.streams import DetectionStream

class SlowDetector(DeticDetector):
    """Mock detector that simulates slow processing."""
    def detect(self, image):
        time.sleep(0.1)  # Simulate slow processing
        return super().detect(image)

@pytest.fixture
def test_image():
    """Create a test image."""
    return np.zeros((480, 640, 3), dtype=np.uint8)

@pytest.fixture
def monitor_config(tmp_path):
    """Create test monitoring configuration."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    
    alerts_config = config_dir / "alerts_config.yaml"
    alerts_config.write_text("""
settings:
  enabled: true
  log_level: WARNING
  notification_cooldown: 1

thresholds:
  performance:
    min_fps: 8.0
    max_latency_ms: 150.0
    
handlers:
  logging:
    enabled: true
    format: "[{severity}] {message}"
  metrics_db:
    enabled: true
    connection: "sqlite:///:memory:"

rules:
  - name: "Performance Warning"
    description: "Performance below threshold"
    conditions:
      - metric: fps
        operator: "<"
        value: 8.0
      - metric: latency_ms
        operator: ">"
        value: 150.0
    severity: warning
    handlers: ["logging"]
    """)
    
    return str(alerts_config)

@pytest.fixture
def monitored_pipeline(monitor_config):
    """Create a monitored perception pipeline."""
    class MonitoredPipeline:
        def __init__(self):
            self.detector = SlowDetector()
            self.monitor = PerformanceMonitor(window_size=10)
            self.alert_manager = AlertManager(monitor_config)
            
        def start(self):
            self.monitor.start()
            
        def stop(self):
            self.monitor.stop()
            
        def process_frame(self, frame):
            start_time = time.time()
            detections = self.detector.detect(frame)
            frame_time = time.time() - start_time
            
            # Update metrics
            self.monitor.update_metrics(frame_time, len(detections))
            
            # Check alerts
            metrics = self.monitor.get_current_metrics()
            if metrics:
                self.alert_manager.check_alerts(metrics.__dict__)
                
            return detections
    
    pipeline = MonitoredPipeline()
    pipeline.start()
    yield pipeline
    pipeline.stop()

def test_performance_monitoring_integration(monitored_pipeline, test_image):
    """Test monitoring integration with perception pipeline."""
    with patch('logging.Logger.warning') as mock_warning:
        # Process frames - should trigger performance warning
        for _ in range(5):
            monitored_pipeline.process_frame(test_image)
            
        # Verify alerts were triggered
        assert mock_warning.called
        
        # Get metrics
        metrics = monitored_pipeline.monitor.get_current_metrics()
        assert metrics is not None
        assert metrics.fps < 10.0  # Due to SlowDetector
        assert metrics.latency_ms > 100.0

def test_alert_manager_integration(monitored_pipeline, test_image):
    """Test alert manager integration."""
    # Process enough frames to get stable metrics
    for _ in range(3):
        monitored_pipeline.process_frame(test_image)
    
    metrics = monitored_pipeline.monitor.get_current_metrics()
    
    # Check alert manager state
    assert len(monitored_pipeline.alert_manager.rules) > 0
    
    # Verify alerts are checked
    with patch('logging.Logger.warning') as mock_warning:
        monitored_pipeline.alert_manager.check_alerts(metrics.__dict__)
        assert mock_warning.called

def test_metrics_collection(monitored_pipeline, test_image):
    """Test metrics collection over time."""
    metrics_history = []
    
    # Collect metrics over multiple frames
    for _ in range(5):
        monitored_pipeline.process_frame(test_image)
        metrics = monitored_pipeline.monitor.get_current_metrics()
        if metrics:
            metrics_history.append(metrics)
            
    assert len(metrics_history) > 0
    
    # Check metrics consistency
    for metrics in metrics_history:
        assert hasattr(metrics, 'fps')
        assert hasattr(metrics, 'latency_ms')
        assert hasattr(metrics, 'memory_mb')
        assert metrics.fps > 0
        assert metrics.latency_ms > 0

def test_alert_cooldown(monitored_pipeline, test_image):
    """Test alert cooldown functionality."""
    with patch('logging.Logger.warning') as mock_warning:
        # First batch of frames - should trigger alert
        for _ in range(3):
            monitored_pipeline.process_frame(test_image)
        assert mock_warning.call_count > 0
        
        # Reset mock
        mock_warning.reset_mock()
        
        # Immediate second batch - should not trigger (cooldown)
        for _ in range(3):
            monitored_pipeline.process_frame(test_image)
        assert mock_warning.call_count == 0
        
        # Wait for cooldown
        time.sleep(1.1)  # Just over cooldown period
        
        # Third batch - should trigger again
        for _ in range(3):
            monitored_pipeline.process_frame(test_image)
        assert mock_warning.call_count > 0

def test_gpu_metrics_handling(monitored_pipeline, test_image):
    """Test handling of GPU metrics when available."""
    with patch('torch.cuda.is_available', return_value=True), \
         patch('torch.cuda.memory_allocated', return_value=1024*1024*1024), \
         patch('torch.cuda.utilization', return_value=80.0):
        
        monitored_pipeline.process_frame(test_image)
        metrics = monitored_pipeline.monitor.get_current_metrics()
        
        assert metrics.gpu_memory_mb is not None
        assert metrics.gpu_utilization is not None
        assert metrics.gpu_memory_mb > 0
        assert 0 <= metrics.gpu_utilization <= 100

def test_error_handling(monitored_pipeline):
    """Test error handling in monitoring system."""
    # Test with invalid metrics
    with pytest.raises(KeyError):
        monitored_pipeline.alert_manager.check_alerts({"invalid_metric": 0})
    
    # Test with None metrics
    monitored_pipeline.alert_manager.check_alerts({})  # Should not raise
    
    # Test with invalid alert handler
    rule = monitored_pipeline.alert_manager.rules[0]
    rule.handlers.append("nonexistent_handler")
    metrics = {"fps": 5.0, "latency_ms": 200.0}
    monitored_pipeline.alert_manager.check_alerts(metrics)  # Should not raise

def test_pipeline_shutdown(monitored_pipeline, test_image):
    """Test clean shutdown of monitored pipeline."""
    # Process some frames
    for _ in range(3):
        monitored_pipeline.process_frame(test_image)
    
    # Stop monitoring
    monitored_pipeline.stop()
    
    # Verify monitoring thread is stopped
    assert monitored_pipeline.monitor._monitor_thread is None
    
    # Verify can still get final metrics
    final_metrics = monitored_pipeline.monitor.get_current_metrics()
    assert final_metrics is not None