"""Unit tests for the performance monitoring system."""

import pytest
import time
import numpy as np
from unittest.mock import Mock, patch
from threading import Event

from dimos.perception.monitoring.performance_monitor import (
    PerformanceMonitor,
    PerformanceMetrics
)

@pytest.fixture
def monitor():
    """Create a performance monitor instance for testing."""
    return PerformanceMonitor(
        window_size=10,
        log_interval=0.1,
        alert_thresholds={
            'min_fps': 20.0,
            'max_latency_ms': 50.0,
            'max_memory_gb': 2.0,
            'max_gpu_memory_gb': 2.0,
            'max_gpu_utilization': 90.0,
            'max_cpu_utilization': 70.0
        }
    )

@pytest.fixture
def mock_process():
    """Create a mock psutil Process."""
    mock = Mock()
    mock.memory_info.return_value.rss = 1024 * 1024 * 1024  # 1 GB
    mock.cpu_percent.return_value = 50.0
    return mock

def test_monitor_initialization(monitor):
    """Test monitor initialization with custom parameters."""
    assert monitor.window_size == 10
    assert monitor.log_interval == 0.1
    assert monitor.alert_thresholds['min_fps'] == 20.0
    assert len(monitor.frame_times) == 0
    assert monitor._monitor_thread is None

def test_monitor_start_stop(monitor):
    """Test starting and stopping the monitoring thread."""
    monitor.start()
    assert monitor._monitor_thread is not None
    assert monitor._monitor_thread.is_alive()
    
    monitor.stop()
    assert not monitor._monitor_thread.is_alive()
    assert monitor._monitor_thread is None

@patch('psutil.Process')
@patch('torch.cuda.is_available')
def test_update_metrics_no_gpu(mock_cuda_available, mock_process_class, monitor, mock_process):
    """Test updating metrics without GPU."""
    mock_cuda_available.return_value = False
    mock_process_class.return_value = mock_process
    
    monitor.update_metrics(0.05, 5)  # 50ms frame time, 5 detections
    
    metrics = monitor.get_current_metrics()
    assert metrics is not None
    assert abs(metrics.fps - 20.0) < 0.1  # ~20 FPS from 50ms frame time
    assert abs(metrics.latency_ms - 50.0) < 0.1
    assert metrics.memory_mb == 1024  # 1 GB in MB
    assert metrics.gpu_memory_mb is None
    assert metrics.gpu_utilization is None
    assert metrics.cpu_utilization == 50.0
    assert metrics.detection_count == 5

@patch('psutil.Process')
@patch('torch.cuda.is_available')
@patch('torch.cuda.memory_allocated')
@patch('torch.cuda.utilization')
def test_update_metrics_with_gpu(mock_gpu_util, mock_gpu_mem, mock_cuda_available, 
                               mock_process_class, monitor, mock_process):
    """Test updating metrics with GPU."""
    mock_cuda_available.return_value = True
    mock_process_class.return_value = mock_process
    mock_gpu_mem.return_value = 1024 * 1024 * 1024  # 1 GB
    mock_gpu_util.return_value = 60.0
    
    monitor.update_metrics(0.05, 5)
    
    metrics = monitor.get_current_metrics()
    assert metrics is not None
    assert metrics.gpu_memory_mb == 1024  # 1 GB in MB
    assert metrics.gpu_utilization == 60.0

def test_alert_thresholds(monitor):
    """Test alert threshold checking."""
    with patch('psutil.Process') as mock_process_class:
        mock_proc = Mock()
        mock_proc.memory_info.return_value.rss = 3 * 1024 * 1024 * 1024  # 3 GB
        mock_proc.cpu_percent.return_value = 80.0
        mock_process_class.return_value = mock_proc
        
        with patch('logging.Logger.warning') as mock_warning:
            monitor.update_metrics(0.1, 5)  # 10 FPS (below threshold)
            metrics = monitor.get_current_metrics()
            monitor._check_alerts(metrics)
            
            # Should have warnings for FPS, memory, and CPU
            assert mock_warning.call_count >= 3

def test_metrics_window(monitor):
    """Test rolling window behavior of metrics."""
    with patch('psutil.Process') as mock_process_class:
        mock_proc = Mock()
        mock_proc.memory_info.return_value.rss = 1024 * 1024 * 1024
        mock_proc.cpu_percent.return_value = 50.0
        mock_process_class.return_value = mock_proc
        
        # Fill window with metrics
        for _ in range(15):  # More than window size
            monitor.update_metrics(0.05, 5)
            
        assert len(monitor.frame_times) == 10  # Should be limited to window size
        assert len(monitor.detection_counts) == 10

def test_empty_metrics(monitor):
    """Test getting metrics when no data is available."""
    metrics = monitor.get_current_metrics()
    assert metrics is None

@patch('psutil.Process')
def test_logging_interval(mock_process_class, monitor, mock_process):
    """Test that metrics are logged at the specified interval."""
    mock_process_class.return_value = mock_process
    
    with patch('logging.Logger.info') as mock_info:
        # First update should log
        monitor.update_metrics(0.05, 5)
        assert mock_info.call_count == 1
        
        # Update within interval should not log
        monitor.update_metrics(0.05, 5)
        assert mock_info.call_count == 1
        
        # Wait for interval and update should log again
        time.sleep(0.15)  # Longer than log_interval
        monitor.update_metrics(0.05, 5)
        assert mock_info.call_count == 2

def test_monitor_thread_safety(monitor):
    """Test thread safety of metric updates."""
    with patch('psutil.Process') as mock_process_class:
        mock_proc = Mock()
        mock_proc.memory_info.return_value.rss = 1024 * 1024 * 1024
        mock_proc.cpu_percent.return_value = 50.0
        mock_process_class.return_value = mock_proc
        
        monitor.start()
        
        # Rapid concurrent updates shouldn't cause issues
        for _ in range(100):
            monitor.update_metrics(0.05, 5)
            
        monitor.stop()
        
        # Verify metrics are still valid
        metrics = monitor.get_current_metrics()
        assert metrics is not None
        assert isinstance(metrics.fps, float)
        assert isinstance(metrics.latency_ms, float)