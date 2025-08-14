"""Real-time performance monitoring for perception pipeline."""

import time
import threading
from typing import Dict, Any, Optional
from collections import deque
import numpy as np
from dataclasses import dataclass
import psutil
import torch
import logging

from dimos.utils.logging_config import setup_logger

logger = setup_logger("dimos.perception.monitoring")

@dataclass
class PerformanceMetrics:
    """Container for performance metrics."""
    fps: float
    latency_ms: float
    memory_mb: float
    gpu_memory_mb: Optional[float]
    gpu_utilization: Optional[float]
    cpu_utilization: float
    detection_count: int
    timestamp: float

class PerformanceMonitor:
    """Real-time performance monitoring for perception components."""
    
    def __init__(self, 
                 window_size: int = 100,
                 log_interval: float = 1.0,
                 alert_thresholds: Optional[Dict[str, float]] = None):
        """Initialize performance monitor.
        
        Args:
            window_size: Number of samples to keep in rolling window
            log_interval: Interval in seconds between logging metrics
            alert_thresholds: Optional thresholds for performance alerts
        """
        self.window_size = window_size
        self.log_interval = log_interval
        self.alert_thresholds = alert_thresholds or {
            'min_fps': 15.0,
            'max_latency_ms': 100.0,
            'max_memory_gb': 4.0,
            'max_gpu_memory_gb': 4.0,
            'max_gpu_utilization': 95.0,
            'max_cpu_utilization': 80.0
        }
        
        # Initialize metric buffers
        self.frame_times = deque(maxlen=window_size)
        self.latencies = deque(maxlen=window_size)
        self.memory_usage = deque(maxlen=window_size)
        self.gpu_memory = deque(maxlen=window_size)
        self.gpu_util = deque(maxlen=window_size)
        self.cpu_util = deque(maxlen=window_size)
        self.detection_counts = deque(maxlen=window_size)
        
        # Threading
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._monitor_thread = None
        
        # Last logged time
        self.last_log_time = time.time()
        
    def start(self):
        """Start monitoring thread."""
        if self._monitor_thread is not None:
            return
            
        self._stop_event.clear()
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True
        )
        self._monitor_thread.start()
        logger.info("Performance monitoring started")
        
    def stop(self):
        """Stop monitoring thread."""
        if self._monitor_thread is None:
            return
            
        self._stop_event.set()
        self._monitor_thread.join()
        self._monitor_thread = None
        logger.info("Performance monitoring stopped")
        
    def update_metrics(self, frame_time: float, detection_count: int):
        """Update metrics with new frame data.
        
        Args:
            frame_time: Processing time for frame in seconds
            detection_count: Number of detections in frame
        """
        with self._lock:
            now = time.time()
            
            # Update metrics
            self.frame_times.append(frame_time)
            self.latencies.append(frame_time * 1000)  # Convert to ms
            self.detection_counts.append(detection_count)
            
            # Get system metrics
            process = psutil.Process()
            self.memory_usage.append(process.memory_info().rss / 1024 / 1024)  # MB
            self.cpu_util.append(process.cpu_percent())
            
            # Get GPU metrics if available
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024  # MB
                self.gpu_memory.append(gpu_memory)
                
                # Get GPU utilization (requires nvidia-smi)
                try:
                    gpu_util = torch.cuda.utilization()
                    self.gpu_util.append(gpu_util)
                except:
                    self.gpu_util.append(None)
            else:
                self.gpu_memory.append(None)
                self.gpu_util.append(None)
                
            # Log metrics at interval
            if now - self.last_log_time >= self.log_interval:
                self._log_metrics()
                self.last_log_time = now
                
    def get_current_metrics(self) -> PerformanceMetrics:
        """Get current performance metrics.
        
        Returns:
            PerformanceMetrics object with current values
        """
        with self._lock:
            if not self.frame_times:
                return None
                
            # Calculate FPS from frame times
            fps = 1.0 / np.mean(self.frame_times)
            
            # Get latest metrics
            return PerformanceMetrics(
                fps=fps,
                latency_ms=np.mean(self.latencies),
                memory_mb=np.mean(self.memory_usage),
                gpu_memory_mb=np.mean(self.gpu_memory) if self.gpu_memory[0] is not None else None,
                gpu_utilization=np.mean(self.gpu_util) if self.gpu_util[0] is not None else None,
                cpu_utilization=np.mean(self.cpu_util),
                detection_count=int(np.mean(self.detection_counts)),
                timestamp=time.time()
            )
            
    def _monitor_loop(self):
        """Background monitoring thread."""
        while not self._stop_event.is_set():
            metrics = self.get_current_metrics()
            if metrics is not None:
                self._check_alerts(metrics)
            time.sleep(0.1)  # Sleep to prevent CPU thrashing
            
    def _check_alerts(self, metrics: PerformanceMetrics):
        """Check metrics against alert thresholds.
        
        Args:
            metrics: Current performance metrics
        """
        alerts = []
        
        # Check FPS
        if metrics.fps < self.alert_thresholds['min_fps']:
            alerts.append(
                f"Low FPS: {metrics.fps:.1f} (threshold: {self.alert_thresholds['min_fps']})"
            )
            
        # Check latency
        if metrics.latency_ms > self.alert_thresholds['max_latency_ms']:
            alerts.append(
                f"High latency: {metrics.latency_ms:.1f}ms "
                f"(threshold: {self.alert_thresholds['max_latency_ms']}ms)"
            )
            
        # Check memory
        memory_gb = metrics.memory_mb / 1024
        if memory_gb > self.alert_thresholds['max_memory_gb']:
            alerts.append(
                f"High memory usage: {memory_gb:.1f}GB "
                f"(threshold: {self.alert_thresholds['max_memory_gb']}GB)"
            )
            
        # Check GPU metrics
        if metrics.gpu_memory_mb is not None:
            gpu_memory_gb = metrics.gpu_memory_mb / 1024
            if gpu_memory_gb > self.alert_thresholds['max_gpu_memory_gb']:
                alerts.append(
                    f"High GPU memory usage: {gpu_memory_gb:.1f}GB "
                    f"(threshold: {self.alert_thresholds['max_gpu_memory_gb']}GB)"
                )
                
        if metrics.gpu_utilization is not None:
            if metrics.gpu_utilization > self.alert_thresholds['max_gpu_utilization']:
                alerts.append(
                    f"High GPU utilization: {metrics.gpu_utilization:.1f}% "
                    f"(threshold: {self.alert_thresholds['max_gpu_utilization']}%)"
                )
                
        # Check CPU utilization
        if metrics.cpu_utilization > self.alert_thresholds['max_cpu_utilization']:
            alerts.append(
                f"High CPU utilization: {metrics.cpu_utilization:.1f}% "
                f"(threshold: {self.alert_thresholds['max_cpu_utilization']}%)"
            )
            
        # Log alerts
        if alerts:
            alert_msg = "Performance alerts:\n" + "\n".join(f"  - {alert}" for alert in alerts)
            logger.warning(alert_msg)
            
    def _log_metrics(self):
        """Log current performance metrics."""
        metrics = self.get_current_metrics()
        if metrics is None:
            return
            
        log_msg = (
            f"Performance metrics:\n"
            f"  FPS: {metrics.fps:.1f}\n"
            f"  Latency: {metrics.latency_ms:.1f}ms\n"
            f"  Memory: {metrics.memory_mb:.0f}MB\n"
            f"  CPU: {metrics.cpu_utilization:.1f}%\n"
        )
        
        if metrics.gpu_memory_mb is not None:
            log_msg += f"  GPU Memory: {metrics.gpu_memory_mb:.0f}MB\n"
        if metrics.gpu_utilization is not None:
            log_msg += f"  GPU Utilization: {metrics.gpu_utilization:.1f}%\n"
            
        log_msg += f"  Detections: {metrics.detection_count}"
        
        logger.info(log_msg)