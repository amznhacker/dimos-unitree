"""Base implementations for perception components.

This module provides base classes that implement common functionality
for perception components, reducing code duplication in concrete implementations.
"""

from typing import Dict, List, Optional, Any
import numpy as np
from threading import Lock
from reactivex import Observable, Subject
from reactivex import operators as ops

from dimos.core.interfaces.perception import (
    ObjectDetectorInterface,
    ObjectTrackerInterface,
    PerceptionStreamInterface,
    Detection2D,
    Detection3D
)

class BaseObjectDetector(ObjectDetectorInterface):
    """Base implementation for object detectors."""
    
    def __init__(self, 
                 confidence_threshold: float = 0.5,
                 class_filter: Optional[List[str]] = None):
        """Initialize base detector.
        
        Args:
            confidence_threshold: Minimum confidence for detections
            class_filter: Optional list of classes to detect
        """
        self.confidence_threshold = confidence_threshold
        self.class_filter = class_filter
        self._lock = Lock()
        
    def _filter_detections(self, detections: List[Detection2D]) -> List[Detection2D]:
        """Filter detections by confidence and class.
        
        Args:
            detections: List of detections to filter
            
        Returns:
            Filtered list of detections
        """
        filtered = []
        for det in detections:
            if det.confidence < self.confidence_threshold:
                continue
                
            if self.class_filter and det.class_name not in self.class_filter:
                continue
                
            filtered.append(det)
            
        return filtered

class BaseObjectTracker(ObjectTrackerInterface):
    """Base implementation for object trackers."""
    
    def __init__(self, max_age: int = 5, min_hits: int = 3):
        """Initialize base tracker.
        
        Args:
            max_age: Maximum frames to keep track without detection
            min_hits: Minimum detections needed to confirm track
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: Dict[int, Dict[str, Any]] = {}
        self.next_id = 1
        self._lock = Lock()
        
    def _cleanup_old_tracks(self):
        """Remove tracks that haven't been updated recently."""
        with self._lock:
            for track_id in list(self.tracks.keys()):
                if self.tracks[track_id]["age"] > self.max_age:
                    del self.tracks[track_id]
                    
    def get_active_tracks(self) -> List[int]:
        """Get list of currently active track IDs."""
        with self._lock:
            return [
                track_id for track_id, track in self.tracks.items()
                if track["hits"] >= self.min_hits
            ]

class BasePerceptionStream(PerceptionStreamInterface):
    """Base implementation for perception streams."""
    
    def __init__(self):
        """Initialize base stream processor."""
        self.processors = []
        self.stream = None
        self._lock = Lock()
        self._subject = Subject()
        
    def add_processor(self, processor: Any) -> None:
        """Add a processor to the perception pipeline."""
        with self._lock:
            self.processors.append(processor)
            
    def create_stream(self, video_stream: Observable) -> Observable:
        """Create a perception stream from a video stream."""
        def process_frame(frame):
            result = {"frame": frame}
            
            # Apply each processor in sequence
            for processor in self.processors:
                try:
                    proc_result = processor.process(result)
                    result.update(proc_result)
                except Exception as e:
                    result["errors"] = result.get("errors", []) + [str(e)]
                    
            return result
            
        with self._lock:
            self.stream = video_stream.pipe(
                ops.map(process_frame),
                ops.share()
            )
            
        return self.stream
        
    def get_stream(self) -> Observable:
        """Get the current perception stream."""
        if self.stream is None:
            raise RuntimeError("Stream not initialized. Call create_stream first.")
        return self.stream