"""Core perception interfaces for DIMOS.

This module defines the fundamental interfaces for perception components,
providing abstractions for sensors, detectors, trackers, and analyzers.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Tuple, Union
import numpy as np
from reactivex import Observable

@dataclass
class Detection2D:
    """Represents a 2D object detection."""
    bbox: List[float]  # [x1, y1, x2, y2]
    class_id: int
    confidence: float
    track_id: Optional[int] = None
    class_name: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

@dataclass
class Detection3D:
    """Represents a 3D object detection with position and orientation."""
    position: List[float]  # [x, y, z]
    orientation: List[float]  # [roll, pitch, yaw]
    dimensions: List[float]  # [width, height, depth]
    class_id: int
    confidence: float
    track_id: Optional[int] = None
    class_name: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

class ObjectDetectorInterface(ABC):
    """Base interface for object detectors."""
    
    @abstractmethod
    def detect(self, image: np.ndarray) -> List[Detection2D]:
        """Detect objects in an image.
        
        Args:
            image: Input image in BGR format
            
        Returns:
            List of Detection2D objects
        """
        pass
    
    @abstractmethod
    def get_supported_classes(self) -> List[str]:
        """Get list of supported object classes.
        
        Returns:
            List of class names this detector can recognize
        """
        pass

class ObjectTrackerInterface(ABC):
    """Base interface for object trackers."""
    
    @abstractmethod
    def update(self, detections: List[Detection2D]) -> List[Detection2D]:
        """Update tracks with new detections.
        
        Args:
            detections: List of new detections
            
        Returns:
            List of tracked detections with track IDs
        """
        pass
    
    @abstractmethod
    def get_active_tracks(self) -> List[int]:
        """Get list of currently active track IDs.
        
        Returns:
            List of active track IDs
        """
        pass

class ImageAnalyzerInterface(ABC):
    """Base interface for image analysis."""
    
    @abstractmethod
    def analyze(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze image content.
        
        Args:
            image: Input image to analyze
            
        Returns:
            Dictionary containing analysis results
        """
        pass

class SpatialPerceptionInterface(ABC):
    """Base interface for spatial perception systems."""
    
    @abstractmethod
    def process_frame(self, 
                     frame: np.ndarray,
                     position: Optional[List[float]] = None,
                     orientation: Optional[List[float]] = None) -> Dict[str, Any]:
        """Process a new frame with optional pose information.
        
        Args:
            frame: Input image frame
            position: Optional [x, y, z] position
            orientation: Optional [roll, pitch, yaw] orientation
            
        Returns:
            Dictionary containing processing results
        """
        pass
    
    @abstractmethod
    def query_location(self, 
                      position: List[float],
                      radius: float = 1.0,
                      limit: int = 5) -> List[Dict[str, Any]]:
        """Query perception data near a location.
        
        Args:
            position: [x, y, z] position to query
            radius: Search radius in meters
            limit: Maximum number of results
            
        Returns:
            List of perception data near the location
        """
        pass

class PerceptionStreamInterface(ABC):
    """Base interface for perception data streams."""
    
    @abstractmethod
    def create_stream(self, video_stream: Observable) -> Observable:
        """Create a perception data stream from a video stream.
        
        Args:
            video_stream: Observable of video frames
            
        Returns:
            Observable of perception results
        """
        pass
    
    @abstractmethod
    def get_stream(self) -> Observable:
        """Get the current perception stream.
        
        Returns:
            Observable of perception results
        """
        pass
    
    @abstractmethod
    def add_processor(self, processor: Any) -> None:
        """Add a processor to the perception pipeline.
        
        Args:
            processor: Processor object to add to pipeline
        """
        pass

class PerceptionConfigInterface(ABC):
    """Base interface for perception configuration."""
    
    @abstractmethod
    def get_config(self) -> Dict[str, Any]:
        """Get current configuration.
        
        Returns:
            Dictionary of configuration parameters
        """
        pass
    
    @abstractmethod
    def update_config(self, config: Dict[str, Any]) -> bool:
        """Update configuration parameters.
        
        Args:
            config: New configuration parameters
            
        Returns:
            True if update was successful
        """
        pass