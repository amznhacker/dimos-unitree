"""Configuration management for perception components.

This module provides a centralized configuration system for perception components,
allowing consistent configuration across detectors, trackers, and streams.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import yaml
import os

from dimos.core.interfaces.perception import PerceptionConfigInterface

@dataclass
class DetectorConfig:
    """Configuration for object detectors."""
    model_type: str
    model_path: Optional[str] = None
    device: str = "cuda"
    confidence_threshold: float = 0.5
    class_filter: Optional[List[str]] = None
    vocabulary: Optional[List[str]] = None
    extra_params: Dict[str, Any] = field(default_factory=dict)

@dataclass
class TrackerConfig:
    """Configuration for object trackers."""
    max_age: int = 5
    min_hits: int = 3
    iou_threshold: float = 0.3
    extra_params: Dict[str, Any] = field(default_factory=dict)

@dataclass
class StreamConfig:
    """Configuration for perception streams."""
    camera_intrinsics: List[float]  # [fx, fy, cx, cy]
    gt_depth_scale: float = 1000.0
    min_depth: float = 0.1
    max_depth: float = 10.0
    extra_params: Dict[str, Any] = field(default_factory=dict)

@dataclass
class PerceptionConfig:
    """Complete perception system configuration."""
    detector: DetectorConfig
    tracker: TrackerConfig
    stream: StreamConfig
    extra_params: Dict[str, Any] = field(default_factory=dict)

class PerceptionConfigManager(PerceptionConfigInterface):
    """Manager for perception configuration.
    
    This class handles loading, validating, and providing access to
    perception configuration parameters.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize configuration manager.
        
        Args:
            config_path: Optional path to YAML config file
        """
        self.config = self._get_default_config()
        
        if config_path and os.path.exists(config_path):
            self._load_from_yaml(config_path)
            
    def _get_default_config(self) -> PerceptionConfig:
        """Get default configuration.
        
        Returns:
            Default PerceptionConfig instance
        """
        return PerceptionConfig(
            detector=DetectorConfig(
                model_type="detic",
                device="cuda",
                confidence_threshold=0.5,
                vocabulary="lvis"
            ),
            tracker=TrackerConfig(
                max_age=5,
                min_hits=3,
                iou_threshold=0.3
            ),
            stream=StreamConfig(
                camera_intrinsics=[500.0, 500.0, 320.0, 240.0],
                gt_depth_scale=1000.0,
                min_depth=0.1,
                max_depth=10.0
            )
        )
        
    def _load_from_yaml(self, config_path: str):
        """Load configuration from YAML file.
        
        Args:
            config_path: Path to YAML config file
        """
        try:
            with open(config_path, 'r') as f:
                config_dict = yaml.safe_load(f)
                
            # Update detector config
            if 'detector' in config_dict:
                self.config.detector = DetectorConfig(**config_dict['detector'])
                
            # Update tracker config
            if 'tracker' in config_dict:
                self.config.tracker = TrackerConfig(**config_dict['tracker'])
                
            # Update stream config
            if 'stream' in config_dict:
                self.config.stream = StreamConfig(**config_dict['stream'])
                
            # Update extra params
            if 'extra_params' in config_dict:
                self.config.extra_params.update(config_dict['extra_params'])
                
        except Exception as e:
            raise ValueError(f"Error loading config from {config_path}: {str(e)}")
            
    def get_config(self) -> Dict[str, Any]:
        """Get current configuration.
        
        Returns:
            Dictionary containing all configuration parameters
        """
        return {
            'detector': {
                'model_type': self.config.detector.model_type,
                'model_path': self.config.detector.model_path,
                'device': self.config.detector.device,
                'confidence_threshold': self.config.detector.confidence_threshold,
                'class_filter': self.config.detector.class_filter,
                'vocabulary': self.config.detector.vocabulary,
                'extra_params': self.config.detector.extra_params
            },
            'tracker': {
                'max_age': self.config.tracker.max_age,
                'min_hits': self.config.tracker.min_hits,
                'iou_threshold': self.config.tracker.iou_threshold,
                'extra_params': self.config.tracker.extra_params
            },
            'stream': {
                'camera_intrinsics': self.config.stream.camera_intrinsics,
                'gt_depth_scale': self.config.stream.gt_depth_scale,
                'min_depth': self.config.stream.min_depth,
                'max_depth': self.config.stream.max_depth,
                'extra_params': self.config.stream.extra_params
            },
            'extra_params': self.config.extra_params
        }
        
    def update_config(self, config: Dict[str, Any]) -> bool:
        """Update configuration parameters.
        
        Args:
            config: Dictionary of parameters to update
            
        Returns:
            True if update was successful
            
        Raises:
            ValueError: If configuration is invalid
        """
        try:
            if 'detector' in config:
                self.config.detector = DetectorConfig(**config['detector'])
                
            if 'tracker' in config:
                self.config.tracker = TrackerConfig(**config['tracker'])
                
            if 'stream' in config:
                self.config.stream = StreamConfig(**config['stream'])
                
            if 'extra_params' in config:
                self.config.extra_params.update(config['extra_params'])
                
            return True
            
        except Exception as e:
            raise ValueError(f"Invalid configuration: {str(e)}")
            
    def save_config(self, config_path: str) -> bool:
        """Save current configuration to YAML file.
        
        Args:
            config_path: Path to save configuration
            
        Returns:
            True if save was successful
        """
        try:
            config_dict = self.get_config()
            
            with open(config_path, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False)
                
            return True
            
        except Exception as e:
            raise ValueError(f"Error saving config to {config_path}: {str(e)}")
            
    def validate_config(self) -> bool:
        """Validate current configuration.
        
        Returns:
            True if configuration is valid
            
        Raises:
            ValueError: If configuration is invalid
        """
        # Validate detector config
        if not self.config.detector.model_type:
            raise ValueError("Detector model_type is required")
            
        if self.config.detector.confidence_threshold < 0 or \
           self.config.detector.confidence_threshold > 1:
            raise ValueError("Detector confidence_threshold must be between 0 and 1")
            
        # Validate tracker config
        if self.config.tracker.max_age < 1:
            raise ValueError("Tracker max_age must be positive")
            
        if self.config.tracker.min_hits < 1:
            raise ValueError("Tracker min_hits must be positive")
            
        if self.config.tracker.iou_threshold < 0 or \
           self.config.tracker.iou_threshold > 1:
            raise ValueError("Tracker iou_threshold must be between 0 and 1")
            
        # Validate stream config
        if len(self.config.stream.camera_intrinsics) != 4:
            raise ValueError("Stream camera_intrinsics must have 4 values")
            
        if self.config.stream.min_depth <= 0:
            raise ValueError("Stream min_depth must be positive")
            
        if self.config.stream.max_depth <= self.config.stream.min_depth:
            raise ValueError("Stream max_depth must be greater than min_depth")
            
        return True