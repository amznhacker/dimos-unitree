"""Example of integrating perception components with configuration system.

This example demonstrates how to:
1. Load and validate perception configuration
2. Set up detector and tracker components
3. Create a perception stream
4. Process video frames and visualize results
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Any

from dimos.perception.config.perception_config import PerceptionConfigManager
from dimos.perception.detection2d.detic_detector import DeticDetector
from dimos.perception.streams.detection_stream import ObjectDetectionStream
from dimos.types.vector import Vector

def setup_perception_pipeline(config_path: str) -> Dict[str, Any]:
    """Set up perception pipeline from configuration.
    
    Args:
        config_path: Path to YAML configuration file
        
    Returns:
        Dictionary containing configured components
    """
    # Load and validate configuration
    config_manager = PerceptionConfigManager(config_path)
    config = config_manager.get_config()
    
    # Create detector based on configuration
    detector_config = config['detector']
    detector = DeticDetector(
        model_path=detector_config.get('model_path'),
        device=detector_config['device'],
        vocabulary=detector_config.get('vocabulary'),
        confidence_threshold=detector_config['confidence_threshold'],
        class_filter=detector_config.get('class_filter')
    )
    
    # Create detection stream
    stream_config = config['stream']
    detection_stream = ObjectDetectionStream(
        detector=detector,
        camera_intrinsics=stream_config['camera_intrinsics'],
        transform_to_map=None  # We'll add transform later
    )
    
    return {
        'config': config,
        'detector': detector,
        'stream': detection_stream
    }

def add_coordinate_transform(pipeline: Dict[str, Any]):
    """Add coordinate transform to pipeline.
    
    This shows how to add a transform function that converts
    camera coordinates to robot base frame.
    
    Args:
        pipeline: Pipeline components dictionary
    """
    def transform_to_base(pos: Vector, rot: Vector, source_frame: str) -> tuple:
        """Transform coordinates from camera to base frame.
        
        Args:
            pos: Position vector in camera frame
            rot: Rotation vector in camera frame
            source_frame: Source coordinate frame
            
        Returns:
            Tuple of (position, rotation) in base frame
        """
        # Example transform - in practice this would use proper
        # coordinate frame transformation
        camera_height = 0.5  # Camera mounted 0.5m above ground
        camera_forward = 0.2  # Camera mounted 0.2m forward
        
        # Adjust for camera mounting position
        base_pos = Vector([
            pos.x + camera_forward,  # Forward offset
            pos.y,                   # No side offset
            pos.z + camera_height    # Height offset
        ])
        
        # Keep same rotation for this example
        base_rot = rot
        
        return base_pos, base_rot
        
    # Add transform to stream
    pipeline['stream'].transform_to_map = transform_to_base

def process_video(pipeline: Dict[str, Any], video_path: str):
    """Process video file through perception pipeline.
    
    Args:
        pipeline: Pipeline components dictionary
        video_path: Path to video file
    """
    # Open video file
    cap = cv2.VideoCapture(video_path)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Process frame through pipeline
        result = pipeline['stream'].process_frame({
            'frame': frame
        })
        
        # Get visualization
        viz_frame = result['viz_frame']
        
        # Show results
        cv2.imshow('Perception Pipeline', viz_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

def main():
    """Run perception pipeline example."""
    # Get project root directory
    root_dir = Path(__file__).parent.parent
    
    # Set up pipeline with default config
    config_path = root_dir / 'dimos/perception/config/examples/default_config.yaml'
    pipeline = setup_perception_pipeline(str(config_path))
    
    # Add coordinate transform
    add_coordinate_transform(pipeline)
    
    # Process example video
    video_path = root_dir / 'assets/simple_demo.mp4'
    if video_path.exists():
        process_video(pipeline, str(video_path))
    else:
        print(f"Example video not found at {video_path}")
        print("Please provide a video file to process")
        
    # Clean up
    pipeline['detector'].cleanup()
    pipeline['stream'].cleanup()

if __name__ == '__main__':
    main()