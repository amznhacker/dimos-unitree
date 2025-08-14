"""Object detection stream implementation.

This module provides a perception stream that processes video frames through
object detection, tracking, and spatial analysis.
"""

import cv2
import numpy as np
from typing import Dict, List, Optional, Any
from reactivex import Observable
from reactivex import operators as ops

from dimos.core.interfaces.perception import (
    PerceptionStreamInterface,
    ObjectDetectorInterface,
    Detection2D,
    Detection3D
)
from dimos.perception.base import BasePerceptionStream
from dimos.models.depth.metric3d import Metric3D
from dimos.perception.detection2d.utils import (
    calculate_depth_from_bbox,
    calculate_object_size_from_bbox,
    calculate_position_rotation_from_bbox
)
from dimos.types.vector import Vector

class ObjectDetectionStream(BasePerceptionStream):
    """Stream processor for object detection and spatial analysis.
    
    This class processes video frames through:
    1. Object detection using a provided detector
    2. Depth estimation using Metric3D
    3. 3D position and dimension calculation
    4. Optional coordinate frame transformation
    """
    
    def __init__(self,
                 detector: ObjectDetectorInterface,
                 camera_intrinsics: List[float],
                 transform_to_map: Optional[callable] = None,
                 gt_depth_scale: float = 1000.0):
        """Initialize the detection stream.
        
        Args:
            detector: Object detector implementation
            camera_intrinsics: [fx, fy, cx, cy] camera parameters
            transform_to_map: Optional function to transform coordinates
            gt_depth_scale: Ground truth depth scale for Metric3D
        """
        super().__init__()
        
        self.detector = detector
        self.transform_to_map = transform_to_map
        
        # Initialize depth estimation
        self.depth_model = Metric3D(gt_depth_scale)
        
        # Set up camera parameters
        self.camera_intrinsics = camera_intrinsics
        self.depth_model.update_intrinsic(camera_intrinsics)
        
        # Create camera matrix for calculations
        fx, fy, cx, cy = camera_intrinsics
        self.camera_matrix = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float32)
        
    def process_frame(self, frame_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process a single frame.
        
        Args:
            frame_data: Dictionary containing frame and metadata
            
        Returns:
            Dictionary with detection results and visualizations
        """
        frame = frame_data["frame"]
        
        # Run object detection
        detections_2d = self.detector.detect(frame)
        
        # Process each detection
        detections_3d = []
        viz_frame = frame.copy()
        
        for det in detections_2d:
            # Get depth
            depth = calculate_depth_from_bbox(
                self.depth_model,
                frame,
                det.bbox
            )
            if depth is None:
                continue
                
            # Calculate 3D position and dimensions
            position, rotation = calculate_position_rotation_from_bbox(
                det.bbox,
                depth,
                self.camera_intrinsics
            )
            width, height = calculate_object_size_from_bbox(
                det.bbox,
                depth,
                self.camera_intrinsics
            )
            
            # Transform to map frame if needed
            try:
                if self.transform_to_map:
                    pos_vec = Vector([position['x'], position['y'], position['z']])
                    rot_vec = Vector([rotation['roll'], rotation['pitch'], rotation['yaw']])
                    pos_vec, rot_vec = self.transform_to_map(pos_vec, rot_vec, "base_link")
                    position = {'x': pos_vec.x, 'y': pos_vec.y, 'z': pos_vec.z}
                    rotation = {'roll': rot_vec.x, 'pitch': rot_vec.y, 'yaw': rot_vec.z}
            except Exception as e:
                frame_data["errors"] = frame_data.get("errors", []) + [
                    f"Transform error: {str(e)}"
                ]
            
            # Create 3D detection
            det_3d = Detection3D(
                position=[position['x'], position['y'], position['z']],
                orientation=[rotation['roll'], rotation['pitch'], rotation['yaw']],
                dimensions=[width, height, 0.1],  # Assume small depth
                class_id=det.class_id,
                confidence=det.confidence,
                track_id=det.track_id,
                class_name=det.class_name,
                metadata={
                    "depth": depth,
                    "bbox": det.bbox
                }
            )
            detections_3d.append(det_3d)
            
            # Add visualization
            self._draw_detection(viz_frame, det, depth, position)
            
        return {
            "frame": frame,
            "viz_frame": viz_frame,
            "detections_2d": detections_2d,
            "detections_3d": detections_3d
        }
        
    def _draw_detection(self,
                       frame: np.ndarray,
                       detection: Detection2D,
                       depth: float,
                       position: Dict[str, float]) -> None:
        """Draw detection visualization on frame.
        
        Args:
            frame: Frame to draw on
            detection: 2D detection info
            depth: Estimated depth
            position: 3D position
        """
        x1, y1, x2, y2 = map(int, detection.bbox)
        
        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Add text
        text = f"{detection.class_name}: {depth:.2f}m"
        pos_text = f"Pos: ({position['x']:.2f}, {position['y']:.2f})"
        
        # Draw text background
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        cv2.rectangle(
            frame,
            (x1, y1 - text_size[1] - 5),
            (x1 + text_size[0], y1),
            (0, 0, 0),
            -1
        )
        
        # Draw text
        cv2.putText(
            frame,
            text,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )
        cv2.putText(
            frame,
            pos_text,
            (x1, y1 + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )