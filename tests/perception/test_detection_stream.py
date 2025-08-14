"""Tests for the object detection stream."""

import unittest
from unittest.mock import Mock, patch
import numpy as np

from dimos.perception.streams.detection_stream import ObjectDetectionStream
from dimos.core.interfaces.perception import Detection2D, Detection3D
from dimos.types.vector import Vector

class TestObjectDetectionStream(unittest.TestCase):
    """Test cases for ObjectDetectionStream."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create mock detector
        self.mock_detector = Mock()
        
        # Create test stream
        self.stream = ObjectDetectionStream(
            detector=self.mock_detector,
            camera_intrinsics=[500, 500, 320, 240]  # Typical values
        )
        
    def test_process_frame_no_detections(self):
        """Test processing frame with no detections."""
        # Setup mock
        self.mock_detector.detect.return_value = []
        
        # Create test frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Process frame
        result = self.stream.process_frame({"frame": frame})
        
        # Verify results
        self.assertIn("frame", result)
        self.assertIn("viz_frame", result)
        self.assertIn("detections_2d", result)
        self.assertIn("detections_3d", result)
        self.assertEqual(len(result["detections_2d"]), 0)
        self.assertEqual(len(result["detections_3d"]), 0)
        
    @patch('dimos.perception.streams.detection_stream.calculate_depth_from_bbox')
    @patch('dimos.perception.streams.detection_stream.calculate_position_rotation_from_bbox')
    @patch('dimos.perception.streams.detection_stream.calculate_object_size_from_bbox')
    def test_process_frame_with_detections(self, mock_size, mock_pos, mock_depth):
        """Test processing frame with detections."""
        # Setup mocks
        mock_depth.return_value = 2.0  # 2 meters depth
        mock_pos.return_value = (
            {'x': 1.0, 'y': 0.0, 'z': 2.0},
            {'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0}
        )
        mock_size.return_value = (0.5, 1.8)  # Width, height in meters
        
        self.mock_detector.detect.return_value = [
            Detection2D(
                bbox=[100, 100, 200, 200],
                class_id=1,
                confidence=0.9,
                class_name="person"
            )
        ]
        
        # Create test frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Process frame
        result = self.stream.process_frame({"frame": frame})
        
        # Verify 2D detections
        self.assertEqual(len(result["detections_2d"]), 1)
        det_2d = result["detections_2d"][0]
        self.assertEqual(det_2d.class_name, "person")
        self.assertEqual(det_2d.confidence, 0.9)
        
        # Verify 3D detections
        self.assertEqual(len(result["detections_3d"]), 1)
        det_3d = result["detections_3d"][0]
        self.assertEqual(det_3d.class_name, "person")
        self.assertEqual(det_3d.confidence, 0.9)
        self.assertEqual(det_3d.metadata["depth"], 2.0)
        self.assertEqual(det_3d.dimensions, [0.5, 1.8, 0.1])
        
        # Verify position and orientation
        self.assertEqual(det_3d.position, [1.0, 0.0, 2.0])
        self.assertEqual(det_3d.orientation, [0.0, 0.0, 0.0])
        
    def test_coordinate_transform(self):
        """Test coordinate frame transformation."""
        # Create mock transform function
        def mock_transform(pos, rot, frame):
            # Simple translation
            return (
                Vector([pos.x + 1.0, pos.y, pos.z]),  # Move 1m in x
                rot
            )
            
        stream = ObjectDetectionStream(
            detector=self.mock_detector,
            camera_intrinsics=[500, 500, 320, 240],
            transform_to_map=mock_transform
        )
        
        # Setup detection that will be at (1,0,2) in camera frame
        self.mock_detector.detect.return_value = [
            Detection2D(
                bbox=[100, 100, 200, 200],
                class_id=1,
                confidence=0.9,
                class_name="person"
            )
        ]
        
        with patch('dimos.perception.streams.detection_stream.calculate_depth_from_bbox') as mock_depth, \
             patch('dimos.perception.streams.detection_stream.calculate_position_rotation_from_bbox') as mock_pos, \
             patch('dimos.perception.streams.detection_stream.calculate_object_size_from_bbox') as mock_size:
                 
            # Setup position in camera frame
            mock_depth.return_value = 2.0
            mock_pos.return_value = (
                {'x': 1.0, 'y': 0.0, 'z': 2.0},
                {'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0}
            )
            mock_size.return_value = (0.5, 1.8)
            
            # Process frame
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            result = stream.process_frame({"frame": frame})
            
            # Verify transformed position
            det_3d = result["detections_3d"][0]
            self.assertEqual(det_3d.position[0], 2.0)  # x + 1
            self.assertEqual(det_3d.position[1], 0.0)  # y unchanged
            self.assertEqual(det_3d.position[2], 2.0)  # z unchanged
            
    def test_error_handling(self):
        """Test error handling in stream processing."""
        # Setup detection
        self.mock_detector.detect.return_value = [
            Detection2D(
                bbox=[100, 100, 200, 200],
                class_id=1,
                confidence=0.9,
                class_name="person"
            )
        ]
        
        # Mock depth calculation to fail
        with patch('dimos.perception.streams.detection_stream.calculate_depth_from_bbox') as mock_depth:
            mock_depth.return_value = None
            
            # Process frame
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            result = self.stream.process_frame({"frame": frame})
            
            # Verify no 3D detections when depth fails
            self.assertEqual(len(result["detections_2d"]), 1)
            self.assertEqual(len(result["detections_3d"]), 0)
            
if __name__ == '__main__':
    unittest.main()