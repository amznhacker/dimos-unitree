"""Tests for perception pipeline example."""

import unittest
from unittest.mock import Mock, patch
import numpy as np
import os
from pathlib import Path
import yaml

from examples.perception_pipeline import (
    setup_perception_pipeline,
    add_coordinate_transform,
    process_video
)
from dimos.types.vector import Vector

class TestPerceptionPipeline(unittest.TestCase):
    """Test cases for perception pipeline example."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create test config file
        self.config_dir = Path(__file__).parent / 'test_configs'
        self.config_dir.mkdir(exist_ok=True)
        
        self.config_path = self.config_dir / 'test_config.yaml'
        test_config = {
            'detector': {
                'model_type': 'detic',
                'device': 'cpu',
                'confidence_threshold': 0.5,
                'vocabulary': 'lvis'
            },
            'stream': {
                'camera_intrinsics': [500.0, 500.0, 320.0, 240.0],
                'gt_depth_scale': 1000.0,
                'min_depth': 0.1,
                'max_depth': 10.0
            }
        }
        with open(self.config_path, 'w') as f:
            yaml.dump(test_config, f)
            
    def tearDown(self):
        """Clean up test fixtures."""
        if self.config_path.exists():
            self.config_path.unlink()
        if self.config_dir.exists():
            self.config_dir.rmdir()
            
    @patch('examples.perception_pipeline.DeticDetector')
    def test_setup_pipeline(self, mock_detector_class):
        """Test pipeline setup from configuration."""
        # Setup mock detector
        mock_detector = Mock()
        mock_detector_class.return_value = mock_detector
        
        # Set up pipeline
        pipeline = setup_perception_pipeline(str(self.config_path))
        
        # Verify components were created
        self.assertIn('config', pipeline)
        self.assertIn('detector', pipeline)
        self.assertIn('stream', pipeline)
        
        # Verify detector configuration
        mock_detector_class.assert_called_once_with(
            model_path=None,
            device='cpu',
            vocabulary='lvis',
            confidence_threshold=0.5,
            class_filter=None
        )
        
        # Verify stream configuration
        stream = pipeline['stream']
        self.assertEqual(
            stream.camera_intrinsics,
            [500.0, 500.0, 320.0, 240.0]
        )
        
    def test_coordinate_transform(self):
        """Test coordinate transform function."""
        # Create mock pipeline
        pipeline = {
            'stream': Mock()
        }
        
        # Add transform
        add_coordinate_transform(pipeline)
        
        # Get transform function
        transform_func = pipeline['stream'].transform_to_map
        self.assertIsNotNone(transform_func)
        
        # Test transform
        pos = Vector([1.0, 0.0, 0.0])
        rot = Vector([0.0, 0.0, 0.0])
        new_pos, new_rot = transform_func(pos, rot, "camera")
        
        # Verify position adjustment
        self.assertEqual(new_pos.x, 1.2)  # 1.0 + 0.2 forward offset
        self.assertEqual(new_pos.y, 0.0)  # No side offset
        self.assertEqual(new_pos.z, 0.5)  # 0.0 + 0.5 height offset
        
        # Verify rotation unchanged
        self.assertEqual(new_rot.x, 0.0)
        self.assertEqual(new_rot.y, 0.0)
        self.assertEqual(new_rot.z, 0.0)
        
    @patch('cv2.VideoCapture')
    @patch('cv2.imshow')
    @patch('cv2.waitKey')
    def test_process_video(self, mock_wait, mock_show, mock_capture):
        """Test video processing pipeline."""
        # Setup mock video
        mock_cap = Mock()
        mock_capture.return_value = mock_cap
        
        # Return two frames then end
        mock_cap.isOpened.return_value = True
        mock_cap.read.side_effect = [
            (True, np.zeros((480, 640, 3))),
            (True, np.zeros((480, 640, 3))),
            (False, None)
        ]
        
        # Setup mock pipeline
        mock_stream = Mock()
        mock_stream.process_frame.return_value = {
            'viz_frame': np.zeros((480, 640, 3))
        }
        
        pipeline = {
            'stream': mock_stream,
            'detector': Mock()
        }
        
        # Process video
        process_video(pipeline, "test.mp4")
        
        # Verify video was processed
        self.assertEqual(mock_cap.read.call_count, 3)
        self.assertEqual(mock_stream.process_frame.call_count, 2)
        
        # Verify cleanup
        mock_cap.release.assert_called_once()
        
if __name__ == '__main__':
    unittest.main()