"""Tests for perception visualization tools."""

import unittest
from unittest.mock import Mock, patch
import numpy as np
import cv2

from examples.visualize_perception import PerceptionVisualizer
from dimos.core.interfaces.perception import Detection2D, Detection3D

class TestPerceptionVisualizer(unittest.TestCase):
    """Test cases for PerceptionVisualizer."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.visualizer = PerceptionVisualizer("Test")
        self.test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
    def test_color_generation(self):
        """Test distinct color generation."""
        colors = self.visualizer._generate_colors(10)
        
        # Check number of colors
        self.assertEqual(len(colors), 10)
        
        # Check color format
        for color in colors:
            self.assertEqual(len(color), 3)  # BGR tuple
            for value in color:
                self.assertGreaterEqual(value, 0)
                self.assertLess(value, 256)
                
        # Check colors are distinct
        unique_colors = set(colors)
        self.assertEqual(len(unique_colors), 10)
        
    def test_draw_2d_detections(self):
        """Test drawing 2D detections."""
        # Create test detections
        detections = [
            Detection2D(
                bbox=[100, 100, 200, 200],
                class_id=1,
                confidence=0.9,
                track_id=1,
                class_name="person"
            ),
            Detection2D(
                bbox=[300, 300, 400, 400],
                class_id=2,
                confidence=0.8,
                track_id=2,
                class_name="car"
            )
        ]
        
        # Draw detections
        viz_frame = self.visualizer.draw_detections(self.test_frame, detections)
        
        # Verify frame was modified
        self.assertFalse(np.array_equal(viz_frame, self.test_frame))
        
        # Check frame dimensions unchanged
        self.assertEqual(viz_frame.shape, self.test_frame.shape)
        
    def test_draw_3d_detections(self):
        """Test drawing 3D detections."""
        # Create test detections
        detections = [
            Detection3D(
                position=[1.0, 0.0, 2.0],
                orientation=[0.0, 0.0, 0.0],
                dimensions=[0.5, 1.8, 0.5],
                class_id=1,
                confidence=0.9,
                track_id=1,
                class_name="person",
                metadata={
                    'bbox': [100, 100, 200, 200]
                }
            )
        ]
        
        # Draw detections
        viz_frame = self.visualizer.draw_3d_detections(self.test_frame, detections)
        
        # Verify frame was modified
        self.assertFalse(np.array_equal(viz_frame, self.test_frame))
        
        # Check frame dimensions unchanged
        self.assertEqual(viz_frame.shape, self.test_frame.shape)
        
    def test_performance_metrics(self):
        """Test performance metrics tracking."""
        # Add some test metrics
        for _ in range(10):
            self.visualizer.update_performance_metrics(
                frame_time=0.033,  # 30 FPS
                num_detections=2
            )
            
        # Check history length
        self.assertEqual(len(self.visualizer.performance_history['fps']), 10)
        self.assertEqual(len(self.visualizer.performance_history['detections']), 10)
        self.assertEqual(len(self.visualizer.performance_history['latency']), 10)
        
        # Check metric values
        self.assertAlmostEqual(
            np.mean(self.visualizer.performance_history['fps']),
            30.0,
            places=1
        )
        self.assertAlmostEqual(
            np.mean(self.visualizer.performance_history['detections']),
            2.0
        )
        self.assertAlmostEqual(
            np.mean(self.visualizer.performance_history['latency']),
            33.0,
            places=1
        )
        
    def test_performance_overlay(self):
        """Test drawing performance overlay."""
        # Add some metrics
        self.visualizer.update_performance_metrics(0.033, 2)
        
        # Draw overlay
        viz_frame = self.visualizer.draw_performance_overlay(self.test_frame)
        
        # Verify frame was modified
        self.assertFalse(np.array_equal(viz_frame, self.test_frame))
        
        # Check frame dimensions unchanged
        self.assertEqual(viz_frame.shape, self.test_frame.shape)
        
    @patch('matplotlib.pyplot.show')
    def test_plot_performance(self, mock_show):
        """Test performance history plotting."""
        # Add some metrics
        for _ in range(10):
            self.visualizer.update_performance_metrics(0.033, 2)
            
        # Plot metrics
        self.visualizer.plot_performance_history()
        
        # Verify plot was shown
        mock_show.assert_called_once()
        
if __name__ == '__main__':
    unittest.main()