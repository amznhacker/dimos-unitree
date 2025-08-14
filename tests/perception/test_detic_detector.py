"""Tests for the Detic detector implementation."""

import unittest
from unittest.mock import Mock, patch
import numpy as np
import torch

from dimos.perception.detection2d.detic_detector import DeticDetector
from dimos.core.interfaces.perception import Detection2D

class TestDeticDetector(unittest.TestCase):
    """Test cases for DeticDetector."""
    
    @patch('dimos.perception.detection2d.detic_detector.DefaultPredictor')
    def setUp(self, mock_predictor):
        """Set up test fixtures."""
        # Mock the predictor's output
        self.mock_instances = Mock()
        self.mock_instances.pred_boxes = Mock()
        self.mock_instances.pred_classes = Mock()
        self.mock_instances.scores = Mock()
        
        mock_predictor.return_value.return_value = {
            "instances": self.mock_instances
        }
        
        # Create detector with CPU device for testing
        self.detector = DeticDetector(
            device="cpu",
            vocabulary=["person", "car", "dog"],
            confidence_threshold=0.5
        )
        
    def test_detect_empty(self):
        """Test detection with no objects."""
        # Mock empty detection
        self.mock_instances.to.return_value = Mock(
            pred_boxes=Mock(tensor=torch.zeros((0, 4))),
            pred_classes=torch.zeros(0),
            scores=torch.zeros(0)
        )
        
        # Run detection
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        detections = self.detector.detect(image)
        
        self.assertEqual(len(detections), 0)
        
    def test_detect_objects(self):
        """Test detection with multiple objects."""
        # Mock detections
        boxes = torch.tensor([
            [10, 20, 30, 40],  # person
            [50, 60, 70, 80],  # car
            [15, 25, 35, 45]   # dog
        ])
        classes = torch.tensor([0, 1, 2])
        scores = torch.tensor([0.9, 0.8, 0.4])
        
        self.mock_instances.to.return_value = Mock(
            pred_boxes=Mock(tensor=boxes),
            pred_classes=classes,
            scores=scores
        )
        
        # Run detection
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        detections = self.detector.detect(image)
        
        # Only 2 detections should pass confidence threshold
        self.assertEqual(len(detections), 2)
        
        # Verify first detection
        self.assertEqual(detections[0].class_name, "person")
        self.assertEqual(detections[0].confidence, 0.9)
        self.assertEqual(detections[0].bbox, [10, 20, 30, 40])
        
        # Verify second detection
        self.assertEqual(detections[1].class_name, "car")
        self.assertEqual(detections[1].confidence, 0.8)
        self.assertEqual(detections[1].bbox, [50, 60, 70, 80])
        
    def test_class_filter(self):
        """Test detection with class filtering."""
        # Create detector with class filter
        detector = DeticDetector(
            device="cpu",
            vocabulary=["person", "car", "dog"],
            confidence_threshold=0.5,
            class_filter=["person"]
        )
        
        # Mock detections
        boxes = torch.tensor([
            [10, 20, 30, 40],  # person
            [50, 60, 70, 80],  # car
        ])
        classes = torch.tensor([0, 1])
        scores = torch.tensor([0.9, 0.8])
        
        self.mock_instances.to.return_value = Mock(
            pred_boxes=Mock(tensor=boxes),
            pred_classes=classes,
            scores=scores
        )
        
        # Run detection
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        detections = detector.detect(image)
        
        # Only person detection should pass filter
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].class_name, "person")
        
    def test_supported_classes(self):
        """Test getting supported classes."""
        classes = self.detector.get_supported_classes()
        self.assertEqual(classes, ["person", "car", "dog"])
        
        # Verify it returns a copy
        classes.append("cat")
        self.assertEqual(len(self.detector.get_supported_classes()), 3)
        
if __name__ == '__main__':
    unittest.main()