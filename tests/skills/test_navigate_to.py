"""Tests for the NavigateToSkill implementation."""

import unittest
from unittest.mock import Mock, patch
import time
from threading import Event

from dimos.core.interfaces.skills import SkillStatus, SkillParameterError
from dimos.skills.navigation.navigate_to import NavigateToSkill

class TestNavigateToSkill(unittest.TestCase):
    """Test cases for NavigateToSkill."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.mock_ros_control = Mock()
        self.skill = NavigateToSkill(self.mock_ros_control)
        
    def test_parameter_validation(self):
        """Test parameter validation."""
        # Test missing required parameter
        with self.assertRaises(SkillParameterError):
            self.skill.execute({})
            
        # Test invalid target_position format
        with self.assertRaises(SkillParameterError):
            self.skill.execute({"target_position": [1.0, 2.0]})  # Missing z
            
        # Test valid parameters
        self.mock_ros_control.get_position.return_value = [0.0, 0.0, 0.0]
        result = self.skill.execute({
            "target_position": [1.0, 2.0, 0.0],
            "max_speed": 0.5,
            "tolerance": 0.1
        })
        self.assertTrue(result)
        
    def test_navigation_success(self):
        """Test successful navigation execution."""
        # Mock current position updates
        positions = [
            [0.0, 0.0, 0.0],  # Start
            [0.5, 1.0, 0.0],  # Mid-point
            [1.0, 2.0, 0.0]   # Target
        ]
        self.mock_ros_control.get_position.side_effect = positions
        
        # Start navigation
        self.skill.execute({
            "target_position": [1.0, 2.0, 0.0],
            "max_speed": 0.5,
            "tolerance": 0.1
        })
        
        # Wait for completion
        max_wait = 5.0  # Maximum wait time
        start_time = time.time()
        while (time.time() - start_time) < max_wait:
            status = self.skill.get_status()
            if status.status in (SkillStatus.COMPLETED, SkillStatus.FAILED):
                break
            time.sleep(0.1)
            
        # Verify completion
        status = self.skill.get_status()
        self.assertEqual(status.status, SkillStatus.COMPLETED)
        self.assertAlmostEqual(status.progress, 1.0)
        
    def test_navigation_cancellation(self):
        """Test navigation cancellation."""
        # Mock position that never reaches target
        self.mock_ros_control.get_position.return_value = [0.0, 0.0, 0.0]
        
        # Start navigation
        self.skill.execute({
            "target_position": [1.0, 2.0, 0.0],
            "max_speed": 0.5
        })
        
        # Let it run briefly
        time.sleep(0.1)
        
        # Cancel navigation
        result = self.skill.cancel()
        self.assertTrue(result)
        
        # Verify cancelled status
        status = self.skill.get_status()
        self.assertEqual(status.status, SkillStatus.CANCELLED)
        
    def test_navigation_failure(self):
        """Test navigation failure handling."""
        # Mock position getter to raise an error
        self.mock_ros_control.get_position.side_effect = RuntimeError("Position unavailable")
        
        # Start navigation
        self.skill.execute({
            "target_position": [1.0, 2.0, 0.0],
            "max_speed": 0.5
        })
        
        # Wait briefly for execution
        time.sleep(0.1)
        
        # Verify failure status
        status = self.skill.get_status()
        self.assertEqual(status.status, SkillStatus.FAILED)
        self.assertIsNotNone(status.error)
        
if __name__ == '__main__':
    unittest.main()