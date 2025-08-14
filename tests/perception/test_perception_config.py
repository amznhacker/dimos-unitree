"""Tests for perception configuration system."""

import unittest
import os
import tempfile
import yaml
from typing import Dict, Any

from dimos.perception.config.perception_config import (
    PerceptionConfigManager,
    DetectorConfig,
    TrackerConfig,
    StreamConfig
)

class TestPerceptionConfig(unittest.TestCase):
    """Test cases for PerceptionConfigManager."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config_manager = PerceptionConfigManager()
        
    def test_default_config(self):
        """Test default configuration values."""
        config = self.config_manager.get_config()
        
        # Check detector defaults
        self.assertEqual(config['detector']['model_type'], 'detic')
        self.assertEqual(config['detector']['device'], 'cuda')
        self.assertEqual(config['detector']['confidence_threshold'], 0.5)
        
        # Check tracker defaults
        self.assertEqual(config['tracker']['max_age'], 5)
        self.assertEqual(config['tracker']['min_hits'], 3)
        self.assertEqual(config['tracker']['iou_threshold'], 0.3)
        
        # Check stream defaults
        self.assertEqual(len(config['stream']['camera_intrinsics']), 4)
        self.assertEqual(config['stream']['gt_depth_scale'], 1000.0)
        
    def test_update_config(self):
        """Test updating configuration."""
        new_config = {
            'detector': {
                'model_type': 'yolo',
                'confidence_threshold': 0.7,
                'class_filter': ['person', 'car']
            },
            'tracker': {
                'max_age': 10
            }
        }
        
        # Update config
        success = self.config_manager.update_config(new_config)
        self.assertTrue(success)
        
        # Verify updates
        config = self.config_manager.get_config()
        self.assertEqual(config['detector']['model_type'], 'yolo')
        self.assertEqual(config['detector']['confidence_threshold'], 0.7)
        self.assertEqual(config['detector']['class_filter'], ['person', 'car'])
        self.assertEqual(config['tracker']['max_age'], 10)
        
        # Verify unchanged values remain at defaults
        self.assertEqual(config['tracker']['min_hits'], 3)
        
    def test_invalid_config(self):
        """Test validation of invalid configurations."""
        # Test invalid detector confidence
        with self.assertRaises(ValueError):
            self.config_manager.update_config({
                'detector': {
                    'confidence_threshold': 1.5
                }
            })
            
        # Test invalid tracker parameters
        with self.assertRaises(ValueError):
            self.config_manager.update_config({
                'tracker': {
                    'max_age': -1
                }
            })
            
        # Test invalid stream parameters
        with self.assertRaises(ValueError):
            self.config_manager.update_config({
                'stream': {
                    'camera_intrinsics': [1.0, 2.0]  # Should be 4 values
                }
            })
            
    def test_save_load_config(self):
        """Test saving and loading configuration from file."""
        # Create test config
        test_config = {
            'detector': {
                'model_type': 'yolo',
                'confidence_threshold': 0.7
            },
            'tracker': {
                'max_age': 10
            },
            'stream': {
                'camera_intrinsics': [600.0, 600.0, 320.0, 240.0]
            }
        }
        
        # Update config
        self.config_manager.update_config(test_config)
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(suffix='.yaml', delete=False) as tmp:
            self.config_manager.save_config(tmp.name)
            
            # Create new config manager and load saved file
            new_config = PerceptionConfigManager(tmp.name)
            loaded_config = new_config.get_config()
            
            # Verify loaded values match
            self.assertEqual(
                loaded_config['detector']['model_type'],
                test_config['detector']['model_type']
            )
            self.assertEqual(
                loaded_config['detector']['confidence_threshold'],
                test_config['detector']['confidence_threshold']
            )
            self.assertEqual(
                loaded_config['tracker']['max_age'],
                test_config['tracker']['max_age']
            )
            self.assertEqual(
                loaded_config['stream']['camera_intrinsics'],
                test_config['stream']['camera_intrinsics']
            )
            
        # Clean up
        os.unlink(tmp.name)
        
    def test_extra_params(self):
        """Test handling of extra parameters."""
        # Add custom parameters
        extra_config = {
            'detector': {
                'extra_params': {
                    'custom_param': 'value'
                }
            },
            'extra_params': {
                'global_param': 42
            }
        }
        
        self.config_manager.update_config(extra_config)
        config = self.config_manager.get_config()
        
        # Verify extra parameters were stored
        self.assertEqual(
            config['detector']['extra_params']['custom_param'],
            'value'
        )
        self.assertEqual(
            config['extra_params']['global_param'],
            42
        )
        
    def test_config_validation(self):
        """Test configuration validation."""
        # Test valid config
        self.assertTrue(self.config_manager.validate_config())
        
        # Test invalid depth range
        with self.assertRaises(ValueError):
            self.config_manager.update_config({
                'stream': {
                    'min_depth': 5.0,
                    'max_depth': 2.0  # Invalid: max < min
                }
            })
            
        # Test invalid camera intrinsics
        with self.assertRaises(ValueError):
            self.config_manager.update_config({
                'stream': {
                    'camera_intrinsics': [-1.0, 500.0, 320.0, 240.0]  # Invalid: negative value
                }
            })
            
if __name__ == '__main__':
    unittest.main()