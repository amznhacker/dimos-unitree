"""Tests for perception pipeline benchmarking."""

import unittest
from unittest.mock import Mock, patch
import numpy as np
from pathlib import Path
import tempfile
import yaml

from examples.benchmark_perception import PerceptionBenchmark

class TestPerceptionBenchmark(unittest.TestCase):
    """Test cases for perception benchmarking."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create temporary config files
        self.temp_dir = tempfile.mkdtemp()
        self.config_dir = Path(self.temp_dir)
        
        # Create test configs
        self.configs = {
            'test1': self.config_dir / 'test1.yaml',
            'test2': self.config_dir / 'test2.yaml'
        }
        
        test_config = {
            'detector': {
                'model_type': 'detic',
                'device': 'cpu',
                'confidence_threshold': 0.5
            },
            'stream': {
                'camera_intrinsics': [500.0, 500.0, 320.0, 240.0],
                'gt_depth_scale': 1000.0
            }
        }
        
        for path in self.configs.values():
            with open(path, 'w') as f:
                yaml.dump(test_config, f)
                
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
        
    @patch('examples.benchmark_perception.setup_perception_pipeline')
    def test_pipeline_setup(self, mock_setup):
        """Test setting up multiple pipelines."""
        # Setup mock pipelines
        mock_pipeline = {
            'detector': Mock(),
            'stream': Mock()
        }
        mock_setup.return_value = mock_pipeline
        
        # Create benchmark runner
        benchmark = PerceptionBenchmark(self.configs)
        benchmark.setup_pipelines()
        
        # Verify pipelines were created
        self.assertEqual(len(benchmark.pipelines), 2)
        self.assertIn('test1', benchmark.pipelines)
        self.assertIn('test2', benchmark.pipelines)
        
        # Verify setup was called with correct paths
        mock_setup.assert_any_call(str(self.configs['test1']))
        mock_setup.assert_any_call(str(self.configs['test2']))
        
    @patch('cv2.VideoCapture')
    def test_benchmark_execution(self, mock_cv2):
        """Test benchmark execution and metrics collection."""
        # Setup mock video capture
        mock_cap = Mock()
        mock_cv2.return_value = mock_cap
        
        # Return 10 test frames
        mock_cap.read.side_effect = [
            (True, np.zeros((480, 640, 3))) for _ in range(10)
        ] + [(False, None)]
        
        # Setup mock pipeline
        mock_stream = Mock()
        mock_stream.process_frame.return_value = {
            'detections_2d': [Mock(), Mock()]  # 2 detections per frame
        }
        
        mock_pipeline = {
            'detector': Mock(),
            'stream': mock_stream
        }
        
        # Create benchmark runner with single config
        benchmark = PerceptionBenchmark({'test': self.configs['test1']})
        benchmark.pipelines = {'test': mock_pipeline}
        
        # Run benchmark
        benchmark.run_benchmark('test.mp4', num_frames=5)
        
        # Verify results
        self.assertEqual(len(benchmark.results), 1)
        result = benchmark.results[0]
        
        # Check metrics were computed
        self.assertIn('avg_fps', result)
        self.assertIn('min_fps', result)
        self.assertIn('max_fps', result)
        self.assertIn('avg_detections', result)
        self.assertIn('avg_memory_mb', result)
        self.assertIn('p95_latency_ms', result)
        
        # Verify detection count
        self.assertEqual(result['avg_detections'], 2.0)
        
    def test_cleanup(self):
        """Test pipeline cleanup."""
        # Setup mock pipelines
        mock_pipelines = {
            'test1': {
                'detector': Mock(),
                'stream': Mock()
            },
            'test2': {
                'detector': Mock(),
                'stream': Mock()
            }
        }
        
        # Create benchmark runner
        benchmark = PerceptionBenchmark(self.configs)
        benchmark.pipelines = mock_pipelines
        
        # Run cleanup
        benchmark.cleanup()
        
        # Verify cleanup was called
        for pipeline in mock_pipelines.values():
            pipeline['detector'].cleanup.assert_called_once()
            pipeline['stream'].cleanup.assert_called_once()
            
if __name__ == '__main__':
    unittest.main()