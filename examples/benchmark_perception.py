"""Benchmark perception pipeline performance.

This script runs performance benchmarks on different perception configurations
to help users understand performance characteristics and tradeoffs.
"""

import time
import argparse
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, Any
import pandas as pd
from tabulate import tabulate

from examples.perception_pipeline import setup_perception_pipeline
from dimos.perception.config.perception_config import PerceptionConfigManager

class PerceptionBenchmark:
    """Benchmark runner for perception pipeline."""
    
    def __init__(self, config_paths: Dict[str, str]):
        """Initialize benchmark runner.
        
        Args:
            config_paths: Dictionary mapping config names to file paths
        """
        self.config_paths = config_paths
        self.pipelines = {}
        self.results = []
        
    def setup_pipelines(self):
        """Set up perception pipelines for each configuration."""
        for name, path in self.config_paths.items():
            try:
                pipeline = setup_perception_pipeline(path)
                self.pipelines[name] = pipeline
            except Exception as e:
                print(f"Error setting up pipeline {name}: {e}")
                
    def run_benchmark(self, video_path: str, num_frames: int = 100):
        """Run benchmarks on video input.
        
        Args:
            video_path: Path to video file
            num_frames: Number of frames to process
        """
        cap = cv2.VideoCapture(video_path)
        
        for name, pipeline in self.pipelines.items():
            print(f"\nBenchmarking {name}...")
            
            # Reset video
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            
            # Warmup
            for _ in range(10):
                ret, frame = cap.read()
                if ret:
                    pipeline['stream'].process_frame({'frame': frame})
                    
            # Benchmark metrics
            frame_times = []
            detection_counts = []
            memory_usage = []
            
            for _ in range(num_frames):
                ret, frame = cap.read()
                if not ret:
                    break
                    
                # Process frame and measure time
                start_time = time.perf_counter()
                result = pipeline['stream'].process_frame({'frame': frame})
                frame_time = time.perf_counter() - start_time
                
                frame_times.append(frame_time)
                detection_counts.append(len(result.get('detections_2d', [])))
                
                # Get memory usage
                try:
                    import psutil
                    process = psutil.Process()
                    memory_usage.append(process.memory_info().rss / 1024 / 1024)  # MB
                except ImportError:
                    memory_usage.append(0)
                    
            # Compute metrics
            metrics = {
                'config': name,
                'avg_fps': 1.0 / np.mean(frame_times),
                'min_fps': 1.0 / np.max(frame_times),
                'max_fps': 1.0 / np.min(frame_times),
                'avg_detections': np.mean(detection_counts),
                'avg_memory_mb': np.mean(memory_usage),
                'p95_latency_ms': np.percentile(frame_times, 95) * 1000
            }
            
            self.results.append(metrics)
            
        cap.release()
        
    def print_results(self):
        """Print benchmark results in table format."""
        if not self.results:
            print("No benchmark results available")
            return
            
        # Convert results to DataFrame
        df = pd.DataFrame(self.results)
        
        # Format metrics
        df['avg_fps'] = df['avg_fps'].round(1)
        df['min_fps'] = df['min_fps'].round(1)
        df['max_fps'] = df['max_fps'].round(1)
        df['avg_detections'] = df['avg_detections'].round(1)
        df['avg_memory_mb'] = df['avg_memory_mb'].round(0)
        df['p95_latency_ms'] = df['p95_latency_ms'].round(1)
        
        # Print table
        print("\nPerception Pipeline Benchmark Results:")
        print(tabulate(df, headers='keys', tablefmt='grid', showindex=False))
        
    def cleanup(self):
        """Clean up pipeline resources."""
        for pipeline in self.pipelines.values():
            pipeline['detector'].cleanup()
            pipeline['stream'].cleanup()

def main():
    """Run perception benchmarks."""
    parser = argparse.ArgumentParser(description="Run perception pipeline benchmarks")
    parser.add_argument('--video', type=str, help="Path to video file")
    parser.add_argument('--frames', type=int, default=100, help="Number of frames to process")
    args = parser.parse_args()
    
    # Get project root
    root_dir = Path(__file__).parent.parent
    
    # Define configurations to benchmark
    config_paths = {
        'default': str(root_dir / 'dimos/perception/config/examples/default_config.yaml'),
        'high_performance': str(root_dir / 'dimos/perception/config/examples/high_performance_config.yaml'),
        'person_tracking': str(root_dir / 'dimos/perception/config/examples/person_tracking_config.yaml')
    }
    
    # Set up benchmark runner
    benchmark = PerceptionBenchmark(config_paths)
    
    try:
        # Run benchmarks
        print("Setting up perception pipelines...")
        benchmark.setup_pipelines()
        
        video_path = args.video or str(root_dir / 'assets/simple_demo.mp4')
        if not Path(video_path).exists():
            print(f"Video file not found: {video_path}")
            return
            
        print(f"\nRunning benchmarks on {args.frames} frames...")
        benchmark.run_benchmark(video_path, args.frames)
        
        # Print results
        benchmark.print_results()
        
    finally:
        # Clean up
        benchmark.cleanup()

if __name__ == '__main__':
    main()