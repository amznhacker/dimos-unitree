"""Visualization tools for perception pipeline.

This script provides tools for visualizing perception pipeline outputs,
including object detections, tracking, and performance metrics.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
from typing import Dict, List, Any
import time

from examples.perception_pipeline import setup_perception_pipeline
from dimos.core.interfaces.perception import Detection2D, Detection3D

class PerceptionVisualizer:
    """Visualization tools for perception pipeline outputs."""
    
    def __init__(self, window_name: str = "Perception Pipeline"):
        """Initialize visualizer.
        
        Args:
            window_name: Name for visualization window
        """
        self.window_name = window_name
        self.colors = self._generate_colors(100)  # Pre-generate colors for tracks
        self.performance_history = {
            'fps': [],
            'detections': [],
            'latency': []
        }
        
    def _generate_colors(self, n: int) -> List[tuple]:
        """Generate distinct colors for visualization.
        
        Args:
            n: Number of colors to generate
            
        Returns:
            List of BGR color tuples
        """
        colors = []
        for i in range(n):
            # Use HSV color space for distinct colors
            hue = i / n * 360
            hsv = np.array([[[hue, 255, 255]]], dtype=np.uint8)
            bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            colors.append(tuple(map(int, bgr[0, 0])))
        return colors
        
    def draw_detections(self, frame: np.ndarray, detections: List[Detection2D]) -> np.ndarray:
        """Draw 2D detections on frame.
        
        Args:
            frame: Input frame
            detections: List of 2D detections
            
        Returns:
            Frame with visualizations
        """
        viz_frame = frame.copy()
        
        for det in detections:
            # Get color based on track ID or class
            color_idx = det.track_id if det.track_id is not None else hash(det.class_name)
            color = self.colors[color_idx % len(self.colors)]
            
            # Draw bounding box
            x1, y1, x2, y2 = map(int, det.bbox)
            cv2.rectangle(viz_frame, (x1, y1), (x2, y2), color, 2)
            
            # Add text
            text = f"{det.class_name}: {det.confidence:.2f}"
            if det.track_id is not None:
                text += f" ID:{det.track_id}"
                
            # Draw text background
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(
                viz_frame,
                (x1, y1 - text_size[1] - 5),
                (x1 + text_size[0], y1),
                color,
                -1
            )
            
            # Draw text
            cv2.putText(
                viz_frame,
                text,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )
            
        return viz_frame
        
    def draw_3d_detections(self, frame: np.ndarray, detections: List[Detection3D]) -> np.ndarray:
        """Draw 3D detections with position information.
        
        Args:
            frame: Input frame
            detections: List of 3D detections
            
        Returns:
            Frame with visualizations
        """
        viz_frame = frame.copy()
        
        for det in detections:
            color_idx = det.track_id if det.track_id is not None else hash(det.class_name)
            color = self.colors[color_idx % len(self.colors)]
            
            # Get 2D bbox from metadata
            if 'bbox' not in det.metadata:
                continue
            x1, y1, x2, y2 = map(int, det.metadata['bbox'])
            
            # Draw bounding box
            cv2.rectangle(viz_frame, (x1, y1), (x2, y2), color, 2)
            
            # Add text with 3D position
            pos = det.position
            text = f"{det.class_name}: {pos[0]:.1f}m, {pos[1]:.1f}m, {pos[2]:.1f}m"
            if det.track_id is not None:
                text += f" ID:{det.track_id}"
                
            # Draw text with background
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(
                viz_frame,
                (x1, y1 - text_size[1] - 5),
                (x1 + text_size[0], y1),
                color,
                -1
            )
            cv2.putText(
                viz_frame,
                text,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )
            
        return viz_frame
        
    def update_performance_metrics(self, frame_time: float, num_detections: int):
        """Update performance tracking metrics.
        
        Args:
            frame_time: Processing time for frame in seconds
            num_detections: Number of detections in frame
        """
        self.performance_history['fps'].append(1.0 / frame_time)
        self.performance_history['detections'].append(num_detections)
        self.performance_history['latency'].append(frame_time * 1000)  # Convert to ms
        
        # Keep last 100 frames of history
        max_history = 100
        if len(self.performance_history['fps']) > max_history:
            for key in self.performance_history:
                self.performance_history[key] = self.performance_history[key][-max_history:]
                
    def draw_performance_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw performance metrics overlay.
        
        Args:
            frame: Input frame
            
        Returns:
            Frame with performance overlay
        """
        viz_frame = frame.copy()
        
        # Compute metrics
        fps = np.mean(self.performance_history['fps'])
        latency = np.mean(self.performance_history['latency'])
        detections = np.mean(self.performance_history['detections'])
        
        # Draw metrics
        metrics = [
            f"FPS: {fps:.1f}",
            f"Latency: {latency:.1f}ms",
            f"Detections: {detections:.1f}"
        ]
        
        y = 30
        for text in metrics:
            cv2.putText(
                viz_frame,
                text,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )
            y += 25
            
        return viz_frame
        
    def plot_performance_history(self):
        """Plot performance metrics history."""
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8))
        
        # Plot FPS
        ax1.plot(self.performance_history['fps'])
        ax1.set_title('FPS History')
        ax1.set_ylabel('FPS')
        ax1.grid(True)
        
        # Plot latency
        ax2.plot(self.performance_history['latency'])
        ax2.set_title('Latency History')
        ax2.set_ylabel('Latency (ms)')
        ax2.grid(True)
        
        # Plot detection count
        ax3.plot(self.performance_history['detections'])
        ax3.set_title('Detection Count History')
        ax3.set_ylabel('Detections')
        ax3.grid(True)
        
        plt.tight_layout()
        plt.show()

def main():
    """Run perception visualization example."""
    parser = argparse.ArgumentParser(description="Visualize perception pipeline")
    parser.add_argument('--config', type=str, help="Path to config file")
    parser.add_argument('--video', type=str, help="Path to video file")
    parser.add_argument('--show-3d', action='store_true', help="Show 3D detection info")
    parser.add_argument('--save-video', type=str, help="Path to save output video")
    args = parser.parse_args()
    
    # Get project root
    root_dir = Path(__file__).parent.parent
    
    # Set up pipeline
    config_path = args.config or str(root_dir / 'dimos/perception/config/examples/default_config.yaml')
    pipeline = setup_perception_pipeline(config_path)
    
    # Set up video capture
    video_path = args.video or str(root_dir / 'assets/simple_demo.mp4')
    cap = cv2.VideoCapture(video_path)
    
    # Set up video writer if saving
    writer = None
    if args.save_video:
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(
            args.save_video,
            cv2.VideoWriter_fourcc(*'mp4v'),
            30,
            (frame_width, frame_height)
        )
    
    # Create visualizer
    visualizer = PerceptionVisualizer()
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # Process frame and measure time
            start_time = time.perf_counter()
            result = pipeline['stream'].process_frame({'frame': frame})
            frame_time = time.perf_counter() - start_time
            
            # Update metrics
            visualizer.update_performance_metrics(
                frame_time,
                len(result.get('detections_2d', []))
            )
            
            # Draw visualizations
            if args.show_3d and 'detections_3d' in result:
                viz_frame = visualizer.draw_3d_detections(
                    frame,
                    result['detections_3d']
                )
            else:
                viz_frame = visualizer.draw_detections(
                    frame,
                    result.get('detections_2d', [])
                )
                
            # Add performance overlay
            viz_frame = visualizer.draw_performance_overlay(viz_frame)
            
            # Display or save frame
            cv2.imshow(visualizer.window_name, viz_frame)
            if writer is not None:
                writer.write(viz_frame)
                
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        # Show performance plots
        visualizer.plot_performance_history()
        
    finally:
        # Clean up
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        
        pipeline['detector'].cleanup()
        pipeline['stream'].cleanup()

if __name__ == '__main__':
    main()