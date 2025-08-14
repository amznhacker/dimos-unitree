#!/usr/bin/env python3
"""Generate performance reports from benchmark results."""

import argparse
import json
import os
from datetime import datetime
from typing import Dict, Any, List
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

class PerformanceReport:
    """Generator for performance reports."""
    
    def __init__(self, results_dir: str, output_dir: str):
        """Initialize report generator.
        
        Args:
            results_dir: Directory containing benchmark results
            output_dir: Directory to save reports
        """
        self.results_dir = results_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def load_results(self) -> List[Dict[str, Any]]:
        """Load all benchmark results.
        
        Returns:
            List of benchmark results with timestamps
        """
        results = []
        for filename in sorted(os.listdir(self.results_dir)):
            if not filename.endswith('.json'):
                continue
                
            path = os.path.join(self.results_dir, filename)
            try:
                # Extract timestamp from filename (format: results_YYYYMMDD_HHMMSS.json)
                timestamp = datetime.strptime(
                    filename.replace('results_', '').replace('.json', ''),
                    '%Y%m%d_%H%M%S'
                )
                
                with open(path, 'r') as f:
                    data = json.load(f)
                    data['timestamp'] = timestamp
                    results.append(data)
                    
            except Exception as e:
                print(f"Error loading {path}: {e}")
                
        return results
        
    def generate_trend_plots(self, results: List[Dict[str, Any]], metric: str):
        """Generate trend plots for a metric.
        
        Args:
            results: List of benchmark results
            metric: Metric to plot
        """
        # Extract data
        data = []
        for result in results:
            timestamp = result['timestamp']
            for config, metrics in result.items():
                if config == 'timestamp':
                    continue
                if metric in metrics:
                    data.append({
                        'timestamp': timestamp,
                        'config': config,
                        'value': metrics[metric]
                    })
                    
        if not data:
            return
            
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Create plot
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=df, x='timestamp', y='value', hue='config')
        plt.title(f'{metric} Over Time')
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # Save plot
        plt.savefig(os.path.join(self.output_dir, f'{metric}_trend.png'))
        plt.close()
        
    def generate_comparison_plots(self, results: List[Dict[str, Any]], metric: str):
        """Generate comparison plots for a metric.
        
        Args:
            results: List of benchmark results
            metric: Metric to plot
        """
        # Get latest result
        if not results:
            return
        latest = results[-1]
        
        # Extract data
        data = []
        for config, metrics in latest.items():
            if config == 'timestamp':
                continue
            if metric in metrics:
                data.append({
                    'config': config,
                    'value': metrics[metric]
                })
                
        if not data:
            return
            
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Create plot
        plt.figure(figsize=(8, 6))
        sns.barplot(data=df, x='config', y='value')
        plt.title(f'{metric} by Configuration')
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # Save plot
        plt.savefig(os.path.join(self.output_dir, f'{metric}_comparison.png'))
        plt.close()
        
    def generate_html_report(self, results: List[Dict[str, Any]]):
        """Generate HTML report.
        
        Args:
            results: List of benchmark results
        """
        if not results:
            return
            
        latest = results[-1]
        
        # Generate HTML
        html = """
        <html>
        <head>
            <title>Perception Performance Report</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; }
                table { border-collapse: collapse; width: 100%; }
                th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
                th { background-color: #f2f2f2; }
                .plot { margin: 20px 0; }
                .metric { margin: 40px 0; }
            </style>
        </head>
        <body>
            <h1>Perception Performance Report</h1>
            <p>Generated on: {timestamp}</p>
            
            <h2>Latest Results</h2>
            <table>
                <tr>
                    <th>Configuration</th>
                    <th>FPS</th>
                    <th>Latency (ms)</th>
                    <th>Memory (MB)</th>
                </tr>
        """.format(timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        
        # Add results table
        for config, metrics in latest.items():
            if config == 'timestamp':
                continue
            html += """
                <tr>
                    <td>{config}</td>
                    <td>{fps:.1f}</td>
                    <td>{latency:.1f}</td>
                    <td>{memory:.0f}</td>
                </tr>
            """.format(
                config=config,
                fps=metrics.get('avg_fps', 0),
                latency=metrics.get('p95_latency_ms', 0),
                memory=metrics.get('avg_memory_mb', 0)
            )
            
        html += """
            </table>
            
            <div class="metric">
                <h2>FPS Trends</h2>
                <img class="plot" src="fps_trend.png">
                <img class="plot" src="fps_comparison.png">
            </div>
            
            <div class="metric">
                <h2>Latency Trends</h2>
                <img class="plot" src="latency_trend.png">
                <img class="plot" src="latency_comparison.png">
            </div>
            
            <div class="metric">
                <h2>Memory Usage Trends</h2>
                <img class="plot" src="memory_trend.png">
                <img class="plot" src="memory_comparison.png">
            </div>
        </body>
        </html>
        """
        
        # Save HTML report
        with open(os.path.join(self.output_dir, 'report.html'), 'w') as f:
            f.write(html)
            
    def generate_report(self):
        """Generate complete performance report."""
        # Load results
        results = self.load_results()
        if not results:
            print("No benchmark results found")
            return
            
        # Generate plots
        metrics = ['avg_fps', 'p95_latency_ms', 'avg_memory_mb']
        for metric in metrics:
            self.generate_trend_plots(results, metric)
            self.generate_comparison_plots(results, metric)
            
        # Generate HTML report
        self.generate_html_report(results)
        
        print(f"Report generated in {self.output_dir}")

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Generate performance reports"
    )
    parser.add_argument(
        "--results-dir",
        required=True,
        help="Directory containing benchmark results"
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to save reports"
    )
    args = parser.parse_args()
    
    try:
        report = PerformanceReport(args.results_dir, args.output_dir)
        report.generate_report()
        
    except Exception as e:
        print(f"Error generating report: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()