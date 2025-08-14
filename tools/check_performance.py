#!/usr/bin/env python3
"""Script to check for performance regressions in perception pipeline."""

import argparse
import json
import sys
from typing import Dict, Any

def load_json(path: str) -> Dict[str, Any]:
    """Load JSON file.
    
    Args:
        path: Path to JSON file
        
    Returns:
        Dictionary containing JSON data
    """
    with open(path, 'r') as f:
        return json.load(f)

def check_regression(results: Dict[str, Any],
                    baseline: Dict[str, Any],
                    threshold: float = 0.1) -> bool:
    """Check for performance regressions.
    
    Args:
        results: Current benchmark results
        baseline: Baseline benchmark results
        threshold: Maximum allowed regression (0.1 = 10%)
        
    Returns:
        True if no significant regressions found
    """
    regressions = []
    
    # Check each configuration
    for config_name, config_results in results.items():
        if config_name not in baseline:
            print(f"Warning: No baseline for config {config_name}")
            continue
            
        base = baseline[config_name]
        
        # Check FPS regression
        fps_regression = (base['avg_fps'] - config_results['avg_fps']) / base['avg_fps']
        if fps_regression > threshold:
            regressions.append(
                f"{config_name} FPS regression: {fps_regression:.1%} "
                f"({config_results['avg_fps']:.1f} vs baseline {base['avg_fps']:.1f})"
            )
            
        # Check latency regression
        latency_regression = (config_results['p95_latency_ms'] - base['p95_latency_ms']) / base['p95_latency_ms']
        if latency_regression > threshold:
            regressions.append(
                f"{config_name} latency regression: {latency_regression:.1%} "
                f"({config_results['p95_latency_ms']:.1f}ms vs baseline {base['p95_latency_ms']:.1f}ms)"
            )
            
        # Check memory regression
        memory_regression = (config_results['avg_memory_mb'] - base['avg_memory_mb']) / base['avg_memory_mb']
        if memory_regression > threshold:
            regressions.append(
                f"{config_name} memory regression: {memory_regression:.1%} "
                f"({config_results['avg_memory_mb']:.0f}MB vs baseline {base['avg_memory_mb']:.0f}MB)"
            )
            
        # Check detection accuracy if available
        if 'detection_accuracy' in config_results and 'detection_accuracy' in base:
            acc_regression = (base['detection_accuracy'] - config_results['detection_accuracy'])
            if acc_regression > threshold:
                regressions.append(
                    f"{config_name} accuracy regression: {acc_regression:.1%} "
                    f"({config_results['detection_accuracy']:.3f} vs baseline {base['detection_accuracy']:.3f})"
                )
                
    # Print results
    if regressions:
        print("Performance regressions found:")
        for reg in regressions:
            print(f"  - {reg}")
        return False
    else:
        print("No significant performance regressions found")
        return True

def save_baseline(results: Dict[str, Any], path: str):
    """Save current results as new baseline.
    
    Args:
        results: Benchmark results to save
        path: Path to save baseline file
    """
    with open(path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved new baseline to {path}")

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Check for performance regressions"
    )
    parser.add_argument(
        "--results",
        required=True,
        help="Path to current benchmark results JSON"
    )
    parser.add_argument(
        "--baseline",
        required=True,
        help="Path to baseline results JSON"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.1,
        help="Maximum allowed regression (default: 0.1 = 10%%)"
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Update baseline with current results"
    )
    args = parser.parse_args()
    
    try:
        # Load results
        results = load_json(args.results)
        baseline = load_json(args.baseline)
        
        # Check for regressions
        passed = check_regression(results, baseline, args.threshold)
        
        # Update baseline if requested and tests passed
        if args.update_baseline and passed:
            save_baseline(results, args.baseline)
            
        if not passed:
            sys.exit(1)
            
    except Exception as e:
        print(f"Error checking performance: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()