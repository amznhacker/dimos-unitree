"""Navigation skill implementation.

This module provides an example implementation of a navigation skill using
the base skill interfaces.
"""

import time
from typing import Dict, Any, Optional
from threading import Thread, Event

from dimos.core.skills.base import BaseSkill
from dimos.core.interfaces.skills import SkillStatus, SkillParameterError
from dimos.robot.ros_control import ROSControl

class NavigateToSkill(BaseSkill):
    """A skill for navigating the robot to a target position."""
    
    def __init__(self, ros_control: ROSControl):
        """Initialize the navigation skill.
        
        Args:
            ros_control: ROS control interface for robot movement
        """
        super().__init__(
            name="navigate_to",
            description="Navigate the robot to a specified target position"
        )
        self.ros_control = ros_control
        self._cancel_event = Event()
        
    def get_parameters_spec(self) -> Dict[str, Dict[str, Any]]:
        """Get specification of required and optional parameters.
        
        Returns:
            Parameter specification dictionary
        """
        return {
            "target_position": {
                "type": list,
                "required": True,
                "description": "Target position as [x, y, z] in meters"
            },
            "max_speed": {
                "type": float,
                "required": False,
                "default": 0.5,
                "description": "Maximum movement speed in m/s"
            },
            "tolerance": {
                "type": float,
                "required": False,
                "default": 0.1,
                "description": "Position tolerance in meters"
            }
        }
        
    def execute(self, parameters: Dict[str, Any]) -> bool:
        """Execute the navigation skill.
        
        Args:
            parameters: Dictionary containing:
                - target_position: [x, y, z] target position
                - max_speed: (optional) maximum speed
                - tolerance: (optional) position tolerance
                
        Returns:
            bool: True if execution started successfully
            
        Raises:
            SkillParameterError: If parameters are invalid
            RuntimeError: If execution fails to start
        """
        # Validate parameters
        self._validate_parameters(parameters)
        target = parameters["target_position"]
        if len(target) != 3:
            raise SkillParameterError("target_position must be [x, y, z]")
            
        max_speed = parameters.get("max_speed", 0.5)
        tolerance = parameters.get("tolerance", 0.1)
        
        # Reset cancel event
        self._cancel_event.clear()
        
        # Start execution in separate thread
        self._execution_thread = Thread(
            target=self._execute_navigation,
            args=(target, max_speed, tolerance),
            daemon=True
        )
        self._execution_thread.start()
        
        return True
        
    def _execute_navigation(self, target: list, max_speed: float, tolerance: float):
        """Internal method to execute navigation in separate thread.
        
        Args:
            target: [x, y, z] target position
            max_speed: Maximum movement speed
            tolerance: Position tolerance
        """
        try:
            self._update_status(
                SkillStatus.RUNNING,
                0.0,
                "Starting navigation"
            )
            
            # Get initial position
            current = self.ros_control.get_position()
            if current is None:
                raise RuntimeError("Failed to get current position")
                
            # Calculate total distance
            total_distance = sum((t - c) ** 2 for t, c in zip(target, current)) ** 0.5
            
            while not self._cancel_event.is_set():
                # Get current position
                current = self.ros_control.get_position()
                if current is None:
                    raise RuntimeError("Failed to get current position")
                    
                # Calculate remaining distance
                remaining = sum((t - c) ** 2 for t, c in zip(target, current)) ** 0.5
                
                # Update progress
                progress = 1.0 - (remaining / total_distance)
                self._update_status(
                    SkillStatus.RUNNING,
                    progress,
                    f"Moving to target, {remaining:.2f}m remaining"
                )
                
                # Check if we've reached the target
                if remaining <= tolerance:
                    self._update_status(
                        SkillStatus.COMPLETED,
                        1.0,
                        "Reached target position"
                    )
                    return
                    
                # Calculate movement vector
                direction = [(t - c) for t, c in zip(target, current)]
                magnitude = sum(d ** 2 for d in direction) ** 0.5
                normalized = [d / magnitude for d in direction]
                
                # Move toward target
                velocity = [n * max_speed for n in normalized]
                self.ros_control.move_vel(
                    x=velocity[0],
                    y=velocity[1],
                    yaw=0.0,  # Could add rotation control here
                    duration=0.1  # Short duration for frequent updates
                )
                
                time.sleep(0.05)  # Small sleep to prevent CPU thrashing
                
        except Exception as e:
            self._update_status(
                SkillStatus.FAILED,
                0.0,
                "Navigation failed",
                str(e)
            )
            
    def cancel(self) -> bool:
        """Cancel navigation.
        
        Returns:
            bool: True if cancellation was successful
        """
        self._cancel_event.set()
        if self._execution_thread:
            self._execution_thread.join(timeout=1.0)
        return super().cancel()