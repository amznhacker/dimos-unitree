"""Core skill interfaces for DIMOS.

This module defines the fundamental interfaces for robot skills and skill management,
providing a standardized way to define and execute robot capabilities.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Any

class SkillStatus(Enum):
    """Possible states of a skill's execution."""
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

@dataclass
class SkillProgress:
    """Represents the current progress of a skill's execution."""
    status: SkillStatus
    progress: float  # 0.0 to 1.0
    message: str
    error: Optional[str] = None
    details: Optional[Dict[str, Any]] = None

class SkillInterface(ABC):
    """Base interface for all robot skills.
    
    This interface defines the standard contract that all skills must implement,
    ensuring consistent behavior across different skill implementations.
    """
    
    @abstractmethod
    def execute(self, parameters: Dict[str, Any]) -> bool:
        """Execute the skill with given parameters.
        
        Args:
            parameters: Dictionary of parameters needed for skill execution
            
        Returns:
            bool: True if execution started successfully
            
        Raises:
            ValueError: If required parameters are missing or invalid
            RuntimeError: If skill execution fails to start
        """
        pass
    
    @abstractmethod
    def get_status(self) -> SkillProgress:
        """Get current execution status and progress.
        
        Returns:
            SkillProgress: Current status and progress information
        """
        pass
    
    @abstractmethod
    def cancel(self) -> bool:
        """Cancel skill execution.
        
        Returns:
            bool: True if cancellation was successful
        """
        pass
    
    @abstractmethod
    def get_parameters_spec(self) -> Dict[str, Dict[str, Any]]:
        """Get specification of required and optional parameters.
        
        Returns:
            Dictionary describing parameter specifications:
            {
                "param_name": {
                    "type": parameter_type,
                    "required": bool,
                    "default": default_value,
                    "description": parameter_description
                }
            }
        """
        pass

class SkillLibraryInterface(ABC):
    """Interface for managing and accessing robot skills.
    
    This interface provides methods for registering, retrieving, and managing
    robot skills in a centralized way.
    """
    
    @abstractmethod
    def register_skill(self, skill_name: str, skill: SkillInterface) -> bool:
        """Register a new skill.
        
        Args:
            skill_name: Unique identifier for the skill
            skill: Skill implementation
            
        Returns:
            bool: True if registration was successful
            
        Raises:
            ValueError: If skill_name is already registered
            TypeError: If skill doesn't implement SkillInterface
        """
        pass
    
    @abstractmethod
    def unregister_skill(self, skill_name: str) -> bool:
        """Unregister a skill.
        
        Args:
            skill_name: Name of skill to unregister
            
        Returns:
            bool: True if skill was unregistered
        """
        pass
    
    @abstractmethod
    def get_skill(self, skill_name: str) -> Optional[SkillInterface]:
        """Get a registered skill by name.
        
        Args:
            skill_name: Name of skill to retrieve
            
        Returns:
            SkillInterface if found, None otherwise
        """
        pass
    
    @abstractmethod
    def list_skills(self) -> List[str]:
        """List all available skills.
        
        Returns:
            List of registered skill names
        """
        pass
    
    @abstractmethod
    def get_skill_info(self, skill_name: str) -> Optional[Dict[str, Any]]:
        """Get detailed information about a skill.
        
        Args:
            skill_name: Name of skill to get info for
            
        Returns:
            Dictionary containing skill information if found:
            {
                "name": skill_name,
                "parameters": parameter_spec_dict,
                "description": skill_description,
                "status": current_status
            }
        """
        pass

class SkillExecutionError(Exception):
    """Base exception for skill execution errors."""
    pass

class SkillParameterError(SkillExecutionError):
    """Exception raised for invalid skill parameters."""
    pass

class SkillNotFoundError(SkillExecutionError):
    """Exception raised when attempting to use a non-existent skill."""
    pass

class SkillCancellationError(SkillExecutionError):
    """Exception raised when skill cancellation fails."""
    pass