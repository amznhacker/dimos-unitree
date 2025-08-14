"""Base implementations for the skills system.

This module provides base implementations of the skill interfaces that can be
extended by concrete implementations.
"""

from typing import Dict, List, Optional, Any
from threading import Lock

from dimos.core.interfaces.skills import (
    SkillInterface,
    SkillLibraryInterface,
    SkillNotFoundError,
    SkillParameterError,
    SkillStatus,
    SkillProgress
)

class BaseSkillLibrary(SkillLibraryInterface):
    """Base implementation of SkillLibraryInterface.
    
    This class provides a thread-safe implementation of the basic skill library
    functionality that can be extended by specific implementations.
    """
    
    def __init__(self):
        """Initialize the skill library."""
        self._skills: Dict[str, SkillInterface] = {}
        self._lock = Lock()
        self._skill_metadata: Dict[str, Dict[str, Any]] = {}
    
    def register_skill(self, skill_name: str, skill: SkillInterface) -> bool:
        """Register a new skill.
        
        Thread-safe implementation of skill registration that validates the
        skill interface and prevents duplicate registrations.
        
        Args:
            skill_name: Unique identifier for the skill
            skill: Skill implementation
            
        Returns:
            bool: True if registration was successful
            
        Raises:
            ValueError: If skill_name is already registered
            TypeError: If skill doesn't implement SkillInterface
        """
        if not isinstance(skill, SkillInterface):
            raise TypeError("Skill must implement SkillInterface")
            
        with self._lock:
            if skill_name in self._skills:
                raise ValueError(f"Skill '{skill_name}' is already registered")
                
            self._skills[skill_name] = skill
            self._skill_metadata[skill_name] = {
                "name": skill_name,
                "parameters": skill.get_parameters_spec(),
                "status": skill.get_status()
            }
            
        return True
    
    def unregister_skill(self, skill_name: str) -> bool:
        """Unregister a skill.
        
        Thread-safe implementation of skill removal.
        
        Args:
            skill_name: Name of skill to unregister
            
        Returns:
            bool: True if skill was unregistered
        """
        with self._lock:
            if skill_name in self._skills:
                del self._skills[skill_name]
                del self._skill_metadata[skill_name]
                return True
        return False
    
    def get_skill(self, skill_name: str) -> Optional[SkillInterface]:
        """Get a registered skill by name.
        
        Thread-safe skill retrieval.
        
        Args:
            skill_name: Name of skill to retrieve
            
        Returns:
            SkillInterface if found, None otherwise
        """
        with self._lock:
            return self._skills.get(skill_name)
    
    def list_skills(self) -> List[str]:
        """List all available skills.
        
        Thread-safe skill listing.
        
        Returns:
            List of registered skill names
        """
        with self._lock:
            return list(self._skills.keys())
    
    def get_skill_info(self, skill_name: str) -> Optional[Dict[str, Any]]:
        """Get detailed information about a skill.
        
        Thread-safe skill information retrieval that includes current status.
        
        Args:
            skill_name: Name of skill to get info for
            
        Returns:
            Dictionary containing skill information if found
        """
        with self._lock:
            if skill_name not in self._skills:
                return None
                
            # Update status before returning
            skill = self._skills[skill_name]
            self._skill_metadata[skill_name]["status"] = skill.get_status()
            return self._skill_metadata[skill_name].copy()

class BaseSkill(SkillInterface):
    """Base implementation of SkillInterface.
    
    This class provides common functionality for skills, reducing boilerplate
    in concrete implementations.
    """
    
    def __init__(self, name: str, description: str):
        """Initialize the base skill.
        
        Args:
            name: Name of the skill
            description: Description of what the skill does
        """
        self.name = name
        self.description = description
        self._status = SkillStatus.IDLE
        self._progress = 0.0
        self._message = ""
        self._error = None
        self._lock = Lock()
        self._execution_thread: Optional[Thread] = None
    
    def get_status(self) -> SkillProgress:
        """Get current execution status and progress.
        
        Thread-safe status retrieval.
        
        Returns:
            SkillProgress: Current status and progress information
        """
        with self._lock:
            return SkillProgress(
                status=self._status,
                progress=self._progress,
                message=self._message,
                error=self._error
            )
    
    def _update_status(self, status: SkillStatus, progress: float, 
                      message: str, error: Optional[str] = None):
        """Update skill status information.
        
        Thread-safe status update.
        
        Args:
            status: New status
            progress: New progress value (0.0 to 1.0)
            message: Status message
            error: Optional error message
        """
        with self._lock:
            self._status = status
            self._progress = max(0.0, min(1.0, progress))
            self._message = message
            self._error = error
    
    def cancel(self) -> bool:
        """Cancel skill execution.
        
        Base implementation that sets status to CANCELLED.
        Subclasses should override this to implement proper cancellation.
        
        Returns:
            bool: True if cancellation was successful
        """
        with self._lock:
            if self._status == SkillStatus.RUNNING:
                self._update_status(
                    SkillStatus.CANCELLED,
                    self._progress,
                    "Skill execution cancelled",
                    None
                )
                return True
        return False
    
    def _validate_parameters(self, parameters: Dict[str, Any]):
        """Validate parameters against specification.
        
        Args:
            parameters: Parameters to validate
            
        Raises:
            SkillParameterError: If parameters are invalid
        """
        spec = self.get_parameters_spec()
        
        # Check required parameters
        for param_name, param_spec in spec.items():
            if param_spec.get("required", False):
                if param_name not in parameters:
                    raise SkillParameterError(
                        f"Required parameter '{param_name}' is missing"
                    )
                    
        # Validate parameter types
        for param_name, value in parameters.items():
            if param_name in spec:
                expected_type = spec[param_name]["type"]
                if not isinstance(value, expected_type):
                    raise SkillParameterError(
                        f"Parameter '{param_name}' must be of type {expected_type.__name__}"
                    )