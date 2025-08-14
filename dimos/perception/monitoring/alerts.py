"""Alert configuration and handling for performance monitoring."""

import os
import yaml
import logging
import operator
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from dimos.utils.logging_config import setup_logger

logger = setup_logger("dimos.perception.monitoring.alerts")

@dataclass
class AlertCondition:
    """Represents a single alert condition."""
    metric: str
    operator: str
    value: float
    
    def evaluate(self, metric_value: float) -> bool:
        """Evaluate if condition is met."""
        op = {
            "<": operator.lt,
            "<=": operator.le,
            ">": operator.gt,
            ">=": operator.ge,
            "==": operator.eq,
            "!=": operator.ne
        }[self.operator]
        
        return op(metric_value, self.value)

@dataclass
class AlertRule:
    """Represents an alert rule with conditions and handlers."""
    name: str
    description: str
    conditions: List[AlertCondition]
    severity: str
    handlers: List[str]
    last_triggered: Optional[datetime] = None
    
    def should_trigger(self, metrics: Dict[str, float], cooldown: int) -> bool:
        """Check if alert should trigger based on conditions and cooldown."""
        if self.last_triggered:
            if datetime.now() - self.last_triggered < timedelta(seconds=cooldown):
                return False
                
        return all(
            condition.evaluate(metrics[condition.metric])
            for condition in self.conditions
        )

class AlertHandler:
    """Base class for alert handlers."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize handler with config."""
        self.config = config
        
    def handle(self, alert: AlertRule, metrics: Dict[str, float]):
        """Handle an alert."""
        raise NotImplementedError

class LoggingHandler(AlertHandler):
    """Handler that logs alerts."""
    
    def handle(self, alert: AlertRule, metrics: Dict[str, float]):
        """Log alert with configured format."""
        format_str = self.config.get("format", "[{severity}] {message}")
        
        # Get relevant metric values
        metric_values = {
            condition.metric: metrics[condition.metric]
            for condition in alert.conditions
        }
        
        # Format message
        message = format_str.format(
            severity=alert.severity.upper(),
            message=alert.description,
            **metric_values
        )
        
        # Log at appropriate level
        level = getattr(logging, alert.severity.upper(), logging.WARNING)
        logger.log(level, message)

class MetricsDBHandler(AlertHandler):
    """Handler that stores alerts in a database."""
    
    def handle(self, alert: AlertRule, metrics: Dict[str, float]):
        """Store alert in database."""
        # Implementation would go here
        # This is a placeholder for the database storage logic
        pass

class AlertManager:
    """Manages alert configuration and handling."""
    
    def __init__(self, config_path: str):
        """Initialize alert manager with config file."""
        self.config = self._load_config(config_path)
        self.rules = self._setup_rules()
        self.handlers = self._setup_handlers()
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load alert configuration from YAML file."""
        if not os.path.exists(config_path):
            logger.warning(f"Alert config not found at {config_path}, using defaults")
            return {}
            
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
            
    def _setup_rules(self) -> List[AlertRule]:
        """Set up alert rules from config."""
        rules = []
        
        for rule_config in self.config.get("rules", []):
            # Handle single condition rules
            if "metric" in rule_config:
                condition = AlertCondition(
                    metric=rule_config["metric"],
                    operator=rule_config["condition"].split()[0],
                    value=float(rule_config["condition"].split()[1])
                )
                conditions = [condition]
            # Handle multiple condition rules
            else:
                conditions = [
                    AlertCondition(**cond)
                    for cond in rule_config.get("conditions", [])
                ]
                
            rule = AlertRule(
                name=rule_config["name"],
                description=rule_config["description"],
                conditions=conditions,
                severity=rule_config["severity"],
                handlers=rule_config["handlers"]
            )
            rules.append(rule)
            
        return rules
        
    def _setup_handlers(self) -> Dict[str, AlertHandler]:
        """Set up alert handlers from config."""
        handlers = {}
        handler_configs = self.config.get("handlers", {})
        
        # Set up logging handler
        if handler_configs.get("logging", {}).get("enabled", True):
            handlers["logging"] = LoggingHandler(handler_configs["logging"])
            
        # Set up metrics DB handler
        if handler_configs.get("metrics_db", {}).get("enabled", True):
            handlers["metrics_db"] = MetricsDBHandler(handler_configs["metrics_db"])
            
        return handlers
        
    def check_alerts(self, metrics: Dict[str, float]):
        """Check all alert rules against current metrics."""
        cooldown = self.config.get("settings", {}).get("notification_cooldown", 60)
        
        for rule in self.rules:
            if rule.should_trigger(metrics, cooldown):
                self._handle_alert(rule, metrics)
                rule.last_triggered = datetime.now()
                
    def _handle_alert(self, rule: AlertRule, metrics: Dict[str, float]):
        """Handle a triggered alert using configured handlers."""
        for handler_name in rule.handlers:
            if handler_name in self.handlers:
                try:
                    self.handlers[handler_name].handle(rule, metrics)
                except Exception as e:
                    logger.error(f"Error in alert handler {handler_name}: {e}")