"""Unit tests for the performance monitoring alert system."""

import pytest
import yaml
import time
from pathlib import Path
from unittest.mock import Mock, patch, mock_open
from datetime import datetime, timedelta

from dimos.perception.monitoring.alerts import (
    AlertCondition,
    AlertRule,
    AlertManager,
    LoggingHandler,
    MetricsDBHandler
)

@pytest.fixture
def sample_config():
    """Sample alert configuration for testing."""
    return {
        "settings": {
            "enabled": True,
            "log_level": "WARNING",
            "notification_cooldown": 30
        },
        "rules": [
            {
                "name": "Low FPS",
                "description": "Frame rate below threshold",
                "metric": "fps",
                "condition": "< 15.0",
                "severity": "warning",
                "handlers": ["logging"]
            },
            {
                "name": "Critical Performance",
                "description": "Multiple performance issues",
                "conditions": [
                    {"metric": "fps", "operator": "<", "value": 10.0},
                    {"metric": "latency_ms", "operator": ">", "value": 200.0}
                ],
                "severity": "critical",
                "handlers": ["logging", "metrics_db"]
            }
        ],
        "handlers": {
            "logging": {
                "enabled": True,
                "format": "[{severity}] {message}"
            },
            "metrics_db": {
                "enabled": True,
                "connection": "sqlite:///test.db"
            }
        }
    }

@pytest.fixture
def mock_config_file(sample_config, tmp_path):
    """Create a temporary config file."""
    config_file = tmp_path / "test_alerts_config.yaml"
    with open(config_file, 'w') as f:
        yaml.dump(sample_config, f)
    return str(config_file)

def test_alert_condition_evaluation():
    """Test alert condition evaluation logic."""
    conditions = [
        (AlertCondition("fps", "<", 15.0), 10.0, True),
        (AlertCondition("fps", "<", 15.0), 20.0, False),
        (AlertCondition("memory_mb", ">", 1000.0), 1500.0, True),
        (AlertCondition("latency_ms", "==", 100.0), 100.0, True),
        (AlertCondition("gpu_util", ">=", 90.0), 85.0, False)
    ]
    
    for condition, value, expected in conditions:
        assert condition.evaluate(value) == expected

def test_alert_rule_triggering():
    """Test alert rule triggering logic."""
    rule = AlertRule(
        name="Test Rule",
        description="Test Description",
        conditions=[
            AlertCondition("fps", "<", 15.0),
            AlertCondition("latency_ms", ">", 100.0)
        ],
        severity="warning",
        handlers=["logging"]
    )
    
    # Should trigger
    metrics = {"fps": 10.0, "latency_ms": 150.0}
    assert rule.should_trigger(metrics, cooldown=30)
    
    # Should not trigger - one condition not met
    metrics = {"fps": 20.0, "latency_ms": 150.0}
    assert not rule.should_trigger(metrics, cooldown=30)
    
    # Test cooldown
    rule.last_triggered = datetime.now()
    metrics = {"fps": 10.0, "latency_ms": 150.0}
    assert not rule.should_trigger(metrics, cooldown=30)
    
    # Should trigger after cooldown
    rule.last_triggered = datetime.now() - timedelta(seconds=31)
    assert rule.should_trigger(metrics, cooldown=30)

def test_logging_handler():
    """Test logging handler functionality."""
    config = {"format": "[{severity}] {message} (value: {fps:.1f})"}
    handler = LoggingHandler(config)
    
    rule = AlertRule(
        name="Test Rule",
        description="Test alert",
        conditions=[AlertCondition("fps", "<", 15.0)],
        severity="warning",
        handlers=["logging"]
    )
    
    metrics = {"fps": 10.0}
    
    with patch('logging.Logger.warning') as mock_warning:
        handler.handle(rule, metrics)
        mock_warning.assert_called_once()
        
def test_alert_manager_initialization(mock_config_file):
    """Test alert manager initialization with config file."""
    manager = AlertManager(mock_config_file)
    
    assert len(manager.rules) == 2
    assert len(manager.handlers) == 2
    assert "logging" in manager.handlers
    assert "metrics_db" in manager.handlers

def test_alert_manager_check_alerts(mock_config_file):
    """Test alert checking functionality."""
    manager = AlertManager(mock_config_file)
    
    # Should trigger low FPS alert
    metrics = {
        "fps": 10.0,
        "latency_ms": 50.0,
        "memory_mb": 1000.0
    }
    
    with patch('logging.Logger.warning') as mock_warning:
        manager.check_alerts(metrics)
        assert mock_warning.called
        
    # Should not trigger (FPS above threshold)
    metrics["fps"] = 20.0
    with patch('logging.Logger.warning') as mock_warning:
        manager.check_alerts(metrics)
        assert not mock_warning.called

def test_alert_manager_missing_config():
    """Test alert manager behavior with missing config."""
    with patch('logging.Logger.warning') as mock_warning:
        manager = AlertManager("nonexistent_config.yaml")
        assert len(manager.rules) == 0
        assert mock_warning.called

def test_alert_manager_invalid_handler():
    """Test handling of invalid alert handlers."""
    manager = AlertManager(mock_config_file)
    
    # Add rule with non-existent handler
    rule = AlertRule(
        name="Invalid Handler Rule",
        description="Test",
        conditions=[AlertCondition("fps", "<", 15.0)],
        severity="warning",
        handlers=["nonexistent_handler"]
    )
    manager.rules.append(rule)
    
    # Should not raise exception
    metrics = {"fps": 10.0}
    manager.check_alerts(metrics)

def test_metrics_db_handler():
    """Test metrics database handler."""
    config = {"connection": "sqlite:///test.db"}
    handler = MetricsDBHandler(config)
    
    rule = AlertRule(
        name="Test Rule",
        description="Test alert",
        conditions=[AlertCondition("fps", "<", 15.0)],
        severity="warning",
        handlers=["metrics_db"]
    )
    
    metrics = {"fps": 10.0}
    
    # Should not raise exception
    handler.handle(rule, metrics)

def test_alert_manager_cooldown(mock_config_file):
    """Test alert cooldown functionality."""
    manager = AlertManager(mock_config_file)
    
    metrics = {"fps": 10.0, "latency_ms": 250.0}
    
    # First alert should trigger
    with patch('logging.Logger.warning') as mock_warning:
        manager.check_alerts(metrics)
        assert mock_warning.called
        
    # Second alert should not trigger (within cooldown)
    with patch('logging.Logger.warning') as mock_warning:
        manager.check_alerts(metrics)
        assert not mock_warning.called
        
    # Wait for cooldown
    time.sleep(0.1)  # Simulate time passing
    for rule in manager.rules:
        rule.last_triggered = datetime.now() - timedelta(seconds=31)
        
    # Alert should trigger again
    with patch('logging.Logger.warning') as mock_warning:
        manager.check_alerts(metrics)
        assert mock_warning.called