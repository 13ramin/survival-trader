"""Configuration loader for Survival Trader"""
import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional


class ConfigLoader:
    _instance = None
    _config = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._config is None:
            self.load()

    def load(self, config_path: Optional[str] = None) -> Dict[str, Any]:
        if config_path is None:
            config_path = Path(__file__).parent / "config.yaml"

        with open(config_path, 'r') as f:
            self._config = yaml.safe_load(f)

        # Resolve environment variables
        self._config = self._resolve_env_vars(self._config)
        return self._config

    def _resolve_env_vars(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: self._resolve_env_vars(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._resolve_env_vars(item) for item in obj]
        elif isinstance(obj, str) and obj.startswith("${") and obj.endswith("}"):
            env_var = obj[2:-1]
            return os.environ.get(env_var, obj)
        return obj

    def get(self, key: str, default: Any = None) -> Any:
        if self._config is None:
            self.load()

        keys = key.split('.')
        value = self._config
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default
            if value is None:
                return default
        return value

    def get_section(self, section: str) -> Dict[str, Any]:
        if self._config is None:
            self.load()
        return self._config.get(section, {})

    @property
    def config(self) -> Dict[str, Any]:
        if self._config is None:
            self.load()
        return self._config


# Global instance
config = ConfigLoader()