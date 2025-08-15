import yaml
import os
from typing import Dict, Any

class ConfigLoader:
    def __init__(self, config_path: str = None):
        if config_path is None:
            # Default to package config
            import os
            package_dir = os.path.dirname(os.path.dirname(__file__))
            config_path = os.path.join(package_dir, "configs", "config.yaml")
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file with defaults."""
        default_config = {
            "model": {
                "type": "dinov2_vitb14",
                "stride": 16,
                "patch_size": 14,
                "device": "cuda"
            },
            "image": {
                "target_resolution": 640,
                "background_color": 255,
                "resize": True
            },
            "matching": {
                "window_size": 1,
                "patch_mode": "single",
                "selection_mode": "argmax",
                "softargmax_temperature": 0.05,
                "threshold_ratio": 0.5
            },
            "server": {
                "host": "0.0.0.0",
                "port": 2096,
                "timeout": 30
            },
            "streamlit": {
                "port": 8501,
                "host": "0.0.0.0"
            },
            "visualization": {
                "alpha": 0.75,
                "scatter_size": 70,
                "fig_size": 5,
                "heatmap_colormap": "viridis"
            },
            "mask": {
                "supported_formats": ["png", "jpg", "jpeg", "coco"],
                "transparency_threshold": 0.5,
                "min_mask_area": 100
            }
        }
        
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r') as f:
                    user_config = yaml.safe_load(f)
                # Merge user config with defaults
                self._merge_configs(default_config, user_config)
            except Exception as e:
                print(f"Warning: Could not load config file {self.config_path}: {e}")
                print("Using default configuration.")
        
        return default_config
    
    def _merge_configs(self, default: Dict, user: Dict):
        """Recursively merge user config with defaults."""
        for key, value in user.items():
            if key in default and isinstance(default[key], dict) and isinstance(value, dict):
                self._merge_configs(default[key], value)
            else:
                default[key] = value
    
    def get(self, key: str, default=None):
        """Get configuration value using dot notation (e.g., 'model.type')."""
        keys = key.split('.')
        value = self.config
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def get_model_config(self) -> Dict[str, Any]:
        """Get model configuration."""
        return self.config.get("model", {})
    
    def get_image_config(self) -> Dict[str, Any]:
        """Get image processing configuration."""
        return self.config.get("image", {})
    
    def get_matching_config(self) -> Dict[str, Any]:
        """Get matching configuration."""
        return self.config.get("matching", {})
    
    def get_server_config(self) -> Dict[str, Any]:
        """Get server configuration."""
        return self.config.get("server", {})
    
    def get_streamlit_config(self) -> Dict[str, Any]:
        """Get Streamlit configuration."""
        return self.config.get("streamlit", {})
    
    def get_visualization_config(self) -> Dict[str, Any]:
        """Get visualization configuration."""
        return self.config.get("visualization", {})
    
    def get_mask_config(self) -> Dict[str, Any]:
        """Get mask processing configuration."""
        return self.config.get("mask", {})