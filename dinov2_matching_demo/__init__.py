"""
DINOv2 Feature Matching Demo Package

A comprehensive tool for interactive visualization of pixel-level feature 
correspondences between images using DINOv2 features.
"""

__version__ = "1.0.0"
__author__ = "DINOv2 Matching Demo Team"
__email__ = "contact@example.com"

# Core imports
from .core.pixel_matcher import PixelMatcher
from .core.enhanced_pixel_matcher import EnhancedPixelMatcher
from .core.dino_server import DINOv2Server

# Utility imports
from .utils.config_loader import ConfigLoader
from .utils.mask_processor import MaskProcessor

# Web interface
from .web.streamlit_app import main as streamlit_main

# CLI tools
from .cli.mask_labeler import MaskLabeler

__all__ = [
    "PixelMatcher",
    "EnhancedPixelMatcher", 
    "DINOv2Server",
    "ConfigLoader",
    "MaskProcessor",
    "MaskLabeler",
    "streamlit_main"
]