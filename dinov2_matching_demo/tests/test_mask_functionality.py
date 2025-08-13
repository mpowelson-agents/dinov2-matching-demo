#!/usr/bin/env python3
"""
Unit tests for mask functionality in the DINOv2 matching demo.
"""

import pytest
import numpy as np
import torch
import tempfile
import os
from PIL import Image
import json

from dinov2_matching_demo.utils.config_loader import ConfigLoader
from dinov2_matching_demo.utils.mask_processor import MaskProcessor
from dinov2_matching_demo.core.enhanced_pixel_matcher import EnhancedPixelMatcher

class TestMaskProcessor:
    """Test cases for MaskProcessor class."""
    
    @pytest.fixture
    def config(self):
        """Create a test configuration."""
        return ConfigLoader()
    
    @pytest.fixture
    def mask_processor(self, config):
        """Create a test mask processor."""
        return MaskProcessor(config)
    
    @pytest.fixture
    def test_image(self):
        """Create a synthetic test image."""
        # Create a simple test image with different colored regions
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[20:80, 20:80] = [255, 0, 0]  # Red square
        img[40:60, 40:60] = [0, 255, 0]  # Green square inside
        return Image.fromarray(img)
    
    def test_create_synthetic_mask_circle(self, mask_processor):
        """Test creating a synthetic circle mask."""
        mask = mask_processor.create_synthetic_mask((100, 100), "circle")
        
        assert mask.shape == (100, 100)
        assert mask.dtype == np.uint8
        assert np.sum(mask) > 0  # Should have some white pixels
        assert np.all(np.isin(mask, [0, 1]))  # Should be binary
    
    def test_create_synthetic_mask_rectangle(self, mask_processor):
        """Test creating a synthetic rectangle mask."""
        mask = mask_processor.create_synthetic_mask((100, 100), "rectangle")
        
        assert mask.shape == (100, 100)
        assert mask.dtype == np.uint8
        assert np.sum(mask) > 0
        assert np.all(np.isin(mask, [0, 1]))
    
    def test_create_synthetic_mask_polygon(self, mask_processor):
        """Test creating a synthetic polygon mask."""
        mask = mask_processor.create_synthetic_mask((100, 100), "polygon")
        
        assert mask.shape == (100, 100)
        assert mask.dtype == np.uint8
        assert np.sum(mask) > 0
        assert np.all(np.isin(mask, [0, 1]))
    
    def test_create_synthetic_mask_invalid_type(self, mask_processor):
        """Test creating a synthetic mask with invalid type."""
        with pytest.raises(ValueError, match="Unknown mask type"):
            mask_processor.create_synthetic_mask((100, 100), "invalid")
    
    def test_validate_mask_valid(self, mask_processor):
        """Test validating a valid mask."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:80, 20:80] = 1
        
        assert mask_processor.validate_mask(mask) == True
    
    def test_validate_mask_invalid_dtype(self, mask_processor):
        """Test validating a mask with invalid dtype."""
        mask = np.zeros((100, 100), dtype=np.float32)
        mask[20:80, 20:80] = 1.0
        
        assert mask_processor.validate_mask(mask) == False
    
    def test_validate_mask_invalid_values(self, mask_processor):
        """Test validating a mask with invalid values."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:80, 20:80] = 2  # Invalid value
        
        assert mask_processor.validate_mask(mask) == False
    
    def test_validate_mask_too_small(self, mask_processor):
        """Test validating a mask that's too small."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[50:51, 50:51] = 1  # Only 1 pixel
        
        assert mask_processor.validate_mask(mask) == False
    
    def test_save_and_load_png_mask(self, mask_processor, tmp_path):
        """Test saving and loading a PNG mask."""
        # Create a test mask
        mask = mask_processor.create_synthetic_mask((100, 100), "circle")
        
        # Save mask
        output_path = tmp_path / "test_mask.png"
        mask_processor.save_mask(mask, str(output_path), "png")
        
        # Load mask
        loaded_mask = mask_processor.load_mask(str(output_path), (100, 100))
        
        # Compare
        assert loaded_mask.shape == mask.shape
        assert np.array_equal(loaded_mask, mask)
    
    def test_save_and_load_json_mask(self, mask_processor, tmp_path):
        """Test saving and loading a JSON mask."""
        # Create a test mask
        mask = mask_processor.create_synthetic_mask((100, 100), "rectangle")
        
        # Save mask
        output_path = tmp_path / "test_mask.json"
        mask_processor.save_mask(mask, str(output_path), "json")
        
        # Load mask
        loaded_mask = mask_processor.load_mask(str(output_path), (100, 100))
        
        # Compare (should be similar, but not necessarily identical due to contour conversion)
        assert loaded_mask.shape == mask.shape
        assert np.sum(loaded_mask) > 0  # Should have some white pixels

class TestEnhancedPixelMatcher:
    """Test cases for EnhancedPixelMatcher class."""
    
    @pytest.fixture
    def config(self):
        """Create a test configuration."""
        return ConfigLoader()
    
    @pytest.fixture
    def test_images(self):
        """Create synthetic test images."""
        img1 = np.zeros((64, 64, 3), dtype=np.uint8)
        img1[20:44, 20:44] = [255, 0, 0]  # Red square
        img1 = Image.fromarray(img1)
        
        img2 = np.zeros((64, 64, 3), dtype=np.uint8)
        img2[30:54, 30:54] = [255, 0, 0]  # Red square in different position
        img2 = Image.fromarray(img2)
        
        return [img1, img2]
    
    @pytest.fixture
    def test_features(self):
        """Create synthetic test features."""
        # Create dummy features (768-dimensional for DINOv2)
        feat1 = torch.randn(1, 768, 64, 64)
        feat2 = torch.randn(1, 768, 64, 64)
        return torch.cat([feat1, feat2], dim=0)
    
    @pytest.fixture
    def test_mask(self):
        """Create a test mask."""
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[20:44, 20:44] = 1  # Square mask
        return mask
    
    def test_enhanced_pixel_matcher_initialization(self, config, test_images, test_features):
        """Test EnhancedPixelMatcher initialization."""
        matcher = EnhancedPixelMatcher(
            imgs=test_images,
            features=test_features,
            config=config,
            img_size=64
        )
        
        assert matcher.config == config
        assert hasattr(matcher, 'mask_processor')
        assert matcher.img_size == 64
    
    def test_match_with_mask(self, config, test_images, test_features, test_mask):
        """Test mask-based matching."""
        matcher = EnhancedPixelMatcher(
            imgs=test_images,
            features=test_features,
            config=config,
            img_size=64
        )
        
        result = matcher.match_with_mask(test_mask)
        
        # Check result structure
        assert 'best_match' in result
        assert 'confidence' in result
        assert 'similarity_map' in result
        assert 'top_k_matches' in result
        assert 'source_mask_area' in result
        
        # Check types
        assert isinstance(result['best_match'], tuple)
        assert len(result['best_match']) == 2
        assert isinstance(result['confidence'], (int, float))
        assert result['similarity_map'].shape == (64, 64)
        assert isinstance(result['top_k_matches'], list)
        assert result['source_mask_area'] > 0
    
    def test_match_with_mask_and_target_mask(self, config, test_images, test_features, test_mask):
        """Test mask-based matching with target mask."""
        matcher = EnhancedPixelMatcher(
            imgs=test_images,
            features=test_features,
            config=config,
            img_size=64
        )
        
        # Create target mask
        target_mask = np.zeros((64, 64), dtype=np.uint8)
        target_mask[30:54, 30:54] = 1
        
        result = matcher.match_with_mask(test_mask, target_mask)
        
        assert 'target_mask_area' in result
        assert result['target_mask_area'] is not None
        assert result['target_mask_area'] > 0
    
    def test_match_with_empty_mask(self, config, test_images, test_features):
        """Test matching with empty mask."""
        matcher = EnhancedPixelMatcher(
            imgs=test_images,
            features=test_features,
            config=config,
            img_size=64
        )
        
        empty_mask = np.zeros((64, 64), dtype=np.uint8)
        
        with pytest.raises(ValueError, match="Source mask is empty"):
            matcher.match_with_mask(empty_mask)
    
    def test_create_mask_from_region(self, config, test_images, test_features):
        """Test creating mask from region coordinates."""
        matcher = EnhancedPixelMatcher(
            imgs=test_images,
            features=test_features,
            config=config,
            img_size=64
        )
        
        mask = matcher.create_mask_from_region(20, 20, 44, 44)
        
        assert mask.shape == (64, 64)
        assert mask.dtype == np.uint8
        assert np.sum(mask) > 0
        assert np.all(np.isin(mask, [0, 1]))
    
    def test_create_mask_from_points(self, config, test_images, test_features):
        """Test creating mask from polygon points."""
        matcher = EnhancedPixelMatcher(
            imgs=test_images,
            features=test_features,
            config=config,
            img_size=64
        )
        
        points = [(20, 20), (44, 20), (44, 44), (20, 44)]
        mask = matcher.create_mask_from_points(points)
        
        assert mask.shape == (64, 64)
        assert mask.dtype == np.uint8
        assert np.sum(mask) > 0
        assert np.all(np.isin(mask, [0, 1]))
    
    def test_batch_match_with_masks(self, config, test_images, test_features):
        """Test batch matching with multiple masks."""
        matcher = EnhancedPixelMatcher(
            imgs=test_images,
            features=test_features,
            config=config,
            img_size=64
        )
        
        # Create multiple masks
        mask1 = np.zeros((64, 64), dtype=np.uint8)
        mask1[20:30, 20:30] = 1
        
        mask2 = np.zeros((64, 64), dtype=np.uint8)
        mask2[40:50, 40:50] = 1
        
        source_masks = [mask1, mask2]
        
        results = matcher.batch_match_with_masks(source_masks)
        
        assert len(results) == 2
        assert all(result is not None for result in results)
        assert all('best_match' in result for result in results)

class TestConfiguration:
    """Test cases for configuration functionality."""
    
    def test_config_loader_defaults(self):
        """Test ConfigLoader with default configuration."""
        config = ConfigLoader()
        
        # Test basic configuration access
        assert config.get('model.type') == 'dinov2_vitb14'
        assert config.get('image.target_resolution') == 640
        assert config.get('matching.window_size') == 1
    
    def test_config_loader_custom_config(self, tmp_path):
        """Test ConfigLoader with custom configuration file."""
        # Create custom config file
        custom_config = {
            'model': {'type': 'dinov2_vits14'},
            'image': {'target_resolution': 512},
            'matching': {'window_size': 3}
        }
        
        config_path = tmp_path / "custom_config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(custom_config, f)
        
        config = ConfigLoader(str(config_path))
        
        assert config.get('model.type') == 'dinov2_vits14'
        assert config.get('image.target_resolution') == 512
        assert config.get('matching.window_size') == 3
    
    def test_config_loader_nonexistent_file(self):
        """Test ConfigLoader with nonexistent config file."""
        config = ConfigLoader("nonexistent.yaml")
        
        # Should use defaults
        assert config.get('model.type') == 'dinov2_vitb14'
        assert config.get('image.target_resolution') == 640

if __name__ == "__main__":
    pytest.main([__file__, "-v"])