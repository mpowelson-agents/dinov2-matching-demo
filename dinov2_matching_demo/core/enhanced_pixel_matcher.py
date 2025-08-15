import copy
import time
import math
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict, Any
from .pixel_matcher import PixelMatcher
from ..utils.mask_processor import MaskProcessor
import cv2

class EnhancedPixelMatcher(PixelMatcher):
    def __init__(self, imgs, features, config, img_size=640, reference_pixel_keypoints=None,
                 target_mask=None, window_size=None, patch_mode=None,
                 selection_mode=None, softargmax_temp=None, threshold_ratio=None,
                 offset_y=80):
        """
        Enhanced pixel matcher with configuration support and mask-based matching.
        
        Args:
            imgs: List of images
            features: DINOv2 features for the images
            config: Configuration object
            img_size: Image size
            reference_pixel_keypoints: Reference keypoints
            target_mask: Target mask for matching
            window_size: Window size for patch extraction
            patch_mode: Patch mode ('single', 'avg', 'patch')
            selection_mode: Selection mode ('argmax', 'softargmax', 'threshold_centroid', 'gaussian_centroid')
            softargmax_temp: Temperature for softargmax
            threshold_ratio: Threshold ratio for centroid methods
            offset_y: Y offset
        """
        # Load configuration
        self.config = config
        matching_config = config.get_matching_config()
        
        # Use config values if not provided
        window_size = window_size or matching_config.get('window_size', 1)
        patch_mode = patch_mode or matching_config.get('patch_mode', 'single')
        selection_mode = selection_mode or matching_config.get('selection_mode', 'argmax')
        softargmax_temp = softargmax_temp or matching_config.get('softargmax_temperature', 0.05)
        threshold_ratio = threshold_ratio or matching_config.get('threshold_ratio', 0.5)
        
        # Initialize mask processor
        self.mask_processor = MaskProcessor(config)
        
        # Initialize parent class
        super().__init__(
            imgs=imgs,
            features=features,
            img_size=img_size,
            reference_pixel_keypoints=reference_pixel_keypoints,
            target_mask=target_mask,
            window_size=window_size,
            patch_mode=patch_mode,
            selection_mode=selection_mode,
            softargmax_temp=softargmax_temp,
            threshold_ratio=threshold_ratio,
            offset_y=offset_y
        )
    
    def match_with_mask(self, source_mask: np.ndarray, target_mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Match features using a source mask instead of a single point.
        
        Args:
            source_mask: Binary mask for the source image (shape: H, W)
            target_mask: Optional binary mask for the target image (shape: H, W)
            
        Returns:
            Dictionary containing matching results
        """
        if not self.mask_processor.validate_mask(source_mask):
            raise ValueError("Invalid source mask")
        
        if target_mask is not None and not self.mask_processor.validate_mask(target_mask):
            raise ValueError("Invalid target mask")
        
        # Get mask coordinates
        source_coords = np.where(source_mask > 0)
        if len(source_coords[0]) == 0:
            raise ValueError("Source mask is empty")
        
        # Compute average feature vector for the masked region
        source_features = []
        for y, x in zip(source_coords[0], source_coords[1]):
            if 0 <= y < self.img_size and 0 <= x < self.img_size:
                feature = self.src_ft[0, :, y, x]
                source_features.append(feature)
        
        if not source_features:
            raise ValueError("No valid features found in source mask")
        
        # Average the features
        avg_source_feature = torch.stack(source_features).mean(dim=0, keepdim=True)
        
        # Normalize
        avg_source_feature = F.normalize(avg_source_feature, dim=1)
        
        # Compute similarity with target features
        target_features = self.trg_ft[0]  # Shape: C, H, W
        target_features_flat = target_features.view(target_features.size(0), -1)  # Shape: C, H*W
        
        # Normalize target features
        target_features_flat = F.normalize(target_features_flat, dim=0)
        
        # Compute cosine similarity
        similarity = torch.mm(avg_source_feature, target_features_flat)  # Shape: 1, H*W
        similarity = similarity.view(self.img_size, self.img_size)
        
        # Apply target mask if provided
        if target_mask is not None:
            similarity = torch.where(
                torch.tensor(target_mask, dtype=torch.bool, device=similarity.device),
                similarity,
                torch.tensor(-np.inf, device=similarity.device)
            )
        
        # Convert to numpy for processing
        similarity_np = similarity.detach().cpu().numpy()
        
        # Find best match
        best_y, best_x = self._select_pixel(similarity_np)
        
        # Compute confidence score
        confidence = similarity_np[best_y, best_x]
        
        # Get top-k matches
        flat_similarity = similarity_np.flatten()
        top_k_indices = np.argsort(flat_similarity)[-5:][::-1]  # Top 5
        top_k_coords = np.unravel_index(top_k_indices, similarity_np.shape)
        top_k_scores = flat_similarity[top_k_indices]
        
        return {
            'best_match': (best_y, best_x),
            'confidence': confidence,
            'similarity_map': similarity_np,
            'top_k_matches': list(zip(top_k_coords[0], top_k_coords[1], top_k_scores)),
            'source_mask_area': len(source_coords[0]),
            'target_mask_area': np.sum(target_mask) if target_mask is not None else None
        }
    
    def visualize_mask_matching(self, source_mask: np.ndarray, target_mask: Optional[np.ndarray] = None,
                              result: Optional[Dict[str, Any]] = None, fig_size: int = 10) -> None:
        """
        Visualize mask-based matching results.
        
        Args:
            source_mask: Source mask
            target_mask: Optional target mask
            result: Matching result from match_with_mask
            fig_size: Figure size
        """
        if result is None:
            result = self.match_with_mask(source_mask, target_mask)
        
        fig, axes = plt.subplots(2, 2, figsize=(fig_size, fig_size))
        
        # Source image with mask overlay
        axes[0, 0].imshow(self.imgs[0])
        axes[0, 0].imshow(source_mask, alpha=0.5, cmap='Reds')
        axes[0, 0].set_title('Source Image with Mask')
        axes[0, 0].axis('off')
        
        # Target image with mask overlay (if provided)
        axes[0, 1].imshow(self.imgs[1])
        if target_mask is not None:
            axes[0, 1].imshow(target_mask, alpha=0.5, cmap='Blues')
        axes[0, 1].set_title('Target Image')
        axes[0, 1].axis('off')
        
        # Similarity map
        similarity_map = result['similarity_map']
        im = axes[1, 0].imshow(similarity_map, cmap='viridis')
        axes[1, 0].set_title(f'Similarity Map (max: {result["confidence"]:.3f})')
        axes[1, 0].axis('off')
        plt.colorbar(im, ax=axes[1, 0])
        
        # Best match visualization
        best_y, best_x = result['best_match']
        axes[1, 1].imshow(self.imgs[1])
        axes[1, 1].scatter(best_x, best_y, c='red', s=100, marker='x', linewidths=3)
        
        # Show top-k matches
        for i, (y, x, score) in enumerate(result['top_k_matches'][:3]):
            color = ['red', 'orange', 'yellow'][i]
            axes[1, 1].scatter(x, y, c=color, s=50, marker='o', alpha=0.7)
        
        axes[1, 1].set_title(f'Best Match + Top-3\nConfidence: {result["confidence"]:.3f}')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def batch_match_with_masks(self, source_masks: List[np.ndarray], 
                             target_masks: Optional[List[np.ndarray]] = None) -> List[Dict[str, Any]]:
        """
        Perform batch matching with multiple masks.
        
        Args:
            source_masks: List of source masks
            target_masks: Optional list of target masks
            
        Returns:
            List of matching results
        """
        if target_masks is None:
            target_masks = [None] * len(source_masks)
        
        if len(source_masks) != len(target_masks):
            raise ValueError("Number of source and target masks must match")
        
        results = []
        for source_mask, target_mask in zip(source_masks, target_masks):
            try:
                result = self.match_with_mask(source_mask, target_mask)
                results.append(result)
            except Exception as e:
                print(f"Error processing mask: {e}")
                results.append(None)
        
        return results
    
    def create_mask_from_region(self, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
        """
        Create a rectangular mask from coordinates.
        
        Args:
            x1, y1: Top-left corner
            x2, y2: Bottom-right corner
            
        Returns:
            Binary mask
        """
        mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        mask[y1:y2, x1:x2] = 1
        return mask
    
    def create_mask_from_points(self, points: List[Tuple[int, int]]) -> np.ndarray:
        """
        Create a polygon mask from points.
        
        Args:
            points: List of (x, y) coordinates
            
        Returns:
            Binary mask
        """
        mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        points_array = np.array(points, dtype=np.int32)
        cv2.fillPoly(mask, [points_array], 1)
        return mask