import numpy as np
import cv2
from PIL import Image
import json
from typing import Tuple, Optional, Union
import os

class MaskProcessor:
    def __init__(self, config):
        self.config = config
        self.transparency_threshold = config.get("mask.transparency_threshold", 0.5)
        self.min_mask_area = config.get("mask.min_mask_area", 100)
        self.supported_formats = config.get("mask.supported_formats", ["png", "jpg", "jpeg", "coco"])
    
    def load_mask(self, mask_path: str, target_size: Tuple[int, int] = (640, 640)) -> Optional[np.ndarray]:
        """
        Load a mask from file and convert to binary mask.
        
        Args:
            mask_path: Path to the mask file
            target_size: Target size for the mask (width, height)
            
        Returns:
            Binary mask as numpy array of shape (height, width) with values 0 or 1
        """
        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"Mask file not found: {mask_path}")
        
        file_ext = os.path.splitext(mask_path)[1].lower().lstrip('.')
        
        if file_ext == 'json':
            return self._load_coco_mask(mask_path, target_size)
        elif file_ext in ['png', 'jpg', 'jpeg']:
            return self._load_image_mask(mask_path, target_size)
        else:
            raise ValueError(f"Unsupported mask format: {file_ext}")
    
    def _load_image_mask(self, mask_path: str, target_size: Tuple[int, int]) -> np.ndarray:
        """Load mask from image file (PNG with transparency, grayscale, etc.)."""
        img = Image.open(mask_path)
        
        # Convert to RGBA if not already
        if img.mode != 'RGBA':
            img = img.convert('RGBA')
        
        # Resize to target size
        img = img.resize(target_size, Image.Resampling.LANCZOS)
        
        # Convert to numpy array
        img_array = np.array(img)
        
        # Handle different mask types
        if img_array.shape[2] == 4:  # RGBA
            # Use alpha channel or create binary mask from RGB
            alpha = img_array[:, :, 3] / 255.0
            rgb = img_array[:, :, :3]
            
            # If alpha channel has meaningful data, use it
            if np.max(alpha) > 0:
                mask = (alpha > self.transparency_threshold).astype(np.uint8)
            else:
                # Use RGB channels to create binary mask
                gray = np.mean(rgb, axis=2)
                mask = (gray > 127).astype(np.uint8)
        else:  # RGB
            gray = np.mean(img_array, axis=2)
            mask = (gray > 127).astype(np.uint8)
        
        # Validate mask
        if np.sum(mask) < self.min_mask_area:
            raise ValueError(f"Mask too small: {np.sum(mask)} pixels < {self.min_mask_area}")
        
        return mask
    
    def _load_coco_mask(self, mask_path: str, target_size: Tuple[int, int]) -> np.ndarray:
        """Load mask from COCO JSON format."""
        with open(mask_path, 'r') as f:
            coco_data = json.load(f)
        
        # For simplicity, we'll assume the JSON contains a single annotation
        # In a real implementation, you might want to handle multiple annotations
        if 'annotations' in coco_data and len(coco_data['annotations']) > 0:
            annotation = coco_data['annotations'][0]
            
            if 'segmentation' in annotation:
                segmentation = annotation['segmentation']
                
                # Handle polygon segmentation
                if isinstance(segmentation, list) and len(segmentation) > 0:
                    if isinstance(segmentation[0], list):  # Polygon format
                        # Create mask from polygon
                        mask = np.zeros(target_size[::-1], dtype=np.uint8)  # (height, width)
                        
                        # Convert polygon to target size
                        polygon = np.array(segmentation[0]).reshape(-1, 2)
                        polygon[:, 0] = polygon[:, 0] * target_size[0] / coco_data.get('width', target_size[0])
                        polygon[:, 1] = polygon[:, 1] * target_size[1] / coco_data.get('height', target_size[1])
                        
                        # Fill polygon
                        cv2.fillPoly(mask, [polygon.astype(np.int32)], 1)
                        
                        return mask
                
                # Handle RLE segmentation
                elif isinstance(segmentation, dict) and 'counts' in segmentation:
                    # This would require pycocotools for RLE decoding
                    # For now, we'll raise an error
                    raise NotImplementedError("RLE segmentation not yet implemented")
        
        raise ValueError("No valid segmentation found in COCO JSON")
    
    def create_synthetic_mask(self, target_size: Tuple[int, int] = (640, 640), 
                            mask_type: str = "circle") -> np.ndarray:
        """
        Create a synthetic mask for testing purposes.
        
        Args:
            target_size: Size of the mask (width, height)
            mask_type: Type of mask ("circle", "rectangle", "polygon")
            
        Returns:
            Binary mask as numpy array
        """
        mask = np.zeros(target_size[::-1], dtype=np.uint8)  # (height, width)
        
        if mask_type == "circle":
            center = (target_size[0] // 2, target_size[1] // 2)
            radius = min(target_size) // 4
            cv2.circle(mask, center, radius, 1, -1)
        
        elif mask_type == "rectangle":
            x1, y1 = target_size[0] // 4, target_size[1] // 4
            x2, y2 = 3 * target_size[0] // 4, 3 * target_size[1] // 4
            cv2.rectangle(mask, (x1, y1), (x2, y2), 1, -1)
        
        elif mask_type == "polygon":
            points = np.array([
                [target_size[0] // 2, target_size[1] // 4],
                [3 * target_size[0] // 4, target_size[1] // 2],
                [target_size[0] // 2, 3 * target_size[1] // 4],
                [target_size[0] // 4, target_size[1] // 2]
            ], dtype=np.int32)
            cv2.fillPoly(mask, [points], 1)
        
        else:
            raise ValueError(f"Unknown mask type: {mask_type}")
        
        return mask
    
    def save_mask(self, mask: np.ndarray, output_path: str, format: str = "png"):
        """
        Save a binary mask to file.
        
        Args:
            mask: Binary mask as numpy array
            output_path: Output file path
            format: Output format ("png", "jpg", "json")
        """
        if format.lower() == "png":
            # Save as PNG with transparency
            mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode='L')
            mask_img.save(output_path, "PNG")
        
        elif format.lower() == "jpg":
            # Save as JPG (no transparency)
            mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode='L')
            mask_img.save(output_path, "JPEG")
        
        elif format.lower() == "json":
            # Save as COCO format
            height, width = mask.shape
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Use the largest contour
                largest_contour = max(contours, key=cv2.contourArea)
                polygon = largest_contour.flatten().tolist()
                
                coco_data = {
                    "width": width,
                    "height": height,
                    "annotations": [{
                        "segmentation": [polygon],
                        "area": cv2.contourArea(largest_contour),
                        "bbox": cv2.boundingRect(largest_contour)
                    }]
                }
                
                with open(output_path, 'w') as f:
                    json.dump(coco_data, f, indent=2)
            else:
                raise ValueError("No contours found in mask")
        
        else:
            raise ValueError(f"Unsupported output format: {format}")
    
    def validate_mask(self, mask: np.ndarray) -> bool:
        """
        Validate that a mask is suitable for processing.
        
        Args:
            mask: Binary mask to validate
            
        Returns:
            True if mask is valid, False otherwise
        """
        if mask is None:
            return False
        
        if mask.ndim != 2:
            return False
        
        if mask.dtype != np.uint8:
            return False
        
        # Check if mask contains only 0s and 1s
        unique_values = np.unique(mask)
        if not np.all(np.isin(unique_values, [0, 1])):
            return False
        
        # Check minimum area
        if np.sum(mask) < self.min_mask_area:
            return False
        
        return True