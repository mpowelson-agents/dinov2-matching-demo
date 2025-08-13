#!/usr/bin/env python3
"""
Simple mask labeling tool for creating segmentation masks.
Uses OpenCV to draw polygon masks over images.
"""

import cv2
import numpy as np
import argparse
import os
from typing import List, Tuple

class MaskLabeler:
    def __init__(self, image_path: str, output_path: str = None):
        self.image_path = image_path
        self.output_path = output_path or self._get_default_output_path()
        self.points: List[Tuple[int, int]] = []
        self.drawing = False
        self.image = None
        self.display_image = None
        
    def _get_default_output_path(self) -> str:
        """Generate default output path for the mask."""
        base_name = os.path.splitext(self.image_path)[0]
        return f"{base_name}_mask.png"
    
    def load_image(self):
        """Load and prepare the image for labeling."""
        self.image = cv2.imread(self.image_path)
        if self.image is None:
            raise ValueError(f"Could not load image: {self.image_path}")
        
        self.display_image = self.image.copy()
        print(f"Image loaded: {self.image.shape[1]}x{self.image.shape[0]}")
    
    def mouse_callback(self, event, x, y, flags, param):
        """Mouse callback for drawing polygons."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.points.append((x, y))
            # Draw point
            cv2.circle(self.display_image, (x, y), 3, (0, 255, 0), -1)
            
            # Draw line to previous point
            if len(self.points) > 1:
                cv2.line(self.display_image, self.points[-2], self.points[-1], (0, 255, 0), 2)
            
            cv2.imshow('Mask Labeler', self.display_image)
        
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            # Show preview line
            temp_image = self.display_image.copy()
            if len(self.points) > 0:
                cv2.line(temp_image, self.points[-1], (x, y), (0, 255, 255), 2)
            cv2.imshow('Mask Labeler', temp_image)
    
    def create_mask(self) -> np.ndarray:
        """Create binary mask from drawn polygon."""
        if len(self.points) < 3:
            raise ValueError("Need at least 3 points to create a polygon")
        
        # Create mask
        mask = np.zeros(self.image.shape[:2], dtype=np.uint8)
        points_array = np.array(self.points, dtype=np.int32)
        cv2.fillPoly(mask, [points_array], 255)
        
        return mask
    
    def save_mask(self, mask: np.ndarray, format: str = "png"):
        """Save mask to file."""
        if format.lower() == "png":
            cv2.imwrite(self.output_path, mask)
        elif format.lower() == "jpg":
            cv2.imwrite(self.output_path, mask)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        print(f"Mask saved to: {self.output_path}")
    
    def run(self):
        """Run the mask labeling tool."""
        self.load_image()
        
        # Create window and set mouse callback
        cv2.namedWindow('Mask Labeler', cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback('Mask Labeler', self.mouse_callback)
        
        print("\n=== Mask Labeler Instructions ===")
        print("1. Click to add points to the polygon")
        print("2. Press 'r' to reset/clear all points")
        print("3. Press 's' to save the mask")
        print("4. Press 'q' to quit without saving")
        print("5. Press 'Enter' to finish polygon and save")
        print("================================\n")
        
        while True:
            cv2.imshow('Mask Labeler', self.display_image)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("Quitting without saving...")
                break
            
            elif key == ord('r'):
                # Reset points
                self.points.clear()
                self.display_image = self.image.copy()
                print("Points cleared")
            
            elif key == ord('s') or key == 13:  # 's' or Enter
                if len(self.points) >= 3:
                    try:
                        mask = self.create_mask()
                        self.save_mask(mask)
                        print("Mask created and saved successfully!")
                        break
                    except Exception as e:
                        print(f"Error creating mask: {e}")
                else:
                    print("Need at least 3 points to create a polygon")
        
        cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description="Simple mask labeling tool")
    parser.add_argument("image_path", help="Path to the input image")
    parser.add_argument("-o", "--output", help="Output path for the mask (default: <image>_mask.png)")
    parser.add_argument("-f", "--format", choices=["png", "jpg"], default="png", 
                       help="Output format (default: png)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image_path):
        print(f"Error: Image file not found: {args.image_path}")
        return
    
    try:
        labeler = MaskLabeler(args.image_path, args.output)
        labeler.run()
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()