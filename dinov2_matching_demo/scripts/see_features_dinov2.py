#!/usr/bin/env python3
"""
Command-line interface for DINOv2 feature matching demo.
"""

import sys
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['INFERENCE'] = '1'
import requests
import torch
import numpy as np
from PIL import Image
import base64
from io import BytesIO

from dinov2_matching_demo.core.pixel_matcher import PixelMatcher
from dinov2_matching_demo.utils.image_utils import resize, pil_to_base64_str, set_seed

def get_dino_features(img=None, server_url="http://localhost:2096"):
    """Get DINOv2 features from server."""
    response = requests.post(
        f"{server_url}/get-dino-features",
        json={
            'image': pil_to_base64_str(img)
        }
    )
    features_dino = torch.tensor(response.json()['features']).cuda()
    norms_dino = torch.linalg.norm(features_dino, dim=1, keepdim=True)
    features_dino = features_dino / (norms_dino + 1e-8)
    return features_dino

def main():
    """Main function for command-line interface."""
    if len(sys.argv) != 3:
        print("Usage: python see_features_dinov2.py <image1> <image2>")
        print("Example: python see_features_dinov2.py flower1.png flower2.png")
        sys.exit(1)
    
    # Set random seed
    set_seed(42)
    
    # Get image paths
    img1_path = sys.argv[1]
    img2_path = sys.argv[2]
    
    # Check if files exist
    if not os.path.exists(img1_path):
        print(f"Error: Image file not found: {img1_path}")
        sys.exit(1)
    
    if not os.path.exists(img2_path):
        print(f"Error: Image file not found: {img2_path}")
        sys.exit(1)
    
    print(f"Loading images: {img1_path} and {img2_path}")
    
    # Load and resize images
    img_size = 640
    img1 = resize(Image.open(img1_path).convert('RGB'), target_res=img_size, resize=True, to_pil=True, background=255)
    img2 = resize(Image.open(img2_path).convert('RGB'), target_res=img_size, resize=True, to_pil=True, background=255)
    
    print("Extracting DINOv2 features...")
    
    # Get features
    feat1_dino = get_dino_features(img=img1)
    feat2_dino = get_dino_features(img=img2)
    
    # Clean up GPU memory
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    
    print("Starting interactive matching...")
    print("Click on the source image to see matches in the target image.")
    print("Close the matplotlib window to exit.")
    
    # Create and run matcher
    demo = PixelMatcher([img1, img2], torch.cat([feat1_dino, feat2_dino], dim=0), img_size)
    demo._click_and_match_one(fig_size=5)

if __name__ == "__main__":
    main()

