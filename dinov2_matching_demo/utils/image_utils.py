"""
Image utility functions for DINOv2 matching demo.
"""

import numpy as np
from PIL import Image
from typing import Union, Tuple

def resize(img: Image.Image, target_res: int = 224, resize: bool = True, 
           to_pil: bool = True, edge: bool = False, background: int = 0) -> Union[np.ndarray, Image.Image]:
    """
    Resize image with padding to target resolution.
    
    Args:
        img: Input PIL image
        target_res: Target resolution (width and height)
        resize: Whether to resize the image
        to_pil: Whether to return PIL image or numpy array
        edge: Whether to use edge padding
        background: Background color value
        
    Returns:
        Resized image as PIL image or numpy array
    """
    original_width, original_height = img.size
    original_channels = len(img.getbands())
    
    if not edge:
        canvas = np.zeros([target_res, target_res, 3], dtype=np.uint8)
        canvas += background
        if original_channels == 1:
            canvas = np.zeros([target_res, target_res], dtype=np.uint8)
            canvas += background
        if original_height <= original_width:
            if resize:
                img = img.resize((target_res, int(np.around(target_res * original_height / original_width))), Image.Resampling.LANCZOS)
            width, height = img.size
            img = np.asarray(img)
            canvas[(width - height) // 2: (width + height) // 2] = img
        else:
            if resize:
                img = img.resize((int(np.around(target_res * original_width / original_height)), target_res), Image.Resampling.LANCZOS)
            width, height = img.size
            img = np.asarray(img)
            canvas[:, (height - width) // 2: (height + width) // 2] = img
    else:
        if original_height <= original_width:
            if resize:
                img = img.resize((target_res, int(np.around(target_res * original_height / original_width))), Image.Resampling.LANCZOS)
            width, height = img.size
            img = np.asarray(img)
            top_pad = (target_res - height) // 2
            bottom_pad = target_res - height - top_pad
            img = np.pad(img, pad_width=[(top_pad, bottom_pad), (0, 0), (0, 0)], mode='edge')
        else:
            if resize:
                img = img.resize((int(np.around(target_res * original_width / original_height)), target_res), Image.Resampling.LANCZOS)
            width, height = img.size
            img = np.asarray(img)
            left_pad = (target_res - width) // 2
            right_pad = target_res - width - left_pad
            img = np.pad(img, pad_width=[(0, 0), (left_pad, right_pad), (0, 0)], mode='edge')
        canvas = img
    
    if to_pil:
        canvas = Image.fromarray(canvas)
    return canvas

def pil_to_base64_str(pil_img: Image.Image) -> str:
    """
    Convert PIL image to base64 string.
    
    Args:
        pil_img: PIL image to convert
        
    Returns:
        Base64 encoded string
    """
    import base64
    from io import BytesIO
    
    buffered = BytesIO()
    pil_img.save(buffered, format="PNG")
    img_bytes = buffered.getvalue()
    img_base64 = base64.b64encode(img_bytes).decode("utf-8")
    return img_base64

def set_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    import torch
    import os
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)