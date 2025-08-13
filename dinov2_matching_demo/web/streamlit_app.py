import streamlit as st
import numpy as np
import torch
from PIL import Image
import base64
from io import BytesIO
import requests
import tempfile
import os
import yaml
from typing import Optional, Tuple

from dinov2_matching_demo.utils.config_loader import ConfigLoader
from dinov2_matching_demo.utils.mask_processor import MaskProcessor
from dinov2_matching_demo.core.enhanced_pixel_matcher import EnhancedPixelMatcher

# Page configuration
st.set_page_config(
    page_title="DINOv2 Feature Matching Demo",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'config' not in st.session_state:
    st.session_state.config = ConfigLoader()

if 'mask_processor' not in st.session_state:
    st.session_state.mask_processor = MaskProcessor(st.session_state.config)

# Helper functions
def resize(img, target_res=640, resize=True, to_pil=True, background=255):
    """Resize image with padding."""
    original_width, original_height = img.size
    canvas = np.zeros([target_res, target_res, 3], dtype=np.uint8)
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
    
    if to_pil:
        canvas = Image.fromarray(canvas)
    return canvas

def pil_to_base64_str(pil_img):
    """Convert PIL image to base64 string."""
    buffered = BytesIO()
    pil_img.save(buffered, format="PNG")
    img_bytes = buffered.getvalue()
    img_base64 = base64.b64encode(img_bytes).decode("utf-8")
    return img_base64

def get_dino_features(img, server_url="http://localhost:2096"):
    """Get DINOv2 features from server."""
    try:
        response = requests.post(
            f"{server_url}/get-dino-features",
            json={'image': pil_to_base64_str(img)},
            timeout=30
        )
        features_dino = torch.tensor(response.json()['features']).cuda()
        norms_dino = torch.linalg.norm(features_dino, dim=1, keepdim=True)
        features_dino = features_dino / (norms_dino + 1e-8)
        return features_dino
    except Exception as e:
        st.error(f"Error getting DINOv2 features: {e}")
        return None

def main():
    st.title("🔍 DINOv2 Feature Matching Demo")
    st.markdown("Interactive visualization of pixel-level feature correspondences using DINOv2")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("Configuration")
        
        # Model settings
        st.subheader("Model Settings")
        model_type = st.selectbox(
            "Model Type",
            ["dinov2_vitb14", "dinov2_vits14", "dinov2_vitl14"],
            index=0
        )
        
        # Image settings
        st.subheader("Image Settings")
        target_resolution = st.slider("Target Resolution", 224, 1024, 640, step=32)
        background_color = st.color_picker("Background Color", "#FFFFFF")
        
        # Matching settings
        st.subheader("Matching Settings")
        patch_mode = st.selectbox("Patch Mode", ["single", "avg", "patch"], index=0)
        selection_mode = st.selectbox("Selection Mode", 
                                    ["argmax", "softargmax", "threshold_centroid", "gaussian_centroid"], 
                                    index=0)
        
        if selection_mode == "softargmax":
            softargmax_temp = st.slider("Softargmax Temperature", 0.01, 0.2, 0.05, step=0.01)
        else:
            softargmax_temp = 0.05
            
        if selection_mode in ["threshold_centroid", "gaussian_centroid"]:
            threshold_ratio = st.slider("Threshold Ratio", 0.1, 0.9, 0.5, step=0.1)
        else:
            threshold_ratio = 0.5
        
        # Server settings
        st.subheader("Server Settings")
        server_url = st.text_input("DINOv2 Server URL", "http://localhost:2096")
        
        # Test server connection
        if st.button("Test Server Connection"):
            try:
                response = requests.get(server_url, timeout=5)
                st.success("Server is running!")
            except:
                st.error("Cannot connect to server. Make sure dino_server.py is running.")
    
    # Main content
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("Input Images")
        
        # Image upload
        uploaded_file1 = st.file_uploader("Upload Source Image", type=['png', 'jpg', 'jpeg'])
        uploaded_file2 = st.file_uploader("Upload Target Image", type=['png', 'jpg', 'jpeg'])
        
        # Use example images if no uploads
        if uploaded_file1 is None:
            if os.path.exists("flower1.png"):
                img1 = Image.open("flower1.png").convert('RGB')
                st.info("Using example image: flower1.png")
            else:
                st.error("Please upload a source image or ensure flower1.png exists")
                return
        else:
            img1 = Image.open(uploaded_file1).convert('RGB')
        
        if uploaded_file2 is None:
            if os.path.exists("flower2.png"):
                img2 = Image.open("flower2.png").convert('RGB')
                st.info("Using example image: flower2.png")
            else:
                st.error("Please upload a target image or ensure flower2.png exists")
                return
        else:
            img2 = Image.open(uploaded_file2).convert('RGB')
        
        # Display original images
        st.subheader("Original Images")
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.image(img1, caption="Source Image", use_column_width=True)
        with col_img2:
            st.image(img2, caption="Target Image", use_column_width=True)
    
    with col2:
        st.header("Processing")
        
        # Resize images
        img1_resized = resize(img1, target_res=target_resolution, background=int(background_color.lstrip('#'), 16))
        img2_resized = resize(img2, target_res=target_resolution, background=int(background_color.lstrip('#'), 16))
        
        # Display resized images
        st.subheader("Resized Images")
        col_res1, col_res2 = st.columns(2)
        with col_res1:
            st.image(img1_resized, caption=f"Source ({target_resolution}x{target_resolution})", use_column_width=True)
        with col_res2:
            st.image(img2_resized, caption=f"Target ({target_resolution}x{target_resolution})", use_column_width=True)
    
    # Feature extraction
    st.header("Feature Extraction")
    with st.spinner("Extracting DINOv2 features..."):
        feat1 = get_dino_features(img1_resized, server_url)
        feat2 = get_dino_features(img2_resized, server_url)
        
        if feat1 is None or feat2 is None:
            st.error("Failed to extract features. Check server connection.")
            return
    
    st.success("Features extracted successfully!")
    
    # Matching options
    st.header("Matching Options")
    matching_mode = st.radio("Select Matching Mode", ["Point Matching", "Mask Matching"])
    
    if matching_mode == "Point Matching":
        st.subheader("Point Matching")
        st.info("Click on the source image to find the best match in the target image")
        
        # Create pixel matcher
        matcher = EnhancedPixelMatcher(
            imgs=[img1_resized, img2_resized],
            features=torch.cat([feat1, feat2], dim=0),
            config=st.session_state.config,
            img_size=target_resolution,
            patch_mode=patch_mode,
            selection_mode=selection_mode,
            softargmax_temp=softargmax_temp,
            threshold_ratio=threshold_ratio
        )
        
        # Interactive point matching
        if st.button("Start Interactive Matching"):
            st.info("A matplotlib window will open. Click on the source image to see matches.")
            result = matcher._click_and_match_one(fig_size=8)
            if result:
                y1, x1, y2, x2 = result
                st.success(f"Match found: ({x1}, {y1}) → ({x2}, {y2})")
    
    else:  # Mask Matching
        st.subheader("Mask Matching")
        
        # Mask options
        mask_option = st.radio("Mask Source", ["Upload Mask", "Draw Rectangle", "Synthetic Mask"])
        
        source_mask = None
        target_mask = None
        
        if mask_option == "Upload Mask":
            uploaded_mask = st.file_uploader("Upload Source Mask", type=['png', 'jpg', 'jpeg', 'json'])
            if uploaded_mask:
                try:
                    source_mask = st.session_state.mask_processor.load_mask(
                        uploaded_mask.name, 
                        target_size=(target_resolution, target_resolution)
                    )
                    st.success("Mask loaded successfully!")
                except Exception as e:
                    st.error(f"Error loading mask: {e}")
        
        elif mask_option == "Draw Rectangle":
            st.info("Draw a rectangle on the source image")
            col_rect1, col_rect2 = st.columns(2)
            
            with col_rect1:
                st.image(img1_resized, caption="Source Image", use_column_width=True)
                x1 = st.slider("X1", 0, target_resolution, target_resolution//4)
                y1 = st.slider("Y1", 0, target_resolution, target_resolution//4)
                x2 = st.slider("X2", 0, target_resolution, 3*target_resolution//4)
                y2 = st.slider("Y2", 0, target_resolution, 3*target_resolution//4)
            
            # Create mask from rectangle
            matcher = EnhancedPixelMatcher(
                imgs=[img1_resized, img2_resized],
                features=torch.cat([feat1, feat2], dim=0),
                config=st.session_state.config,
                img_size=target_resolution
            )
            source_mask = matcher.create_mask_from_region(x1, y1, x2, y2)
            
            with col_rect2:
                # Display mask overlay
                mask_overlay = np.array(img1_resized).copy()
                mask_overlay[source_mask > 0] = [255, 0, 0]  # Red overlay
                st.image(mask_overlay, caption="Mask Overlay", use_column_width=True)
        
        elif mask_option == "Synthetic Mask":
            mask_type = st.selectbox("Mask Type", ["circle", "rectangle", "polygon"])
            source_mask = st.session_state.mask_processor.create_synthetic_mask(
                target_size=(target_resolution, target_resolution),
                mask_type=mask_type
            )
            st.image(source_mask * 255, caption=f"Synthetic {mask_type} mask", use_column_width=True)
        
        # Optional target mask
        use_target_mask = st.checkbox("Use Target Mask")
        if use_target_mask:
            target_mask_option = st.radio("Target Mask Source", ["Upload", "Synthetic"])
            
            if target_mask_option == "Upload":
                uploaded_target_mask = st.file_uploader("Upload Target Mask", type=['png', 'jpg', 'jpeg', 'json'])
                if uploaded_target_mask:
                    try:
                        target_mask = st.session_state.mask_processor.load_mask(
                            uploaded_target_mask.name,
                            target_size=(target_resolution, target_resolution)
                        )
                        st.success("Target mask loaded successfully!")
                    except Exception as e:
                        st.error(f"Error loading target mask: {e}")
            
            else:  # Synthetic
                target_mask_type = st.selectbox("Target Mask Type", ["circle", "rectangle", "polygon"])
                target_mask = st.session_state.mask_processor.create_synthetic_mask(
                    target_size=(target_resolution, target_resolution),
                    mask_type=target_mask_type
                )
                st.image(target_mask * 255, caption=f"Synthetic target {target_mask_type} mask", use_column_width=True)
        
        # Perform mask matching
        if source_mask is not None:
            if st.button("Perform Mask Matching"):
                with st.spinner("Performing mask matching..."):
                    matcher = EnhancedPixelMatcher(
                        imgs=[img1_resized, img2_resized],
                        features=torch.cat([feat1, feat2], dim=0),
                        config=st.session_state.config,
                        img_size=target_resolution,
                        patch_mode=patch_mode,
                        selection_mode=selection_mode,
                        softargmax_temp=softargmax_temp,
                        threshold_ratio=threshold_ratio
                    )
                    
                    try:
                        result = matcher.match_with_mask(source_mask, target_mask)
                        
                        # Display results
                        st.success("Mask matching completed!")
                        
                        col_result1, col_result2 = st.columns(2)
                        with col_result1:
                            st.metric("Confidence", f"{result['confidence']:.3f}")
                            st.metric("Source Mask Area", result['source_mask_area'])
                            if result['target_mask_area']:
                                st.metric("Target Mask Area", result['target_mask_area'])
                        
                        with col_result2:
                            best_y, best_x = result['best_match']
                            st.metric("Best Match X", best_x)
                            st.metric("Best Match Y", best_y)
                        
                        # Display top matches
                        st.subheader("Top 5 Matches")
                        for i, (y, x, score) in enumerate(result['top_k_matches']):
                            st.write(f"{i+1}. Position ({x}, {y}) - Score: {score:.3f}")
                        
                        # Visualization
                        if st.button("Show Visualization"):
                            matcher.visualize_mask_matching(source_mask, target_mask, result)
                    
                    except Exception as e:
                        st.error(f"Error during mask matching: {e}")
    
    # Footer
    st.markdown("---")
    st.markdown("**DINOv2 Feature Matching Demo** - Powered by Meta AI's DINOv2")

if __name__ == "__main__":
    main()