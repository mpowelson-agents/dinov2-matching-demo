# 🔍 DINOv2 Feature Matching Demo

This demo allows you to interactively visualize pixel-level feature correspondences between two images using **DINOv2** features. The application now supports both point-based and mask-based matching, with full Docker support and GPU acceleration.

## 🚀 Quick Start with Docker

### Prerequisites
- Docker with NVIDIA Container Toolkit (for GPU support)
- NVIDIA GPU with CUDA support (recommended)

### Build and Run

1. **Build the Docker image:**
```bash
docker build -t dinov2-matching-demo .
```

2. **Run with GPU support:**
```bash
docker run --gpus all -p 8501:8501 -p 2096:2096 dinov2-matching-demo
```

3. **Run without GPU (CPU only):**
```bash
docker run -p 8501:8501 -p 2096:2096 dinov2-matching-demo
```

4. **Access the application:**
   - Open your browser and go to `http://localhost:8501`
   - The DINOv2 server will be running on port 2096

### Docker Options

- **Mount volumes for persistent data:**
```bash
docker run --gpus all -p 8501:8501 -p 2096:2096 \
  -v $(pwd)/images:/app/images \
  -v $(pwd)/masks:/app/masks \
  dinov2-matching-demo
```

- **Use custom configuration:**
```bash
docker run --gpus all -p 8501:8501 -p 2096:2096 \
  -v $(pwd)/config.yaml:/app/config.yaml \
  dinov2-matching-demo
```

---

## 🧠 Overview

Using powerful vision transformer embeddings from DINOv2, this tool lets you:
- **Point Matching**: Click on one image and instantly see the best-matching point in the second image
- **Mask Matching**: Use segmentation masks to match entire regions between images
- **Interactive Visualization**: Real-time visualization of feature correspondences and similarity maps

It's ideal for visualizing self-supervised feature representations and understanding how DINOv2 perceives image similarity.

---

## 📦 Requirements

### For Docker (Recommended)
- Docker with NVIDIA Container Toolkit
- NVIDIA GPU with CUDA support

### For Local Development
This repository has been tested with the following packages:
- `torch==2.7.1`
- `xformers==0.0.31.post1`
- `triton`
- `Pillow`
- `Flask`
- `streamlit`
- `opencv-python`
- `PyYAML`
- `pytest`

Make sure your environment has a working GPU setup for efficient feature extraction.

---

## ⚙️ Configuration

The application uses a YAML configuration file (`config.yaml`) for all settings. You can customize:

### Model Settings
```yaml
model:
  type: "dinov2_vitb14"  # Model variant
  stride: 16
  patch_size: 14
  device: "cuda"
```

### Image Processing
```yaml
image:
  target_resolution: 640
  background_color: 255
  resize: true
```

### Matching Settings
```yaml
matching:
  window_size: 1
  patch_mode: "single"  # "single", "avg", "patch"
  selection_mode: "argmax"  # "argmax", "softargmax", "threshold_centroid", "gaussian_centroid"
  softargmax_temperature: 0.05
  threshold_ratio: 0.5
```

### Server Settings
```yaml
server:
  host: "0.0.0.0"
  port: 2096
  timeout: 30
```

### Override Configuration
You can override any setting by:
1. Modifying `config.yaml`
2. Using environment variables (e.g., `DINO_MODEL_TYPE=dinov2_vits14`)
3. Using the Streamlit interface sidebar

---

## 🖼️ Usage

### 1. Start the DINOv2 Feature Server

```bash
python dino_server.py
```

This starts a local server that extracts features using DINOv2. Make sure it stays running in the background while using the demo.

### 2. Launch the Interactive Demo

#### Option A: Streamlit App (Recommended)
```bash
streamlit run streamlit_app.py
```

#### Option B: Command Line Interface
```bash
python see_features_dinov2.py image1.png image2.png
```

### 3. Using the Application

#### Point Matching
1. Upload or select your source and target images
2. Choose "Point Matching" mode
3. Click "Start Interactive Matching"
4. Click on the source image to see the best match in the target image

#### Mask Matching
1. Upload or select your source and target images
2. Choose "Mask Matching" mode
3. Create or upload a source mask:
   - **Upload Mask**: Upload a PNG/JPG mask or COCO JSON
   - **Draw Rectangle**: Use sliders to define a rectangular region
   - **Synthetic Mask**: Generate circle, rectangle, or polygon masks
4. Optionally create a target mask to constrain matching
5. Click "Perform Mask Matching" to see results

---

## 🎨 Mask Support

The application supports multiple mask formats and creation methods:

### Supported Formats
- **PNG/JPG**: Image-based masks with transparency or grayscale
- **COCO JSON**: Standard COCO annotation format
- **Synthetic**: Programmatically generated masks for testing

### Creating Masks

#### Using the Mask Labeler Tool
```bash
python mask_labeler.py your_image.png -o mask.png
```

**Instructions:**
1. Click to add points to the polygon
2. Press 'r' to reset/clear all points
3. Press 's' or Enter to save the mask
4. Press 'q' to quit without saving

#### Using the Streamlit Interface
1. Select "Mask Matching" mode
2. Choose your preferred mask creation method
3. Follow the on-screen instructions

### Mask Processing
- Automatic resizing to target resolution
- Validation for minimum area and format
- Support for transparency and grayscale masks
- COCO format parsing and conversion

---

## 🧪 Testing

Run the test suite to verify mask functionality:

```bash
# Run all tests
pytest test_mask_functionality.py -v

# Run specific test categories
pytest test_mask_functionality.py::TestMaskProcessor -v
pytest test_mask_functionality.py::TestEnhancedPixelMatcher -v
pytest test_mask_functionality.py::TestConfiguration -v
```

The tests include:
- Synthetic mask creation and validation
- Mask loading and saving
- Enhanced pixel matcher functionality
- Configuration system
- Batch processing capabilities

---

## 🛠️ Development

### Project Structure
```
.
├── dino_server.py              # DINOv2 feature extraction server
├── streamlit_app.py            # Main Streamlit application
├── see_features_dinov2.py      # Command-line interface
├── pixel_matcher.py            # Original pixel matcher
├── enhanced_pixel_matcher.py   # Enhanced matcher with mask support
├── mask_processor.py           # Mask processing utilities
├── mask_labeler.py             # CLI mask labeling tool
├── config_loader.py            # Configuration management
├── config.yaml                 # Configuration file
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Docker configuration
├── test_mask_functionality.py  # Unit tests
└── README.md                   # This file
```

### Adding New Features
1. **New Mask Formats**: Extend `MaskProcessor.load_mask()`
2. **New Matching Algorithms**: Extend `EnhancedPixelMatcher`
3. **Configuration Options**: Add to `config.yaml` and `ConfigLoader`

### Performance Optimization
- Use GPU acceleration for feature extraction
- Adjust `target_resolution` based on your needs
- Use appropriate `patch_mode` and `selection_mode` for your use case
- Consider batch processing for multiple masks

---

## 🔧 Troubleshooting

### Common Issues

**Docker GPU Issues:**
```bash
# Check NVIDIA Docker installation
docker run --rm --gpus all nvidia/cuda:12.1-base-ubuntu22.04 nvidia-smi
```

**Server Connection Issues:**
- Ensure `dino_server.py` is running on port 2096
- Check firewall settings
- Verify CUDA installation

**Memory Issues:**
- Reduce `target_resolution` in config
- Use smaller model variants
- Close other GPU applications

**Mask Loading Issues:**
- Ensure mask format is supported
- Check mask file integrity
- Verify minimum mask area requirements

### Debug Mode
Enable debug logging by setting environment variable:
```bash
export DEBUG=1
```

---

## 📁 Example

<p align="center">
  <img src="docs/demo_screenshot.png" width="600" alt="DINOv2 Pixel Matching Demo Screenshot">
</p>

---

## 🧠 Credits

- [DINOv2 by Meta AI](https://github.com/facebookresearch/dinov2)
- Built with Streamlit, OpenCV, and PyTorch

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.
