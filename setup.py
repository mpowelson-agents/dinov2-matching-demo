#!/usr/bin/env python3
"""
Setup script for DINOv2 Matching Demo package.
"""

from setuptools import setup, find_packages
import os

# Read the README file
def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements
def read_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="dinov2-matching-demo",
    version="1.0.0",
    author="DINOv2 Matching Demo Team",
    author_email="contact@example.com",
    description="Interactive visualization of pixel-level feature correspondences using DINOv2",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/dinov2-matching-demo",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Processing",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "flake8>=3.8",
            "mypy>=0.800",
        ],
        "docs": [
            "sphinx>=4.0",
            "sphinx-rtd-theme>=1.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "dinov2-server=dinov2_matching_demo.core.dino_server:main",
            "dinov2-streamlit=dinov2_matching_demo.web.streamlit_app:main",
            "dinov2-mask-labeler=dinov2_matching_demo.cli.mask_labeler:main",
            "dinov2-demo=dinov2_matching_demo.scripts.see_features_dinov2:main",
        ],
    },
    include_package_data=True,
    package_data={
        "dinov2_matching_demo": [
            "configs/*.yaml",
            "configs/*.yml",
        ],
    },
    zip_safe=False,
    keywords="dinov2, computer-vision, feature-matching, deep-learning, pytorch",
    project_urls={
        "Bug Reports": "https://github.com/yourusername/dinov2-matching-demo/issues",
        "Source": "https://github.com/yourusername/dinov2-matching-demo",
        "Documentation": "https://dinov2-matching-demo.readthedocs.io/",
    },
)