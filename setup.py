"""
setup.py
=========
Package installation via pip install -e .
Enables `python -m src.xxx` and absolute imports across the project.
"""

from setuptools import find_packages, setup

setup(
    name="urban-traffic-anomaly",
    version="1.0.0",
    description="Urban Traffic Anomaly Detection using Dashcam Footage",
    author="Your Name",
    python_requires=">=3.9",
    packages=find_packages(exclude=["tests*", "scripts*", "docs*"]),
    install_requires=[
        "ultralytics>=8.0.0",
        "deep-sort-realtime>=1.3",
        "opencv-python>=4.8",
        "scikit-learn>=1.4",
        "scipy>=1.12",
        "numpy>=1.24",
        "pandas>=2.0",
        "pyyaml>=6.0",
        "loguru>=0.7",
        "tqdm>=4.65",
        "click>=8.1",
        "rich>=13.0",
        "streamlit>=1.35",
        "plotly>=5.20",
        "matplotlib>=3.8",
        "seaborn>=0.13",
        "filterpy>=1.4",
    ],
    entry_points={
        "console_scripts": [
            "traffic-anomaly=main:cli",
        ],
    },
)
