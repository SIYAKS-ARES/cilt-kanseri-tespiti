"""
Cilt Kanseri Tespit Sistemi - Setup Configuration
"""

from setuptools import setup, find_packages
from pathlib import Path

# README dosyasını oku
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

setup(
    name="cilt-kanseri-tespiti",
    version="1.0.0",
    description="Yapay Zeka Destekli Cilt Kanseri Tespit Sistemi",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Sıya Aksareş",
    author_email="",  # Email eklenebilir
    url="https://github.com/siyaksares/cilt-kanseri-tespiti",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "Flask>=3.0.0",
        "python-dotenv>=1.0.1",
        "Werkzeug>=3.0.0",
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "opencv-python>=4.8.0",
        "Pillow>=10.0.0",
        "numpy>=1.24.0",
        "openai>=1.35.0",
        "anthropic>=0.34.0",
        "google-generativeai>=0.8.2",
        "python-dateutil>=2.8.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
        ],
        "production": [
            "gunicorn>=21.0.0",
            "psutil>=5.9.0",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Healthcare Industry",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
    ],
)

