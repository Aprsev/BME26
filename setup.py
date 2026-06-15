"""Setup for Neural-Behavior Association Decoder."""

from setuptools import find_packages, setup

setup(
    name="neural-behavior-decoder",
    version="0.1.0",
    description="Preclinical Brain-Computer Decoding Platform — Neural-Behavior Association Decoder",
    author="BCI Decoder Team",
    author_email="dev@example.com",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20",
        "scipy>=1.7",
        "pandas>=1.3",
        "scikit-learn>=1.0",
        "umap-learn>=0.5",
        "networkx>=2.6",
        "statsmodels>=0.13",
        "matplotlib>=3.4",
        "plotly>=5.0",
        "seaborn>=0.11",
        "joblib>=1.1",
        "pydantic>=2.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=4.0",
            "jupyter>=1.0",
            "jupyterlab>=3.0",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
