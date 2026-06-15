# BME26 — Neural-Behavior Association Decoder
# Makefile for Unix / macOS / WSL
# Usage: make          — create conda environment and install
#        make test     — run tests
#        make clean    — remove environment
#        make help     — show targets

SHELL := /bin/bash
ENV_NAME := bme26
PYTHON ?= 3.11

.PHONY: help env test clean

help:
	@echo "BME26 — Setup & Development Targets"
	@echo "===================================="
	@echo "  make env          Create conda env, install deps + package"
	@echo "  make test         Run pytest"
	@echo "  make clean        Remove conda environment"
	@echo "  make help         Show this message"
	@echo ""
	@echo "Variables:"
	@echo "  PYTHON=3.12       Python version (default: 3.11)"
	@echo ""
	@echo "Examples:"
	@echo "  make env                 # default Python 3.11"
	@echo "  make env PYTHON=3.12     # use Python 3.12"

env:
	@echo "Checking conda..."
	@command -v conda >/dev/null 2>&1 || { echo "ERROR: conda not found. Install Miniconda first."; exit 1; }
	@echo "Creating environment '$(ENV_NAME)' with Python $(PYTHON)..."
	@conda create -n $(ENV_NAME) python=$(PYTHON) -y
	@echo "Activating and installing..."
	@$(eval CONDA_BASE := $(shell conda info --base))
	@source $(CONDA_BASE)/etc/profile.d/conda.sh && \
		conda activate $(ENV_NAME) && \
		pip install --upgrade pip -q && \
		pip install -r requirements.txt && \
		pip install -e . && \
		python -c "import decoder; print('decoder version:', decoder.__version__); print('Import OK')"
	@echo ""
	@echo "Setup complete! Activate with: conda activate $(ENV_NAME)"

test:
	@echo "Running tests..."
	@$(eval CONDA_BASE := $(shell conda info --base))
	@source $(CONDA_BASE)/etc/profile.d/conda.sh && \
		conda activate $(ENV_NAME) && \
		python -m pytest decoder/tests/ -v

clean:
	@echo "Removing environment '$(ENV_NAME)'..."
	@conda env remove -n $(ENV_NAME) -y
	@echo "Done."
