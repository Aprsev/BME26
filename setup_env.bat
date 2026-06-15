@echo off
REM ============================================================================
REM  BME26 — Neural-Behavior Association Decoder
REM  Conda Environment Setup Script for Windows
REM ============================================================================
REM  Usage:
REM    setup_env.bat              — create/update environment
REM    setup_env.bat --help       — show this message
REM    setup_env.bat --recreate   — delete and recreate environment
REM    setup_env.bat --python 3.11 — specify Python version (default 3.11)
REM ============================================================================

setlocal enabledelayedexpansion
set ENV_NAME=bme26
set PYTHON_VERSION=3.11
set RECREATE=0

:parse_args
if "%~1"=="" goto :done_parse
if "%~1"=="--help" goto :show_help
if "%~1"=="-h" goto :show_help
if "%~1"=="--recreate" set RECREATE=1& shift& goto :parse_args
if "%~1"=="-r" set RECREATE=1& shift& goto :parse_args
if "%~1"=="--python" set PYTHON_VERSION=%~2& shift& shift& goto :parse_args
echo [ERROR] Unknown option: %~1
echo        Use --help for usage information.
pause
exit /b 1

:done_parse

echo ============================================================================
echo  BME26 — Environment Setup
echo ============================================================================
echo.
echo  Environment name:    %ENV_NAME%
echo  Python version:      %PYTHON_VERSION%
echo  Recreate if exists:  %RECREATE%
echo.

REM ---- Check conda -----------------------------------------------------------
where conda >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] conda not found in PATH.
    echo.
    echo Please install Miniconda or Anaconda first:
    echo   https://docs.conda.io/en/latest/miniconda.html
    echo.
    pause
    exit /b 1
)
echo [OK] conda found: 
for /f "delims=" %%i in ('conda --version') do echo      %%i

REM ---- Get conda root prefix -------------------------------------------------
for /f "usebackq delims=" %%i in (`conda info --base`) do set CONDA_BASE=%%i
echo      Base: !CONDA_BASE!

REM ---- Check if environment exists -------------------------------------------
conda env list | findstr /b "%ENV_NAME% " >nul
if %ERRORLEVEL% equ 0 (
    if %RECREATE% equ 1 (
        echo [INFO] Removing existing environment '%ENV_NAME%' ...
        call conda env remove -n %ENV_NAME% -y
    ) else (
        echo [INFO] Environment '%ENV_NAME%' already exists.
        echo        Use --recreate to rebuild it.
        exit /b 0
    )
)

REM ---- Create conda environment ------------------------------------------------
echo [STEP 1/5] Creating conda environment '%ENV_NAME%' with Python %PYTHON_VERSION% ...
call conda create -n %ENV_NAME% python=%PYTHON_VERSION% -y
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to create conda environment.
    pause
    exit /b 1
)
echo [OK] Environment created.

REM ---- Activate environment ----------------------------------------------------
echo [STEP 2/5] Activating environment ...
call conda activate %ENV_NAME%
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to activate environment '%ENV_NAME%'.
    echo        Try running: conda activate %ENV_NAME%
    pause
    exit /b 1
)
echo [OK] Activated.

REM ---- Upgrade pip ------------------------------------------------------------
echo [STEP 3/5] Upgrading pip ...
python -m pip install --upgrade pip -q
echo [OK] pip upgraded.

REM ---- Install dependencies ----------------------------------------------------
echo [STEP 4/5] Installing project dependencies ...
echo.
if exist requirements.txt (
    echo Installing from requirements.txt ...
    pip install -r requirements.txt
    if !ERRORLEVEL! neq 0 (
        echo [WARNING] Some dependencies in requirements.txt may have failed.
        echo           Attempting to continue with pip install -e . ...
    )
) else (
    echo [INFO] requirements.txt not found.
)

REM ---- Install package in development mode ------------------------------------
echo.
echo Installing package in development mode ...
pip install -e .
if %ERRORLEVEL% neq 0 (
    echo [ERROR] pip install -e . failed.
    pause
    exit /b 1
)
echo [OK] Package installed.

REM ---- Verify installation ----------------------------------------------------
echo [STEP 5/5] Verifying installation ...
echo.
python -c "import decoder; print('  decoder version:', decoder.__version__); print('  import OK')"
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to import decoder package.
    pause
    exit /b 1
)
echo.
echo ============================================================================
echo  Setup complete!
echo ============================================================================
echo.
echo  To activate the environment, run:
echo      conda activate %ENV_NAME%
echo.
echo  To run tests:
echo      pytest decoder/tests/ -v
echo.
echo  To run the demo pipeline:
echo      cd decoder/examples
echo      python run_pipeline.py
echo.
echo  To launch the notebook tutorial:
echo      jupyter notebook decoder/notebooks/01_full_pipeline_demo.ipynb
echo.
pause
goto :eof

:show_help
echo.
echo  BME26 — Conda Environment Setup Script
echo.
echo  Usage:
echo      setup_env.bat                    Create/update environment
echo      setup_env.bat --recreate         Delete and recreate from scratch
echo      setup_env.bat --python 3.12      Use Python 3.12 (default: 3.11)
echo      setup_env.bat --help             Show this message
echo.
echo  What this script does:
echo    1. Creates a conda environment named 'bme26'
echo    2. Installs Python and core compiler tools
echo    3. Installs all dependencies from requirements.txt
echo    4. Installs the decoder package in editable mode
echo    5. Verifies that the package imports correctly
echo.
pause
goto :eof