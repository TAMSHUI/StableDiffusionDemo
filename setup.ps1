<#
.SYNOPSIS
    Setup script for Stable Diffusion NPU Demo on Windows 11
.DESCRIPTION
    Creates a Python virtual environment and installs all required dependencies.
    Optionally installs onnxruntime-qnn for Qualcomm NPU support.
#>

param(
    [string]$EnvName = "sd_npu_demo",
    [switch]$WithNPU,
    [switch]$SkipVenv
)

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  Stable Diffusion NPU Demo - Setup Script  " -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# Check Python
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    Write-Host "[ERROR] Python not found. Please install Python 3.10+ first." -ForegroundColor Red
    exit 1
}

$pyVersion = python --version 2>&1
Write-Host "[INFO] Found: $pyVersion" -ForegroundColor Green

# Create virtual environment
if (-not $SkipVenv) {
    $venvPath = Join-Path $PSScriptRoot $EnvName

    if (Test-Path $venvPath) {
        Write-Host "[INFO] Virtual environment '$EnvName' already exists." -ForegroundColor Yellow
    } else {
        Write-Host "[INFO] Creating virtual environment '$EnvName'..." -ForegroundColor Cyan
        python -m venv $venvPath
        Write-Host "[OK] Virtual environment created." -ForegroundColor Green
    }

    # Activate
    $activateScript = Join-Path $venvPath "Scripts\Activate.ps1"
    if (Test-Path $activateScript) {
        Write-Host "[INFO] Activating virtual environment..." -ForegroundColor Cyan
        & $activateScript
    } else {
        Write-Host "[ERROR] Cannot find activation script at $activateScript" -ForegroundColor Red
        exit 1
    }
}

# Upgrade pip
Write-Host "[INFO] Upgrading pip..." -ForegroundColor Cyan
python -m pip install --upgrade pip

# Install requirements
$reqFile = Join-Path $PSScriptRoot "requirements.txt"
if (Test-Path $reqFile) {
    Write-Host "[INFO] Installing dependencies from requirements.txt..." -ForegroundColor Cyan
    pip install -r $reqFile
} else {
    Write-Host "[WARNING] requirements.txt not found. Installing core packages..." -ForegroundColor Yellow
    pip install PySide6 numpy Pillow transformers diffusers torch onnxruntime
}

# Optionally install QNN provider for NPU
if ($WithNPU) {
    Write-Host ""
    Write-Host "[INFO] Installing onnxruntime-qnn for Qualcomm NPU support..." -ForegroundColor Cyan
    pip install onnxruntime-qnn
    Write-Host "[OK] NPU support installed." -ForegroundColor Green
}

# Create model and output directories
$modelDir = Join-Path $PSScriptRoot "model"
$outputDir = Join-Path $PSScriptRoot "output"
if (-not (Test-Path $modelDir)) { New-Item -ItemType Directory -Path $modelDir | Out-Null }
if (-not (Test-Path $outputDir)) { New-Item -ItemType Directory -Path $outputDir | Out-Null }

Write-Host ""
Write-Host "============================================" -ForegroundColor Green
Write-Host "  Setup Complete!                           " -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:" -ForegroundColor White
Write-Host "  1. Download ONNX models from:" -ForegroundColor White
Write-Host "     https://huggingface.co/qualcomm/Stable-Diffusion-v2.1" -ForegroundColor Cyan
Write-Host "  2. Extract model files to: $modelDir" -ForegroundColor White
Write-Host "  3. Run the application:" -ForegroundColor White
Write-Host "     python main.py" -ForegroundColor Yellow
Write-Host ""
