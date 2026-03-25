<#
.SYNOPSIS
    构建 Stable Diffusion NPU Demo 离线安装包
.DESCRIPTION
    将所有依赖项（Python wheel包、模型文件、源码）打包为一个可离线部署的安装包。
    市场部门可在活动现场无需网络即可一键部署运行。
#>

$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot
$BuildDir = Join-Path $ProjectRoot "dist\offline_build"
$WheelDir = Join-Path $BuildDir "wheels"
$OutputZip = Join-Path $ProjectRoot "dist\StableDiffusionNPU_v1.0_Offline.zip"

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Stable Diffusion NPU Demo - 离线安装包构建工具" -ForegroundColor Cyan
Write-Host "  版本: 1.0 | 目标: Snapdragon X Elite" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# 1. 清理旧构建
if (Test-Path $BuildDir) {
    Write-Host "[1/6] 清理旧构建目录..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $BuildDir
}
New-Item -ItemType Directory -Path $BuildDir | Out-Null
New-Item -ItemType Directory -Path $WheelDir | Out-Null

# 2. 下载所有 wheel 包（离线用）
Write-Host "[2/6] 下载 Python wheel 依赖包 (ARM64)..." -ForegroundColor Cyan
$reqFile = Join-Path $ProjectRoot "requirements.txt"
pip download -r $reqFile -d $WheelDir --python-version 3.12 --platform win_arm64 --only-binary=:all: 2>&1 | ForEach-Object {
    if ($_ -match "Saved|Downloading") { Write-Host "  $_" -ForegroundColor Gray }
}
# Also download onnxruntime-qnn separately
pip download onnxruntime-qnn -d $WheelDir --python-version 3.12 --platform win_arm64 --only-binary=:all: 2>&1 | ForEach-Object {
    if ($_ -match "Saved|Downloading") { Write-Host "  $_" -ForegroundColor Gray }
}
Write-Host "  Wheel 包下载完成: $(Get-ChildItem $WheelDir -Filter '*.whl' | Measure-Object | Select-Object -ExpandProperty Count) 个" -ForegroundColor Green

# 3. 复制源码
Write-Host "[3/6] 复制应用程序源码..." -ForegroundColor Cyan
$sourceFiles = @(
    "main.py", "requirements.txt", "setup.ps1", "download_models.py",
    "README.md", "MILESTONE_1.0.txt"
)
foreach ($f in $sourceFiles) {
    Copy-Item (Join-Path $ProjectRoot $f) (Join-Path $BuildDir $f)
}
# Copy app package
Copy-Item -Recurse (Join-Path $ProjectRoot "app") (Join-Path $BuildDir "app") -Exclude "__pycache__"
# Remove __pycache__ from copied app
Get-ChildItem -Path (Join-Path $BuildDir "app") -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force

# 4. 复制模型文件
Write-Host "[4/6] 复制模型文件 (~1.3GB)..." -ForegroundColor Cyan
$modelDest = Join-Path $BuildDir "model"
New-Item -ItemType Directory -Path $modelDest | Out-Null
$modelFiles = @(
    "metadata.yaml", "tokenizer.json",
    "text_encoder.onnx", "text_encoder_qairt_context.bin",
    "unet.onnx", "unet_qairt_context.bin",
    "vae.onnx", "vae_qairt_context.bin"
)
foreach ($f in $modelFiles) {
    $src = Join-Path $ProjectRoot "model\$f"
    if (Test-Path $src) {
        Copy-Item $src (Join-Path $modelDest $f)
        $sizeMB = [math]::Round((Get-Item $src).Length / 1MB, 1)
        Write-Host "  $f ($sizeMB MB)" -ForegroundColor Gray
    } else {
        Write-Host "  [WARN] $f 未找到" -ForegroundColor Yellow
    }
}

# 5. 创建一键安装/运行脚本
Write-Host "[5/6] 生成一键部署脚本..." -ForegroundColor Cyan

# Install script
$installScript = @'
<#
.SYNOPSIS
    Stable Diffusion NPU Demo - 一键离线安装
.DESCRIPTION
    在无网络环境下安装所有依赖并配置环境。
    运行前请确保系统已安装 Python 3.10+ (ARM64)。
#>

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Stable Diffusion NPU Demo 离线安装" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check Python
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Host "[ERROR] 未找到 Python。请先安装 Python 3.10+ (ARM64)。" -ForegroundColor Red
    Write-Host "  下载地址: https://www.python.org/downloads/" -ForegroundColor Yellow
    pause
    exit 1
}
Write-Host "[OK] $(python --version)" -ForegroundColor Green

# Create venv
$venvPath = Join-Path $Root "venv"
if (-not (Test-Path $venvPath)) {
    Write-Host "[1/3] 创建 Python 虚拟环境..." -ForegroundColor Cyan
    python -m venv $venvPath
} else {
    Write-Host "[1/3] 虚拟环境已存在" -ForegroundColor Green
}

# Activate
$activate = Join-Path $venvPath "Scripts\Activate.ps1"
& $activate

# Install from local wheels
Write-Host "[2/3] 从离线包安装依赖..." -ForegroundColor Cyan
$wheelDir = Join-Path $Root "wheels"
pip install --no-index --find-links $wheelDir PySide6 numpy Pillow tokenizers huggingface-hub onnxruntime-qnn

# Create output dir
$outputDir = Join-Path $Root "output"
if (-not (Test-Path $outputDir)) { New-Item -ItemType Directory -Path $outputDir | Out-Null }

Write-Host ""
Write-Host "[3/3] 安装完成！" -ForegroundColor Green
Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "  运行方式:" -ForegroundColor White
Write-Host "  双击 run.bat 或执行:" -ForegroundColor White
Write-Host "  .\venv\Scripts\python.exe main.py" -ForegroundColor Yellow
Write-Host "========================================" -ForegroundColor Green
Write-Host ""
pause
'@
Set-Content -Path (Join-Path $BuildDir "install.ps1") -Value $installScript -Encoding UTF8

# Run batch file (simplest double-click experience)
$runBat = @'
@echo off
title Stable Diffusion NPU Demo
echo ========================================
echo   Stable Diffusion NPU Demo
echo   Powered by Snapdragon X Elite NPU
echo ========================================
echo.

if exist "venv\Scripts\python.exe" (
    echo Starting application...
    venv\Scripts\python.exe main.py
) else (
    echo [!] Virtual environment not found.
    echo     Please run install.ps1 first.
    echo.
    echo     Right-click install.ps1 ^> Run with PowerShell
    pause
)
'@
Set-Content -Path (Join-Path $BuildDir "run.bat") -Value $runBat -Encoding ASCII

# Quick readme
$quickReadme = @'
=======================================
  Stable Diffusion NPU Demo v1.0
  离线部署指南（市场活动用）
=======================================

前置条件:
  - Windows 11 ARM64 设备 (Snapdragon X Elite)
  - Python 3.10+ ARM64 已安装

部署步骤:
  1. 解压本 ZIP 到任意目录
  2. 右键 install.ps1 → "使用 PowerShell 运行"
     （首次部署需要，约1分钟）
  3. 双击 run.bat 启动应用

使用方法:
  - 应用启动后自动加载 NPU 模型
  - 点击 "加载模型" 按钮
  - 输入提示词或选择预设
  - 点击 "生成图像"
  - 约 4.5 秒后图像生成完成

注意事项:
  - 无需网络连接
  - 首次加载模型约需 3-5 秒
  - 所有生成图像保存在 output/ 目录
=======================================
'@
Set-Content -Path (Join-Path $BuildDir "部署说明.txt") -Value $quickReadme -Encoding UTF8

# 6. 打包
Write-Host "[6/6] 打包为 ZIP..." -ForegroundColor Cyan
$distDir = Join-Path $ProjectRoot "dist"
if (-not (Test-Path $distDir)) { New-Item -ItemType Directory -Path $distDir | Out-Null }
if (Test-Path $OutputZip) { Remove-Item $OutputZip }

Compress-Archive -Path "$BuildDir\*" -DestinationPath $OutputZip -CompressionLevel Optimal

$zipSize = [math]::Round((Get-Item $OutputZip).Length / 1MB, 0)

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host "  离线安装包构建完成！" -ForegroundColor Green
Write-Host "  文件: $OutputZip" -ForegroundColor White
Write-Host "  大小: ~${zipSize} MB" -ForegroundColor White
Write-Host "============================================================" -ForegroundColor Green
Write-Host ""
