# ============================================================
# StableDiffusionNPU — 一键打包部署脚本
# 生成可直接拷贝到高通机器上双击运行的完整部署包
# ============================================================

param(
    [string]$ModelDir = "..\model",
    [string]$OutputDir = "..\dist\deploy"
)

$ErrorActionPreference = "Stop"
$ProjectDir = $PSScriptRoot
$ModelDir = Resolve-Path (Join-Path $ProjectDir $ModelDir)

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  StableDiffusionNPU 部署打包" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# ---- Step 1: Publish self-contained (trimmed) ----
Write-Host "[1/4] 编译发布 (ARM64 自包含)..." -ForegroundColor Yellow
Push-Location $ProjectDir
dotnet publish -c Release -r win-arm64 --self-contained true `
    -verbosity:minimal
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "编译失败" }
Pop-Location

$publishDir = Join-Path $ProjectDir "bin\Release\net9.0-windows\win-arm64\publish"
$exePath = Join-Path $publishDir "StableDiffusionNPU.exe"
if (-not (Test-Path $exePath)) { throw "找不到编译产物: $exePath" }

# ---- Step 2: Create deployment folder ----
Write-Host "[2/4] 创建部署目录..." -ForegroundColor Yellow
$deployDir = Join-Path (Resolve-Path (Join-Path $ProjectDir "..")) "dist\deploy\StableDiffusionNPU"
if (Test-Path $deployDir) { Remove-Item $deployDir -Recurse -Force }
New-Item $deployDir -ItemType Directory -Force | Out-Null
New-Item "$deployDir\model" -ItemType Directory -Force | Out-Null
New-Item "$deployDir\model\translator" -ItemType Directory -Force | Out-Null
New-Item "$deployDir\output" -ItemType Directory -Force | Out-Null

# ---- Step 3: Copy files ----
Write-Host "[3/4] 复制文件..." -ForegroundColor Yellow

# Copy all publish output files (exe + runtime DLLs + native QNN DLLs)
$runtimeFiles = Get-ChildItem $publishDir -File | Where-Object { $_.Extension -ne '.pdb' }
$runtimeCount = 0
$runtimeSizeMB = 0
foreach ($f in $runtimeFiles) {
    Copy-Item $f.FullName $deployDir -Force
    $runtimeSizeMB += $f.Length / 1MB
    $runtimeCount++
}
Write-Host "  + 运行时文件: $runtimeCount 个 ($([math]::Round($runtimeSizeMB,0)) MB)" -ForegroundColor Green

# Copy SD model files (only what's needed, skip zip/test images)
$sdModelFiles = @(
    "text_encoder.onnx",
    "text_encoder_qairt_context.bin",
    "unet.onnx",
    "unet_qairt_context.bin",
    "vae.onnx",
    "vae_qairt_context.bin",
    "tokenizer.json",
    "metadata.yaml"
)
foreach ($f in $sdModelFiles) {
    $src = Join-Path $ModelDir $f
    if (Test-Path $src) {
        $sizeMB = [math]::Round((Get-Item $src).Length / 1MB, 1)
        Write-Host "  + model\$f ($sizeMB MB)" -ForegroundColor Green
        Copy-Item $src "$deployDir\model\" -Force
    } else {
        Write-Host "  ! model\$f (未找到, 跳过)" -ForegroundColor DarkYellow
    }
}

# Copy translator model files
$translatorFiles = @(
    "encoder.onnx",
    "decoder_no_past.onnx",
    "vocab.json",
    "source.spm",
    "target.spm",
    "config.json",
    "generation_config.json",
    "tokenizer_config.json"
)
foreach ($f in $translatorFiles) {
    $src = Join-Path $ModelDir "translator\$f"
    if (Test-Path $src) {
        $sizeMB = [math]::Round((Get-Item $src).Length / 1MB, 1)
        Write-Host "  + model\translator\$f ($sizeMB MB)" -ForegroundColor Green
        Copy-Item $src "$deployDir\model\translator\" -Force
    } else {
        Write-Host "  ! model\translator\$f (未找到, 跳过)" -ForegroundColor DarkYellow
    }
}

# Create README
@"
============================================
  Stable Diffusion NPU Demo — 快速部署
============================================

使用方法:
  1. 将整个 StableDiffusionNPU 文件夹拷贝到目标机器(高通骁龙 ARM64)
  2. 双击 StableDiffusionNPU.exe 即可运行
  3. 无需安装任何运行时或依赖

系统要求:
  - Windows 11 ARM64 (Snapdragon X Elite / X Plus)
  - 无需安装 .NET、Python 或其他运行时

文件说明:
  StableDiffusionNPU.exe  — 主程序 (自包含, 无需安装.NET)
  model\                  — AI 模型文件 (不可删除)
  output\                 — 生成图像保存目录

技术信息:
  - Stable Diffusion v2.1 (Qualcomm QNN 预编译)
  - ONNX Runtime 1.24.4 + QNN Execution Provider
  - 内置中文→英文翻译 (MarianMT)
  - .NET 9 自包含发布
"@ | Set-Content "$deployDir\使用说明.txt" -Encoding UTF8

# ---- Step 4: Summary ----
Write-Host ""
Write-Host "[4/4] 打包完成!" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Cyan

$totalSize = (Get-ChildItem $deployDir -Recurse -File | Measure-Object Length -Sum).Sum
$totalMB = [math]::Round($totalSize / 1MB, 0)
$totalGB = [math]::Round($totalSize / 1GB, 2)
$fileCount = (Get-ChildItem $deployDir -Recurse -File).Count

Write-Host "部署目录: $deployDir" -ForegroundColor White
Write-Host "文件数量: $fileCount" -ForegroundColor White
Write-Host "总大小:   $totalMB MB ($totalGB GB)" -ForegroundColor White
Write-Host ""
Write-Host "部署步骤:" -ForegroundColor Yellow
Write-Host '  1. 将 "StableDiffusionNPU" 文件夹拷贝到目标机器' -ForegroundColor White
Write-Host "  2. 双击 StableDiffusionNPU.exe" -ForegroundColor White
Write-Host "============================================" -ForegroundColor Cyan
