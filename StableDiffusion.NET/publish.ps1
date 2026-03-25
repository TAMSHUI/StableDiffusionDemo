# Publish StableDiffusionNPU as single-file ARM64 exe
# Usage: .\publish.ps1

$ErrorActionPreference = "Stop"

Write-Host "Building StableDiffusionNPU (ARM64 single-file)..." -ForegroundColor Cyan

dotnet publish `
    -c Release `
    -r win-arm64 `
    --self-contained true `
    -p:PublishSingleFile=true `
    -p:IncludeNativeLibrariesForSelfExtract=true `
    -p:EnableCompressionInSingleFile=true

$publishDir = "bin\Release\net9.0-windows\win-arm64\publish"
$exe = Join-Path $publishDir "StableDiffusionNPU.exe"

if (Test-Path $exe) {
    $size = (Get-Item $exe).Length / 1MB
    Write-Host "`nBuild successful!" -ForegroundColor Green
    Write-Host "Output: $publishDir\StableDiffusionNPU.exe" -ForegroundColor Green
    Write-Host "Size: $([math]::Round($size, 1)) MB" -ForegroundColor Green
    Write-Host "`nTo run, place the exe next to the 'model' directory containing:" -ForegroundColor Yellow
    Write-Host "  model\tokenizer.json"
    Write-Host "  model\text_encoder.onnx"
    Write-Host "  model\unet.onnx"
    Write-Host "  model\vae.onnx"
    Write-Host "  model\translator\  (encoder.onnx, decoder_no_past.onnx, vocab.json, ...)"
} else {
    Write-Host "Build failed — exe not found." -ForegroundColor Red
    exit 1
}
