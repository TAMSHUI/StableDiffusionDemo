# ---------------------------------------------------------------------
# Download Models Script
# Downloads Qualcomm SD 2.1 models for Snapdragon X Elite
# and CLIP tokenizer for text encoding
# ---------------------------------------------------------------------

import os
import sys
import zipfile
import shutil

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

# Snapdragon X Elite PRECOMPILED_QNN_ONNX
MODEL_ZIP_URL = (
    "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/"
    "models/stable_diffusion_v2_1/releases/v0.49.1/"
    "stable_diffusion_v2_1-precompiled_qnn_onnx-w8a16-qualcomm_snapdragon_x_elite.zip"
)
MODEL_ZIP_FILE = "sd21_x_elite.zip"

# CLIP tokenizer from OpenAI
TOKENIZER_REPO = "openai/clip-vit-large-patch14"
TOKENIZER_FILE = "tokenizer.json"


def download_with_progress(url: str, dest: str):
    """Download a file with progress bar using httpx."""
    import httpx

    dest_tmp = dest + ".tmp"
    downloaded = 0

    # Support resume
    if os.path.exists(dest_tmp):
        downloaded = os.path.getsize(dest_tmp)
        print(f"  Resuming from {downloaded / (1024*1024):.1f} MB...")

    headers = {}
    if downloaded > 0:
        headers["Range"] = f"bytes={downloaded}-"

    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=300) as r:
        total = int(r.headers.get("content-length", 0)) + downloaded
        mode = "ab" if downloaded > 0 else "wb"

        with open(dest_tmp, mode) as f:
            for chunk in r.iter_bytes(chunk_size=1024 * 256):
                f.write(chunk)
                downloaded += len(chunk)
                pct = downloaded * 100 / total if total > 0 else 0
                mb = downloaded / (1024 * 1024)
                total_mb = total / (1024 * 1024)
                print(f"\r  {mb:.0f}/{total_mb:.0f} MB ({pct:.1f}%)", end="", flush=True)

    print()
    os.replace(dest_tmp, dest)


def download_tokenizer():
    """Download CLIP tokenizer.json from HuggingFace."""
    dest = os.path.join(MODEL_DIR, TOKENIZER_FILE)
    if os.path.exists(dest):
        print(f"[OK] Tokenizer already exists: {dest}")
        return

    print(f"[1/2] Downloading CLIP tokenizer...")
    try:
        from huggingface_hub import hf_hub_download
        local_path = hf_hub_download(
            repo_id=TOKENIZER_REPO,
            filename=TOKENIZER_FILE,
        )
        shutil.copy2(local_path, dest)
        print(f"  Saved to: {dest}")
    except Exception as e:
        print(f"  [ERROR] Failed to download tokenizer: {e}")
        sys.exit(1)


def download_models():
    """Download and extract Qualcomm ONNX models."""
    zip_path = os.path.join(MODEL_DIR, MODEL_ZIP_FILE)

    # Check if models already extracted
    expected_files = ["text_encoder.onnx", "unet.onnx", "vae.onnx"]
    all_exist = all(os.path.exists(os.path.join(MODEL_DIR, f)) for f in expected_files)
    if all_exist:
        print(f"[OK] Model files already exist in {MODEL_DIR}")
        return

    # Download zip
    if os.path.exists(zip_path):
        print(f"[OK] Zip already downloaded: {zip_path}")
    else:
        print(f"[2/2] Downloading Snapdragon X Elite models (~813 MB)...")
        print(f"  URL: {MODEL_ZIP_URL}")
        download_with_progress(MODEL_ZIP_URL, zip_path)

    # Extract
    print(f"  Extracting to {MODEL_DIR}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        # List contents first
        names = zf.namelist()
        print(f"  Archive contains {len(names)} files:")
        for name in names:
            print(f"    {name}")

        # Extract all files to model dir, flattening any subdirectory
        for info in zf.infolist():
            if info.is_dir():
                continue
            basename = os.path.basename(info.filename)
            if basename:
                target = os.path.join(MODEL_DIR, basename)
                with zf.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                print(f"  Extracted: {basename}")

    print(f"  [OK] Extraction complete!")

    # Verify
    for f in expected_files:
        path = os.path.join(MODEL_DIR, f)
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"  ✓ {f} ({size_mb:.1f} MB)")
        else:
            print(f"  ✗ {f} MISSING!")


def main():
    print("=" * 60)
    print("  Stable Diffusion NPU Demo - Model Downloader")
    print("  Target: Snapdragon® X Elite (PRECOMPILED_QNN_ONNX)")
    print("=" * 60)
    print()

    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Model directory: {MODEL_DIR}\n")

    download_tokenizer()
    print()
    download_models()

    print()
    print("=" * 60)
    print("  Download complete! You can now run the app:")
    print("  python main.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
