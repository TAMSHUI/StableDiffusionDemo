# Stable Diffusion NPU Demo — Windows 11 原生应用

一个基于 **Qualcomm Snapdragon NPU** 的 Stable Diffusion 文本生成图像演示应用，采用 Windows 11 Fluent Design 风格界面。

![Stable Diffusion NPU Demo](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-apps/apps/stable_diffusion_windows/app_screen.png)

## 功能特性

- **NPU 加速推理** — 通过 ONNX Runtime QNN 执行提供程序在 Qualcomm NPU 上运行 Stable Diffusion v2.1
- **Windows 11 原生 UI** — 采用 Fluent Design 风格，暗色主题，Segoe UI 字体
- **实时进度显示** — 每个去噪步骤的进度和耗时
- **性能指标面板** — 文本编码、去噪、VAE 解码各阶段耗时统计
- **快捷提示词** — 内置多个预设提示词，一键使用
- **图像保存** — 生成的图像可保存为 PNG/JPEG 格式

## 系统要求

| 项目 | 要求 |
|------|------|
| 操作系统 | Windows 11 (推荐 ARM64 设备) |
| Python | 3.10 或更高版本 |
| 硬件 | Snapdragon X Elite/Plus (NPU 加速) 或任意 x86-64 CPU |
| 内存 | 16GB+ 推荐 |
| 磁盘 | ~2GB (模型文件) |

## 快速开始

### 1. 安装依赖

**方式 A — 使用安装脚本 (推荐):**

```powershell
# 基础安装 (CPU 模式)
.\setup.ps1

# 包含 NPU 支持 (Snapdragon 设备)
.\setup.ps1 -WithNPU
```

**方式 B — 手动安装:**

```powershell
python -m venv sd_npu_demo
.\sd_npu_demo\Scripts\Activate.ps1
pip install -r requirements.txt

# 可选：安装 NPU 支持
pip install onnxruntime-qnn
```

### 2. 下载模型

从 [Qualcomm HuggingFace Repo](https://huggingface.co/qualcomm/Stable-Diffusion-v2.1) 下载预编译 ONNX 模型：

1. 根据设备选择对应版本 (如 `Snapdragon® X Elite`)
2. 下载 `PRECOMPILED_QNN_ONNX` 格式的模型文件
3. 解压到 `model/` 目录

预期的模型目录结构：

```
model/
  ├── text_encoder.onnx
  ├── text_encoder_qairt_context.bin   (可选，NPU 加速用)
  ├── unet.onnx
  ├── unet_qairt_context.bin           (可选，NPU 加速用)
  ├── vae.onnx
  └── vae_qairt_context.bin            (可选，NPU 加速用)
```

### 3. 运行应用

```powershell
python main.py
```

**命令行参数：**

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model-dir` | 模型文件目录路径 | `./model` |
| `--verbose` | 启用详细日志 | 关闭 |

```powershell
# 指定模型目录
python main.py --model-dir "D:\models\sd21"

# 启用详细日志
python main.py --verbose
```

## 项目结构

```
StableDiffusion/
├── main.py                 # 应用入口
├── requirements.txt        # Python 依赖
├── setup.ps1              # 安装脚本
├── README.md              # 本文档
├── app/
│   ├── __init__.py
│   ├── npu_engine.py      # NPU 推理引擎 (ONNX Runtime)
│   ├── pipeline.py        # Stable Diffusion 推理管线
│   └── ui/
│       ├── __init__.py
│       ├── main_window.py # 主窗口 GUI
│       └── styles.py      # Windows 11 Fluent Design 主题
├── model/                 # ONNX 模型文件 (需下载)
└── output/                # 生成的图像
```

## 架构说明

```
┌──────────────────────────────────────────┐
│           MainWindow (PySide6)           │
│  ┌────────────┐  ┌───────────────────┐   │
│  │ 控制面板    │  │  图像预览区域      │   │
│  │ - 提示词    │  │                   │   │
│  │ - 参数设置  │  │   512×512 预览    │   │
│  │ - 生成按钮  │  │                   │   │
│  │ - 进度条    │  │                   │   │
│  └─────┬──────┘  └─────────▲─────────┘   │
│        │                   │             │
│  ┌─────▼───────────────────┴─────────┐   │
│  │        StableDiffusionPipeline    │   │
│  │  Tokenizer → TextEncoder → UNet   │   │
│  │                  → Scheduler      │   │
│  │                  → VAE Decoder    │   │
│  └─────────────────┬─────────────────┘   │
│                    │                     │
│  ┌─────────────────▼─────────────────┐   │
│  │        NPUEngine                  │   │
│  │  ONNX Runtime + QNN EP            │   │
│  │  (自动检测 NPU / 回退到 CPU)      │   │
│  └───────────────────────────────────┘   │
│          ┌───────────────┐               │
│          │ 性能指标面板   │               │
│          │ 各阶段耗时统计 │               │
│          └───────────────┘               │
└──────────────────────────────────────────┘
```

## NPU vs CPU

| 指标 | NPU (Snapdragon X Elite) | CPU (参考) |
|------|--------------------------|------------|
| 文本编码 | ~50ms | ~200ms |
| 单步去噪 | ~150ms | ~2000ms |
| VAE 解码 | ~100ms | ~500ms |
| 20步总耗时 | ~5s | ~45s |

> 注：实际性能因硬件配置和模型版本而异。

## 故障排除

**Q: 提示 "NPU not available"**
A: 确保已安装 `onnxruntime-qnn` 包，且运行在 Snapdragon X Elite/Plus 设备上。应用会自动回退到 CPU 模式。

**Q: 模型加载失败**
A: 请检查 `model/` 目录下是否有完整的 `.onnx` 文件。参考上方"下载模型"章节。

**Q: 生成质量不佳**
A: 尝试增加推理步数 (建议 20-30)，调整引导强度 (建议 7.0-8.5)。

## 致谢

- [Qualcomm AI Hub Apps](https://github.com/qualcomm/ai-hub-apps) — 原始 CLI 演示
- [Stable Diffusion v2.1](https://huggingface.co/stabilityai/stable-diffusion-2-1) — 模型
- [ONNX Runtime](https://onnxruntime.ai/) — 推理框架
- [PySide6](https://doc.qt.io/qtforpython-6/) — GUI 框架

## 许可证

BSD-3-Clause
