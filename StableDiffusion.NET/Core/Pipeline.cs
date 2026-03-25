// Stable Diffusion v2.1 Pipeline — ONNX inference on NPU/CPU
// Zero dependency on torch/transformers/diffusers
// Compatible with Qualcomm AI Hub pre-compiled models

using System.IO;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace StableDiffusionNPU.Core;

public record GenerationConfig(
    string Prompt = "A girl taking a walk at sunset",
    int NumSteps = 20,
    float GuidanceScale = 7.5f,
    int Seed = 47,
    int Height = 512,
    int Width = 512);

public record GenerationResult(
    byte[] ImageRgb,      // HWC RGB uint8 pixel data
    int Width,
    int Height,
    double TotalTimeMs,
    double TextEncodeTimeMs,
    double DenoiseTimeMs,
    double VaeDecodeTimeMs,
    int StepsCompleted,
    string Provider);

public sealed class StableDiffusionPipeline : IDisposable
{
    private const int LatentC = 4;
    private const int MaxTokenLen = 77;

    private readonly string _modelDir;
    private readonly NpuEngine _engine;
    private ClipTokenizer? _tokenizer;
    private EulerDiscreteScheduler? _scheduler;
    private bool _loaded;

    public bool IsLoaded => _loaded;
    public string DeviceInfo => _engine.ActiveProvider;

    public StableDiffusionPipeline(string modelDir)
    {
        _modelDir = modelDir;
        _engine = new NpuEngine();
    }

    public void Load(Action<string, double>? progress = null)
    {
        void Report(string msg, double frac) { progress?.Invoke(msg, frac); }

        Report("正在加载 Tokenizer...", 0.0);
        _tokenizer = new ClipTokenizer();
        _tokenizer.Load(Path.Combine(_modelDir, "tokenizer.json"));

        Report("正在初始化调度器...", 0.1);
        _scheduler = new EulerDiscreteScheduler(
            numTrainTimesteps: 1000,
            betaStart: 0.00085,
            betaEnd: 0.012,
            betaSchedule: "scaled_linear",
            predictionType: "epsilon");

        var models = new (string Name, string File)[]
        {
            ("text_encoder", "text_encoder.onnx"),
            ("unet", "unet.onnx"),
            ("vae", "vae.onnx"),
        };

        for (int i = 0; i < models.Length; i++)
        {
            var (name, file) = models[i];
            double frac = 0.2 + (double)i / models.Length * 0.7;
            Report($"正在加载模型: {name}...", frac);
            _engine.LoadModel(name, Path.Combine(_modelDir, file));
        }

        Report("所有模型加载完成!", 1.0);
        _loaded = true;
    }

    public GenerationResult Generate(GenerationConfig config, Action<int, int, double>? stepCallback = null)
    {
        if (!_loaded) throw new InvalidOperationException("Pipeline not loaded.");

        var sw = System.Diagnostics.Stopwatch.StartNew();
        int latentH = config.Height / 8;
        int latentW = config.Width / 8;

        // 1. Text encoding
        var teSw = System.Diagnostics.Stopwatch.StartNew();
        var (uncondF, condF) = EncodeText(config.Prompt);
        double teTime = teSw.Elapsed.TotalMilliseconds;

        // 2. Prepare latents (NCHW float32)
        var rng = new Random(config.Seed);
        var latents = new float[1 * LatentC * latentH * latentW];
        RandomNormal(rng, latents);

        // 3. Setup scheduler
        _scheduler!.SetTimesteps(config.NumSteps);
        float initSigma = _scheduler.InitNoiseSigma;
        for (int i = 0; i < latents.Length; i++)
            latents[i] *= initSigma;

        // 4. Denoising loop
        var denoiseSw = System.Diagnostics.Stopwatch.StartNew();

        for (int step = 0; step < config.NumSteps; step++)
        {
            var stepSw = System.Diagnostics.Stopwatch.StartNew();
            float t = _scheduler.Timesteps[step];

            // Scale model input (NCHW float32)
            var latentScaled = (float[])latents.Clone();
            _scheduler.ScaleModelInput(latentScaled, step);

            // NCHW → NHWC, then quantize for UNet
            var latentNhwc = TransposeNchwToNhwc(latentScaled, 1, LatentC, latentH, latentW);
            var latentU16 = Quantization.Quantize(latentNhwc, Quantization.UnetInLatent);

            // Quantize timestep [1,1]
            var timestepU16 = Quantization.Quantize([t], Quantization.UnetInTimestep);

            // Requantize text embeddings for UNet
            var uncondU16 = Quantization.Quantize(uncondF, Quantization.UnetInEmb);
            var condU16 = Quantization.Quantize(condF, Quantization.UnetInEmb);

            // Run UNet: unconditional
            var noiseUncondU16 = RunUnet(latentU16, timestepU16, uncondU16, latentH, latentW);

            // Run UNet: conditional
            var noiseCondU16 = RunUnet(latentU16, timestepU16, condU16, latentH, latentW);

            // Dequantize UNet outputs (NHWC)
            var noiseUncondF = Quantization.Dequantize(noiseUncondU16, Quantization.UnetOut);
            var noiseCondF = Quantization.Dequantize(noiseCondU16, Quantization.UnetOut);

            // Classifier-free guidance (NHWC)
            var noisePredNhwc = new float[noiseUncondF.Length];
            for (int i = 0; i < noisePredNhwc.Length; i++)
                noisePredNhwc[i] = noiseUncondF[i] + config.GuidanceScale * (noiseCondF[i] - noiseUncondF[i]);

            // NHWC → NCHW for scheduler
            var noisePredNchw = TransposeNhwcToNchw(noisePredNhwc, 1, latentH, latentW, LatentC);

            // Euler step (in-place on latents)
            _scheduler.Step(noisePredNchw, step, latents);

            stepCallback?.Invoke(step + 1, config.NumSteps, stepSw.Elapsed.TotalMilliseconds);
        }

        double denoiseTime = denoiseSw.Elapsed.TotalMilliseconds;

        // 5. VAE decode
        var vaeSw = System.Diagnostics.Stopwatch.StartNew();
        var image = DecodeLatents(latents, latentH, latentW, config.Width, config.Height);
        double vaeTime = vaeSw.Elapsed.TotalMilliseconds;

        return new GenerationResult(
            ImageRgb: image,
            Width: config.Width,
            Height: config.Height,
            TotalTimeMs: sw.Elapsed.TotalMilliseconds,
            TextEncodeTimeMs: teTime,
            DenoiseTimeMs: denoiseTime,
            VaeDecodeTimeMs: vaeTime,
            StepsCompleted: config.NumSteps,
            Provider: _engine.ActiveProvider);
    }

    private (float[] uncond, float[] cond) EncodeText(string prompt)
    {
        var uncondIds = _tokenizer!.Encode("");
        var condIds = _tokenizer.Encode(prompt);

        var uncondTensor = new DenseTensor<int>(uncondIds, [1, MaxTokenLen]);
        var condTensor = new DenseTensor<int>(condIds, [1, MaxTokenLen]);

        float[] uncondF, condF;
        using (var result = _engine.Run("text_encoder",
            new[] { NamedOnnxValue.CreateFromTensor("tokens", uncondTensor) }))
        {
            var raw = result.First().AsTensor<ushort>().ToArray();
            uncondF = Quantization.Dequantize(raw, Quantization.TextEncoderOut);
        }

        using (var result = _engine.Run("text_encoder",
            new[] { NamedOnnxValue.CreateFromTensor("tokens", condTensor) }))
        {
            var raw = result.First().AsTensor<ushort>().ToArray();
            condF = Quantization.Dequantize(raw, Quantization.TextEncoderOut);
        }

        return (uncondF, condF);
    }

    private ushort[] RunUnet(ushort[] latent, ushort[] timestep, ushort[] textEmb,
        int latentH, int latentW)
    {
        var latentTensor = new DenseTensor<ushort>(latent, [1, latentH, latentW, LatentC]);
        var timestepTensor = new DenseTensor<ushort>(timestep, [1, 1]);
        var embTensor = new DenseTensor<ushort>(textEmb, [1, MaxTokenLen, 1024]); // SD v2.1 uses 1024-dim

        var inputs = new NamedOnnxValue[]
        {
            NamedOnnxValue.CreateFromTensor("latent", latentTensor),
            NamedOnnxValue.CreateFromTensor("timestep", timestepTensor),
            NamedOnnxValue.CreateFromTensor("text_emb", embTensor),
        };

        using var result = _engine.Run("unet", inputs);
        return result.First().AsTensor<ushort>().ToArray();
    }

    private byte[] DecodeLatents(float[] latentsNchw, int latentH, int latentW, int imgW, int imgH)
    {
        // NCHW → NHWC, then quantize for VAE
        var latentsNhwc = TransposeNchwToNhwc(latentsNchw, 1, LatentC, latentH, latentW);
        var latentU16 = Quantization.Quantize(latentsNhwc, Quantization.VaeIn);

        var tensor = new DenseTensor<ushort>(latentU16, [1, latentH, latentW, LatentC]);
        var inputs = new[] { NamedOnnxValue.CreateFromTensor("latent", tensor) };

        ushort[] decodedU16;
        using (var result = _engine.Run("vae", inputs))
            decodedU16 = result.First().AsTensor<ushort>().ToArray();

        var decodedF = Quantization.Dequantize(decodedU16, Quantization.VaeOut);

        // Output is [1, H, W, 3] floats in [0,1] — convert to byte RGB
        // Skip batch dim (first imgH*imgW*3 elements)
        int pixelCount = imgH * imgW * 3;
        var rgb = new byte[pixelCount];
        for (int i = 0; i < pixelCount; i++)
            rgb[i] = (byte)Math.Clamp(decodedF[i] * 255f, 0f, 255f);

        return rgb;
    }

    // ---------- Layout conversion helpers ----------

    private static float[] TransposeNchwToNhwc(float[] data, int n, int c, int h, int w)
    {
        var result = new float[data.Length];
        for (int ni = 0; ni < n; ni++)
            for (int ci = 0; ci < c; ci++)
                for (int hi = 0; hi < h; hi++)
                    for (int wi = 0; wi < w; wi++)
                    {
                        int srcIdx = ((ni * c + ci) * h + hi) * w + wi;
                        int dstIdx = ((ni * h + hi) * w + wi) * c + ci;
                        result[dstIdx] = data[srcIdx];
                    }
        return result;
    }

    private static float[] TransposeNhwcToNchw(float[] data, int n, int h, int w, int c)
    {
        var result = new float[data.Length];
        for (int ni = 0; ni < n; ni++)
            for (int hi = 0; hi < h; hi++)
                for (int wi = 0; wi < w; wi++)
                    for (int ci = 0; ci < c; ci++)
                    {
                        int srcIdx = ((ni * h + hi) * w + wi) * c + ci;
                        int dstIdx = ((ni * c + ci) * h + hi) * w + wi;
                        result[dstIdx] = data[srcIdx];
                    }
        return result;
    }

    private static void RandomNormal(Random rng, float[] buffer)
    {
        // Box-Muller transform for normal distribution
        for (int i = 0; i < buffer.Length; i += 2)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = rng.NextDouble();
            double mag = Math.Sqrt(-2.0 * Math.Log(u1));
            buffer[i] = (float)(mag * Math.Cos(2.0 * Math.PI * u2));
            if (i + 1 < buffer.Length)
                buffer[i + 1] = (float)(mag * Math.Sin(2.0 * Math.PI * u2));
        }
    }

    public void Dispose() => _engine.Dispose();
}
