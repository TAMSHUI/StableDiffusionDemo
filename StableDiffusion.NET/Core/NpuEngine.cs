// ONNX Runtime wrapper — auto-detects QNN (NPU) or falls back to CPU

using System.Diagnostics;
using System.IO;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace StableDiffusionNPU.Core;

public sealed class NpuEngine : IDisposable
{
    private readonly Dictionary<string, InferenceSession> _sessions = new();
    private bool _npuAvailable;
    private string? _qnnError;

    public bool IsNpuAvailable => _npuAvailable;
    public string ActiveProvider => _npuAvailable ? "Qualcomm NPU (QNN)" : "CPU";

    public NpuEngine()
    {
        // Check available providers
        try
        {
            var available = OrtEnv.Instance().GetAvailableProviders();
            Debug.WriteLine($"[NpuEngine] Available providers: {string.Join(", ", available)}");
            _npuAvailable = available.Contains("QNNExecutionProvider");
        }
        catch (Exception ex)
        {
            Debug.WriteLine($"[NpuEngine] Provider detection failed: {ex.Message}");
            _npuAvailable = false;
        }

        // Probe QNN only if QnnHtp.dll actually exists next to the exe
        if (!_npuAvailable)
        {
            var qnnDll = Path.Combine(AppContext.BaseDirectory, "QnnHtp.dll");
            if (File.Exists(qnnDll))
            {
                try
                {
                    using var test = new SessionOptions();
                    test.AppendExecutionProvider("QNN", new Dictionary<string, string>
                    {
                        ["backend_path"] = qnnDll
                    });
                    _npuAvailable = true;
                    Debug.WriteLine("[NpuEngine] QNN EP available via probe");
                }
                catch (Exception ex)
                {
                    _qnnError = ex.Message;
                    Debug.WriteLine($"[NpuEngine] QNN EP probe failed: {ex.Message}");
                }
            }
            else
            {
                _qnnError = $"QnnHtp.dll not found at {qnnDll}";
                Debug.WriteLine($"[NpuEngine] {_qnnError}");
            }
        }

        Debug.WriteLine($"[NpuEngine] Final NPU available: {_npuAvailable}");
    }

    private SessionOptions CreateOptions(bool forceQnn = false)
    {
        var opts = new SessionOptions();
        opts.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
        opts.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;
        opts.LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_WARNING;

        if (_npuAvailable || forceQnn)
        {
            // Use absolute path so QNN EP can find backend DLLs regardless of working directory
            var qnnDll = Path.Combine(AppContext.BaseDirectory, "QnnHtp.dll");
            var qnnOpts = new Dictionary<string, string>
            {
                ["backend_path"] = qnnDll,
                ["htp_performance_mode"] = "burst"
            };
            opts.AppendExecutionProvider("QNN", qnnOpts);
        }

        return opts;
    }

    public void LoadModel(string name, string path)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException($"Model file not found: {path}");

        try
        {
            // First try with QNN EP (required for pre-compiled QNN context models)
            var session = new InferenceSession(path, CreateOptions(forceQnn: true));
            _sessions[name] = session;
            _npuAvailable = true;
            Debug.WriteLine($"[NpuEngine] Loaded '{name}' with QNN EP");
        }
        catch (Exception qnnEx)
        {
            Debug.WriteLine($"[NpuEngine] QNN load failed for '{name}': {qnnEx.Message}");

            // Fallback: try CPU-only (will fail for QNN context models but works for standard ONNX)
            try
            {
                var cpuOpts = new SessionOptions();
                cpuOpts.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
                var session = new InferenceSession(path, cpuOpts);
                _sessions[name] = session;
                Debug.WriteLine($"[NpuEngine] Loaded '{name}' with CPU fallback");
            }
            catch (Exception cpuEx)
            {
                throw new InvalidOperationException(
                    $"加载模型 '{name}' 失败: {qnnEx.Message}\n\n" +
                    $"该模型为预编译 QNN 上下文二进制，需要 QNN EP 支持。\n" +
                    $"CPU 回退也失败: {cpuEx.Message}\n" +
                    $"NPU 检测: {_npuAvailable}, QNN probe: {_qnnError ?? "OK"}",
                    qnnEx);
            }
        }
    }

    /// <summary>Run inference and return disposable result collection.</summary>
    public IDisposableReadOnlyCollection<DisposableNamedOnnxValue> Run(
        string name, IReadOnlyCollection<NamedOnnxValue> inputs)
    {
        if (!_sessions.TryGetValue(name, out var session))
            throw new InvalidOperationException($"Model '{name}' is not loaded.");
        return session.Run(inputs);
    }

    public NodeMetadata[] GetInputInfo(string name)
    {
        if (!_sessions.TryGetValue(name, out var session))
            return [];
        return session.InputMetadata.Values.ToArray();
    }

    public void Dispose()
    {
        foreach (var session in _sessions.Values)
            session.Dispose();
        _sessions.Clear();
    }
}
