using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using Microsoft.Win32;
using StableDiffusionNPU.Core;

namespace StableDiffusionNPU;

public partial class MainWindow : Window
{
    private StableDiffusionPipeline? _pipeline;
    private Translator? _translator;
    private readonly DispatcherTimer _translateTimer;
    private bool _translating;
    private int _generationCount;
    private BitmapSource? _lastImage;

    public MainWindow()
    {
        InitializeComponent();

        var modelDir = Application.Current.Properties["ModelDir"] as string
                       ?? Path.Combine(AppContext.BaseDirectory, "model");
        ModelPathInput.Text = modelDir;

        // Translation debounce timer (500ms)
        _translateTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(500) };
        _translateTimer.Tick += TranslateTimer_Tick;

        // Load translator async
        _ = Task.Run(() =>
        {
            try
            {
                var translatorDir = Path.Combine(modelDir, "translator");
                if (Directory.Exists(translatorDir))
                {
                    var translator = new Translator();
                    translator.Load(translatorDir);
                    Dispatcher.Invoke(() =>
                    {
                        _translator = translator;
                        UpdateStatus("翻译模型已加载。请加载 SD 模型。");
                    });
                }
            }
            catch (Exception ex)
            {
                Dispatcher.Invoke(() => UpdateStatus($"翻译模型加载失败: {ex.Message}"));
            }
        });
    }

    // ===== Model Loading =====

    private void BrowseBtn_Click(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFolderDialog
        {
            Title = "选择模型目录",
            InitialDirectory = ModelPathInput.Text,
        };
        if (dialog.ShowDialog() == true)
            ModelPathInput.Text = dialog.FolderName;
    }

    private async void LoadBtn_Click(object sender, RoutedEventArgs e)
    {
        var modelDir = ModelPathInput.Text.Trim();
        if (!Directory.Exists(modelDir))
        {
            MessageBox.Show("请指定有效的模型目录路径。", "错误", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        LoadBtn.IsEnabled = false;
        LoadBtn.Content = "加载中...";
        ProgressBar.Value = 0;

        try
        {
            var pipeline = new StableDiffusionPipeline(modelDir);

            await Task.Run(() => pipeline.Load((msg, frac) =>
            {
                Dispatcher.Invoke(() =>
                {
                    ProgressLabel.Text = msg;
                    ProgressBar.Value = frac * 100;
                });
            }));

            _pipeline = pipeline;
            GenerateBtn.IsEnabled = true;

            // Update badge
            bool isNpu = pipeline.DeviceInfo.Contains("NPU", StringComparison.OrdinalIgnoreCase);
            DeviceBadge.Style = FindResource(isNpu ? "NpuBadge" : "CpuBadge") as Style;
            DeviceBadgeText.Text = isNpu ? "NPU" : "CPU";

            ProgressLabel.Text = "✅ 模型已就绪，可以生成图像";
            ProgressBar.Value = 100;
            UpdateStatus($"模型加载完成 — 运行设备: {pipeline.DeviceInfo}");
        }
        catch (Exception ex)
        {
            MessageBox.Show($"错误详情:\n{ex.Message}", "模型加载失败",
                MessageBoxButton.OK, MessageBoxImage.Error);
            ProgressLabel.Text = "❌ 加载失败";
            ProgressBar.Value = 0;
            UpdateStatus("模型加载失败");
        }
        finally
        {
            LoadBtn.IsEnabled = true;
            LoadBtn.Content = "⚡ 加载模型";
        }
    }

    // ===== Image Generation =====

    private async void GenerateBtn_Click(object sender, RoutedEventArgs e)
    {
        if (_pipeline is null || !_pipeline.IsLoaded) return;

        var prompt = EnPromptInput.Text.Trim();
        if (string.IsNullOrEmpty(prompt))
        {
            MessageBox.Show("请输入提示词。", "提示", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        GenerateBtn.IsEnabled = false;
        GenerateBtn.Content = "⏳ 生成中...";
        SaveBtn.IsEnabled = false;
        ProgressBar.Value = 0;
        ProgressLabel.Text = $"正在生成: \"{(prompt.Length > 50 ? prompt[..50] + "..." : prompt)}\"";
        StepDetail.Text = "";

        var config = new GenerationConfig(
            Prompt: prompt,
            NumSteps: int.TryParse(StepsInput.Text, out var s) ? s : 20,
            GuidanceScale: float.TryParse(GuidanceInput.Text, out var g) ? g : 7.5f,
            Seed: int.TryParse(SeedInput.Text, out var seed) ? seed : 47);

        try
        {
            var result = await Task.Run(() => _pipeline.Generate(config,
                (current, total, stepMs) =>
                {
                    Dispatcher.Invoke(() =>
                    {
                        ProgressBar.Value = (double)current / total * 100;
                        ProgressLabel.Text = $"去噪步骤 {current}/{total}";
                        StepDetail.Text = $"本步耗时: {stepMs:F0} ms";
                    });
                }));

            // Display image
            _lastImage = CreateBitmapSource(result.ImageRgb, result.Width, result.Height);
            ImagePreview.Source = _lastImage;
            PlaceholderText.Visibility = Visibility.Collapsed;
            SaveBtn.IsEnabled = true;
            _generationCount++;

            // Update metrics
            MetricTotal.Text = $"{result.TotalTimeMs / 1000:F1}s";
            MetricTextEnc.Text = $"{result.TextEncodeTimeMs:F0}ms";
            MetricDenoise.Text = $"{result.DenoiseTimeMs / 1000:F1}s";
            MetricVae.Text = $"{result.VaeDecodeTimeMs:F0}ms";
            double avgStep = result.StepsCompleted > 0 ? result.DenoiseTimeMs / result.StepsCompleted : 0;
            MetricStepAvg.Text = $"{avgStep:F0}ms";

            ProgressBar.Value = 100;
            ProgressLabel.Text = $"✅ 生成完成！总耗时 {result.TotalTimeMs / 1000:F1}s ({result.Provider})";
            StepDetail.Text = $"第 {_generationCount} 张图像 | 种子: {config.Seed}";
            UpdateStatus($"生成完成 — {result.TotalTimeMs / 1000:F1}s | 设备: {result.Provider}");
        }
        catch (Exception ex)
        {
            MessageBox.Show($"错误:\n{ex.Message}", "生成失败", MessageBoxButton.OK, MessageBoxImage.Error);
            ProgressLabel.Text = "❌ 生成失败";
            ProgressBar.Value = 0;
            UpdateStatus("生成失败");
        }
        finally
        {
            GenerateBtn.IsEnabled = true;
            GenerateBtn.Content = "✨ 生成图像";
        }
    }

    // ===== Save Image =====

    private void SaveBtn_Click(object sender, RoutedEventArgs e)
    {
        if (_lastImage is null) return;

        var outputDir = Path.Combine(AppContext.BaseDirectory, "output");
        Directory.CreateDirectory(outputDir);
        var timestamp = DateTime.Now.ToString("yyyyMMdd_HHmmss");

        var dialog = new SaveFileDialog
        {
            InitialDirectory = outputDir,
            FileName = $"sd_output_{timestamp}.png",
            Filter = "PNG (*.png)|*.png|JPEG (*.jpg)|*.jpg",
        };

        if (dialog.ShowDialog() == true)
        {
            BitmapEncoder encoder = dialog.FilterIndex == 2
                ? new JpegBitmapEncoder()
                : new PngBitmapEncoder();
            encoder.Frames.Add(BitmapFrame.Create(_lastImage));
            using var fs = File.Create(dialog.FileName);
            encoder.Save(fs);
            UpdateStatus($"图像已保存到: {dialog.FileName}");
        }
    }

    // ===== Translation =====

    private void ZhPromptInput_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (_translating || _translator is null) return;
        _translateTimer.Stop();
        _translateTimer.Start();
    }

    private async void TranslateTimer_Tick(object? sender, EventArgs e)
    {
        _translateTimer.Stop();
        if (_translating || _translator is null) return;

        var zhText = ZhPromptInput.Text.Trim();
        if (string.IsNullOrEmpty(zhText)) return;

        _translating = true;
        try
        {
            var result = await Task.Run(() => _translator.Translate(zhText));
            if (!string.IsNullOrEmpty(result))
                EnPromptInput.Text = result;
        }
        catch { /* Ignore translation errors */ }
        finally
        {
            _translating = false;
        }
    }

    // ===== Quick Prompts =====

    private void QuickPrompt_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button btn && btn.Tag is string prompt)
            ZhPromptInput.Text = prompt;
    }

    private void RandomSeed_Click(object sender, RoutedEventArgs e)
    {
        SeedInput.Text = (Environment.TickCount % 999999).ToString();
    }

    // ===== Helpers =====

    private void UpdateStatus(string msg)
    {
        StatusText.Text = msg;
    }

    private static BitmapSource CreateBitmapSource(byte[] rgb, int width, int height)
    {
        return BitmapSource.Create(
            width, height, 96, 96,
            PixelFormats.Rgb24, null, rgb, width * 3);
    }

    protected override void OnClosed(EventArgs e)
    {
        _pipeline?.Dispose();
        _translator?.Dispose();
        base.OnClosed(e);
    }
}
