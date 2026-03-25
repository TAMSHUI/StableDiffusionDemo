using System.IO;
using System.Windows;
using System.Windows.Threading;

namespace StableDiffusionNPU;

public partial class App : Application
{
    protected override void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);

        // Global crash handlers to prevent silent exit
        DispatcherUnhandledException += OnDispatcherUnhandledException;
        AppDomain.CurrentDomain.UnhandledException += OnUnhandledException;
        TaskScheduler.UnobservedTaskException += OnUnobservedTaskException;

        // Parse command line for --model-dir
        var args = Environment.GetCommandLineArgs();
        string? modelDir = null;
        for (int i = 1; i < args.Length - 1; i++)
        {
            if (args[i] is "--model-dir" or "-m")
            {
                modelDir = args[i + 1];
                break;
            }
        }

        modelDir ??= Path.Combine(AppContext.BaseDirectory, "model");
        Current.Properties["ModelDir"] = modelDir;
    }

    private void OnDispatcherUnhandledException(object sender, DispatcherUnhandledExceptionEventArgs e)
    {
        MessageBox.Show($"未处理异常:\n{e.Exception.Message}\n\n{e.Exception.StackTrace}",
            "应用程序错误", MessageBoxButton.OK, MessageBoxImage.Error);
        e.Handled = true;
    }

    private static void OnUnhandledException(object sender, UnhandledExceptionEventArgs e)
    {
        var ex = e.ExceptionObject as Exception;
        MessageBox.Show($"致命错误:\n{ex?.Message}\n\n{ex?.StackTrace}",
            "应用程序崩溃", MessageBoxButton.OK, MessageBoxImage.Error);
    }

    private static void OnUnobservedTaskException(object? sender, UnobservedTaskExceptionEventArgs e)
    {
        MessageBox.Show($"后台任务异常:\n{e.Exception.InnerException?.Message}",
            "后台错误", MessageBoxButton.OK, MessageBoxImage.Warning);
        e.SetObserved();
    }
}
