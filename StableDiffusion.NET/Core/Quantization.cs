// Quantize / Dequantize helpers for Qualcomm pre-compiled QNN ONNX models (w8a16)

namespace StableDiffusionNPU.Core;

/// <summary>Quantization parameter pair (scale, zero_point).</summary>
public readonly record struct QuantParam(double Scale, int ZeroPoint);

public static class Quantization
{
    // From metadata.yaml — Snapdragon X Elite PRECOMPILED_QNN_ONNX
    public static readonly QuantParam TextEncoderOut = new(0.00036291510332375765, 25915);
    public static readonly QuantParam UnetInLatent   = new(0.0003279144875705242,  34760);
    public static readonly QuantParam UnetInTimestep = new(0.014770733192563057,   0);
    public static readonly QuantParam UnetInEmb      = new(0.00034632044844329357, 23638);
    public static readonly QuantParam UnetOut        = new(0.00018409450422041118, 30388);
    public static readonly QuantParam VaeIn          = new(0.0003278455988038331,  34752);
    public static readonly QuantParam VaeOut         = new(1.5259021893143654e-05, 0);

    /// <summary>Quantize float[] to ushort[] with given scale and zero_point.</summary>
    public static ushort[] Quantize(float[] data, QuantParam qp)
    {
        var result = new ushort[data.Length];
        for (int i = 0; i < data.Length; i++)
        {
            double q = Math.Round(data[i] / qp.Scale + qp.ZeroPoint);
            result[i] = (ushort)Math.Clamp(q, 0, 65535);
        }
        return result;
    }

    /// <summary>Dequantize ushort[] to float[].</summary>
    public static float[] Dequantize(ushort[] data, QuantParam qp)
    {
        var result = new float[data.Length];
        for (int i = 0; i < data.Length; i++)
        {
            result[i] = (float)((data[i] - qp.ZeroPoint) * qp.Scale);
        }
        return result;
    }
}
