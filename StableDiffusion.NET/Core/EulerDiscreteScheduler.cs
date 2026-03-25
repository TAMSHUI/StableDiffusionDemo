// Euler Discrete Scheduler — pure C# (no torch/diffusers dependency)
// Supports epsilon and v-prediction types

namespace StableDiffusionNPU.Core;

public sealed class EulerDiscreteScheduler
{
    private readonly int _numTrainTimesteps;
    private readonly string _predictionType;
    private readonly double[] _sigmasAll;

    public float[] Timesteps { get; private set; } = [];
    public float[] Sigmas { get; private set; } = [];
    public float InitNoiseSigma { get; private set; } = 1f;

    public EulerDiscreteScheduler(
        int numTrainTimesteps = 1000,
        double betaStart = 0.00085,
        double betaEnd = 0.012,
        string betaSchedule = "scaled_linear",
        string predictionType = "epsilon")
    {
        _numTrainTimesteps = numTrainTimesteps;
        _predictionType = predictionType;

        double[] betas;
        if (betaSchedule == "scaled_linear")
        {
            betas = Linspace(Math.Sqrt(betaStart), Math.Sqrt(betaEnd), numTrainTimesteps);
            for (int i = 0; i < betas.Length; i++) betas[i] *= betas[i];
        }
        else if (betaSchedule == "linear")
        {
            betas = Linspace(betaStart, betaEnd, numTrainTimesteps);
        }
        else
        {
            throw new ArgumentException($"Unknown beta_schedule: {betaSchedule}");
        }

        var alphas = betas.Select(b => 1.0 - b).ToArray();
        var alphasCumprod = CumulativeProduct(alphas);

        _sigmasAll = alphasCumprod.Select(a => Math.Sqrt((1.0 - a) / a)).ToArray();
    }

    public void SetTimesteps(int numInferenceSteps)
    {
        double stepRatio = (double)_numTrainTimesteps / numInferenceSteps;
        var timesteps = Enumerable.Range(0, numInferenceSteps)
            .Select(i => (float)Math.Round(i * stepRatio))
            .Reverse()
            .ToArray();

        var sigmas = new float[numInferenceSteps + 1];
        for (int i = 0; i < numInferenceSteps; i++)
        {
            double t = timesteps[i];
            int idx = (int)Math.Clamp(t, 0, _sigmasAll.Length - 1);
            double frac = t - idx;
            if (idx + 1 < _sigmasAll.Length)
                sigmas[i] = (float)(_sigmasAll[idx] * (1 - frac) + _sigmasAll[idx + 1] * frac);
            else
                sigmas[i] = (float)_sigmasAll[idx];
        }
        sigmas[numInferenceSteps] = 0f;

        Timesteps = timesteps;
        Sigmas = sigmas;
        InitNoiseSigma = Sigmas.Max();
    }

    /// <summary>Scale model input by (sigma^2 + 1)^-0.5</summary>
    public void ScaleModelInput(float[] sample, int stepIndex)
    {
        float sigma = Sigmas[stepIndex];
        float scale = 1f / MathF.Sqrt(sigma * sigma + 1f);
        for (int i = 0; i < sample.Length; i++)
            sample[i] *= scale;
    }

    /// <summary>Euler step: predict previous sample.</summary>
    public void Step(float[] modelOutput, int stepIndex, float[] sample)
    {
        float sigma = Sigmas[stepIndex];
        float sigmaNext = Sigmas[stepIndex + 1];

        // Compute predicted original sample
        var predOriginal = new float[sample.Length];

        if (_predictionType == "epsilon")
        {
            for (int i = 0; i < sample.Length; i++)
                predOriginal[i] = sample[i] - sigma * modelOutput[i];
        }
        else if (_predictionType == "v_prediction")
        {
            float s2 = sigma * sigma;
            float invSqrt = 1f / MathF.Sqrt(s2 + 1f);
            for (int i = 0; i < sample.Length; i++)
                predOriginal[i] = modelOutput[i] * (-sigma * invSqrt) + sample[i] / (s2 + 1f);
        }
        else
        {
            throw new InvalidOperationException($"Unknown prediction_type: {_predictionType}");
        }

        // Derivative and Euler step
        float dt = sigmaNext - sigma;
        for (int i = 0; i < sample.Length; i++)
        {
            float derivative = (sample[i] - predOriginal[i]) / sigma;
            sample[i] += derivative * dt;
        }
    }

    private static double[] Linspace(double start, double end, int count)
    {
        var result = new double[count];
        double step = (end - start) / (count - 1);
        for (int i = 0; i < count; i++)
            result[i] = start + step * i;
        return result;
    }

    private static double[] CumulativeProduct(double[] values)
    {
        var result = new double[values.Length];
        result[0] = values[0];
        for (int i = 1; i < values.Length; i++)
            result[i] = result[i - 1] * values[i];
        return result;
    }
}
