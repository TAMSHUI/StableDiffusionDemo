// Chinese→English translator using MarianMT ONNX (Helsinki-NLP/opus-mt-zh-en INT8)
// Runs on CPU, no NPU needed

using System.IO;
using System.Text.RegularExpressions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace StableDiffusionNPU.Core;

public sealed partial class Translator : IDisposable
{
    private const int DecoderStartTokenId = 65000;
    private const int EosTokenId = 0;
    private const int MaxLength = 200;

    private InferenceSession? _encoder;
    private InferenceSession? _decoder;
    private MarianTokenizer? _tokenizer;
    private bool _loaded;

    public bool IsLoaded => _loaded;

    [GeneratedRegex(@"[\u4e00-\u9fff\u3400-\u4dbf]")]
    private static partial Regex ChinesePattern();

    public void Load(string modelDir)
    {
        var opts = new SessionOptions();
        opts.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;

        _encoder = new InferenceSession(
            Path.Combine(modelDir, "encoder.onnx"), opts);
        _decoder = new InferenceSession(
            Path.Combine(modelDir, "decoder_no_past.onnx"), opts);

        _tokenizer = new MarianTokenizer();
        _tokenizer.Load(modelDir);
        _loaded = true;
    }

    /// <summary>Translate Chinese text to English. Non-Chinese text is returned unchanged.</summary>
    public string Translate(string text)
    {
        if (!_loaded) throw new InvalidOperationException("Translator not loaded.");
        text = text.Trim();
        if (string.IsNullOrEmpty(text)) return "";
        if (!ChinesePattern().IsMatch(text)) return text;

        // Encode source
        var tokenIds = _tokenizer!.EncodeSource(text);
        var inputIds = new DenseTensor<long>(tokenIds, [1, tokenIds.Length]);
        var attentionMask = new DenseTensor<long>(
            Enumerable.Repeat(1L, tokenIds.Length).ToArray(), [1, tokenIds.Length]);

        var encoderInputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputIds),
            NamedOnnxValue.CreateFromTensor("attention_mask", attentionMask),
        };

        // Run encoder
        float[] encoderHidden;
        int[] encoderShape;
        using (var encoderOut = _encoder!.Run(encoderInputs))
        {
            var tensor = encoderOut.First().AsTensor<float>();
            encoderHidden = tensor.ToArray();
            encoderShape = tensor.Dimensions.ToArray();
        }

        // Autoregressive decode (greedy, no KV cache)
        var decoderIds = new List<int> { DecoderStartTokenId };

        for (int step = 0; step < MaxLength; step++)
        {
            var decInput = new DenseTensor<long>(
                decoderIds.Select(id => (long)id).ToArray(),
                [1, decoderIds.Count]);

            var encHiddenTensor = new DenseTensor<float>(encoderHidden, encoderShape);

            var decoderInputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input_ids", decInput),
                NamedOnnxValue.CreateFromTensor("encoder_attention_mask", attentionMask),
                NamedOnnxValue.CreateFromTensor("encoder_hidden_states", encHiddenTensor),
            };

            using var decoderOut = _decoder!.Run(decoderInputs);
            var logits = decoderOut.First().AsTensor<float>();

            // Greedy: argmax of last token logits
            int vocabSize = logits.Dimensions[^1];
            int seqLen = logits.Dimensions[1];
            int offset = (seqLen - 1) * vocabSize;

            int nextToken = 0;
            float maxVal = float.MinValue;
            for (int v = 0; v < vocabSize; v++)
            {
                float val = logits.GetValue(offset + v);
                if (val > maxVal) { maxVal = val; nextToken = v; }
            }

            if (nextToken == EosTokenId) break;
            decoderIds.Add(nextToken);
        }

        return _tokenizer.DecodeTarget(decoderIds.Skip(1).ToList());
    }

    public void Dispose()
    {
        _encoder?.Dispose();
        _decoder?.Dispose();
    }
}
