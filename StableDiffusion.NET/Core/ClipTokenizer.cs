// CLIP BPE Tokenizer — reads HuggingFace tokenizer.json
// Implements Byte-Pair Encoding for Stable Diffusion v2.1

using System.IO;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace StableDiffusionNPU.Core;

public sealed partial class ClipTokenizer
{
    private const int MaxTokenLength = 77;
    private const int BosTokenId = 49406;  // <|startoftext|>
    private const int EosTokenId = 49407;  // <|endoftext|>
    private const int PadTokenId = 49407;

    private readonly Dictionary<string, int> _vocab = new();
    private readonly Dictionary<(string, string), int> _bpeRanks = new();

    // CLIP pre-tokenization regex
    [GeneratedRegex(@"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+",
        RegexOptions.IgnoreCase | RegexOptions.Compiled)]
    private static partial Regex ClipPattern();

    public void Load(string tokenizerJsonPath)
    {
        using var stream = File.OpenRead(tokenizerJsonPath);
        using var doc = JsonDocument.Parse(stream);

        var model = doc.RootElement.GetProperty("model");

        // Load vocabulary
        foreach (var kv in model.GetProperty("vocab").EnumerateObject())
            _vocab[kv.Name] = kv.Value.GetInt32();

        // Load merges and build rank dictionary
        int rank = 0;
        foreach (var merge in model.GetProperty("merges").EnumerateArray())
        {
            var parts = merge.GetString()!.Split(' ', 2);
            if (parts.Length == 2)
                _bpeRanks[(parts[0], parts[1])] = rank++;
        }
    }

    /// <summary>Tokenize text for CLIP text encoder. Returns int[77].</summary>
    public int[] Encode(string text)
    {
        text = text.Trim().ToLowerInvariant();

        var ids = new List<int>(MaxTokenLength) { BosTokenId };

        foreach (Match match in ClipPattern().Matches(text))
        {
            string word = match.Value;
            var bpeTokens = ApplyBpe(word);
            foreach (var token in bpeTokens)
            {
                if (_vocab.TryGetValue(token, out int id))
                    ids.Add(id);
            }
            if (ids.Count >= MaxTokenLength - 1)
                break;
        }

        ids.Add(EosTokenId);

        // Pad to MaxTokenLength
        while (ids.Count < MaxTokenLength)
            ids.Add(PadTokenId);

        return ids.Take(MaxTokenLength).ToArray();
    }

    private List<string> ApplyBpe(string word)
    {
        // Split word into characters, append </w> to last character
        var symbols = new List<string>();
        for (int i = 0; i < word.Length; i++)
            symbols.Add(word[i].ToString());

        if (symbols.Count > 0)
            symbols[^1] += "</w>";

        while (symbols.Count > 1)
        {
            // Find the pair with the lowest rank
            int bestRank = int.MaxValue;
            int bestIdx = -1;

            for (int i = 0; i < symbols.Count - 1; i++)
            {
                if (_bpeRanks.TryGetValue((symbols[i], symbols[i + 1]), out int r) && r < bestRank)
                {
                    bestRank = r;
                    bestIdx = i;
                }
            }

            if (bestIdx < 0)
                break;

            // Merge the pair
            symbols[bestIdx] += symbols[bestIdx + 1];
            symbols.RemoveAt(bestIdx + 1);
        }

        return symbols;
    }
}
