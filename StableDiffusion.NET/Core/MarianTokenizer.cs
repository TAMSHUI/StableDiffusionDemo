// Simplified SentencePiece tokenizer for MarianMT (Chinese→English)
// Uses vocab.json greedy longest-match instead of full Viterbi decoding

using System.IO;
using System.Text.Json;

namespace StableDiffusionNPU.Core;

public sealed class MarianTokenizer
{
    private const int EosTokenId = 0;       // </s>
    private const string UnkToken = "<unk>";
    private const char SpaceMarker = '\u2581'; // ▁

    private Dictionary<string, int> _vocab = new();
    private Dictionary<int, string> _invVocab = new();
    private int _maxTokenLen;

    public void Load(string modelDir)
    {
        var vocabPath = Path.Combine(modelDir, "vocab.json");
        var json = File.ReadAllText(vocabPath);
        _vocab = JsonSerializer.Deserialize<Dictionary<string, int>>(json)!;
        _invVocab = _vocab.ToDictionary(kv => kv.Value, kv => kv.Key);
        _maxTokenLen = _vocab.Keys.Max(k => k.Length);
    }

    /// <summary>Encode source text (Chinese) to token ids.</summary>
    public long[] EncodeSource(string text)
    {
        text = text.Trim();
        // Prepend space marker, replace spaces with space marker
        var processed = SpaceMarker + text.Replace(" ", SpaceMarker.ToString());

        var ids = new List<long>();
        int i = 0;

        while (i < processed.Length)
        {
            bool found = false;
            int maxLen = Math.Min(_maxTokenLen, processed.Length - i);

            for (int len = maxLen; len >= 1; len--)
            {
                string candidate = processed.Substring(i, len);
                if (_vocab.TryGetValue(candidate, out int id))
                {
                    ids.Add(id);
                    i += len;
                    found = true;
                    break;
                }
            }

            if (!found)
            {
                // Try single character with ▁ prefix
                string withPrefix = SpaceMarker + processed[i].ToString();
                if (_vocab.TryGetValue(withPrefix, out int id2))
                    ids.Add(id2);
                else if (_vocab.TryGetValue(processed[i].ToString(), out int id3))
                    ids.Add(id3);
                else
                    ids.Add(_vocab.GetValueOrDefault(UnkToken, 1));
                i++;
            }
        }

        ids.Add(EosTokenId); // </s>
        return ids.ToArray();
    }

    /// <summary>Decode target token ids to English text.</summary>
    public string DecodeTarget(IEnumerable<int> ids)
    {
        var pieces = new List<string>();
        foreach (int id in ids)
        {
            if (!_invVocab.TryGetValue(id, out var token))
                continue;
            if (token is "</s>" or "<pad>" or "<unk>")
                continue;
            pieces.Add(token);
        }

        return string.Join("", pieces).Replace(SpaceMarker, ' ').Trim();
    }
}
