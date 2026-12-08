using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Qwen3Tts.Onnx.Text;

/// <summary>
/// Byte-level BPE tokenizer compatible with the Qwen2/Qwen3 tokenizer (tokenizer.json: NFC normalizer,
/// Qwen2 split regex, GPT-2 byte-to-unicode mapping). No external dependencies.
/// </summary>
public sealed class Qwen2Tokenizer
{
    // Pre-tokenizer of Qwen2TokenizerFast (tokenizer.json "pre_tokenizer" Split pattern).
    private static readonly Regex SplitPattern = new(
        @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly char[] ByteToChar = new char[256];
    private static readonly Dictionary<char, byte> CharToByte = new();

    private readonly Dictionary<string, int> _vocab = new(StringComparer.Ordinal);
    private readonly Dictionary<int, string> _idToToken = new();
    private readonly Dictionary<(string, string), int> _ranks = new();
    private readonly List<(string Text, int Id)> _special = new();
    private readonly Dictionary<string, int[]> _cache = new(StringComparer.Ordinal);

    static Qwen2Tokenizer()
    {
        int n = 0;
        for (int b = 0; b < 256; b++)
        {
            bool printable = b is >= 33 and <= 126 or >= 161 and <= 172 or >= 174 and <= 255;
            char c = printable ? (char)b : (char)(256 + n++);
            ByteToChar[b] = c;
            CharToByte[c] = (byte)b;
        }
    }

    public static Qwen2Tokenizer Load(string dir)
    {
        var t = new Qwen2Tokenizer();
        using (var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(dir, "vocab.json"))))
            foreach (var kv in doc.RootElement.EnumerateObject())
            {
                int id = kv.Value.GetInt32();
                t._vocab[kv.Name] = id;
                t._idToToken[id] = kv.Name;
            }

        using (var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(dir, "tokenizer_config.json"))))
            if (doc.RootElement.TryGetProperty("added_tokens_decoder", out var added))
                foreach (var kv in added.EnumerateObject())
                {
                    int id = int.Parse(kv.Name);
                    string content = kv.Value.GetProperty("content").GetString()!;
                    t._idToToken[id] = content;
                    t._vocab[content] = id;
                    t._special.Add((content, id));
                }
        t._special.Sort((a, b) => b.Text.Length.CompareTo(a.Text.Length));

        int rank = 0;
        foreach (var line in File.ReadLines(Path.Combine(dir, "merges.txt")))
        {
            if (line.Length == 0 || line.StartsWith("#version", StringComparison.Ordinal)) continue;
            int sp = line.IndexOf(' ');
            if (sp <= 0) continue;
            t._ranks[(line[..sp], line[(sp + 1)..])] = rank++;
        }
        return t;
    }

    public int TokenToId(string token) => _vocab[token];

    public List<int> Encode(string text)
    {
        text = text.Normalize(NormalizationForm.FormC);
        var ids = new List<int>(text.Length);
        int pos = 0;
        while (pos < text.Length)
        {
            int best = -1, bestId = 0, bestLen = 0;
            foreach (var (s, id) in _special)
            {
                int i = text.IndexOf(s, pos, StringComparison.Ordinal);
                if (i >= 0 && (best < 0 || i < best)) { best = i; bestId = id; bestLen = s.Length; }
            }
            int end = best < 0 ? text.Length : best;
            if (end > pos) EncodeOrdinary(text.AsSpan(pos, end - pos).ToString(), ids);
            if (best < 0) break;
            ids.Add(bestId);
            pos = best + bestLen;
        }
        return ids;
    }

    public string Decode(IEnumerable<int> ids)
    {
        var bytes = new List<byte>();
        foreach (var id in ids)
        {
            if (!_idToToken.TryGetValue(id, out var tok)) continue;
            foreach (char c in tok)
                if (CharToByte.TryGetValue(c, out var b)) bytes.Add(b);
        }
        return Encoding.UTF8.GetString(bytes.ToArray());
    }

    private void EncodeOrdinary(string text, List<int> ids)
    {
        foreach (Match m in SplitPattern.Matches(text))
        {
            if (_cache.TryGetValue(m.Value, out var cached)) { ids.AddRange(cached); continue; }
            var utf8 = Encoding.UTF8.GetBytes(m.Value);
            var sb = new StringBuilder(utf8.Length);
            foreach (var b in utf8) sb.Append(ByteToChar[b]);
            var word = sb.ToString();
            var result = new List<int>();
            if (_vocab.TryGetValue(word, out int whole)) result.Add(whole);
            else foreach (var piece in Bpe(word)) result.Add(_vocab[piece]);
            var arr = result.ToArray();
            if (_cache.Count < 100_000) _cache[m.Value] = arr;
            ids.AddRange(arr);
        }
    }

    private List<string> Bpe(string word)
    {
        var parts = new List<string>(word.Length);
        foreach (char c in word) parts.Add(c.ToString());
        while (parts.Count > 1)
        {
            int bestRank = int.MaxValue, bestIdx = -1;
            for (int i = 0; i < parts.Count - 1; i++)
                if (_ranks.TryGetValue((parts[i], parts[i + 1]), out int r) && r < bestRank) { bestRank = r; bestIdx = i; }
            if (bestIdx < 0) break;
            // merge every occurrence of the best pair (left to right), like the reference implementation
            var a = parts[bestIdx]; var b = parts[bestIdx + 1];
            var merged = new List<string>(parts.Count);
            for (int i = 0; i < parts.Count; i++)
            {
                if (i < parts.Count - 1 && parts[i] == a && parts[i + 1] == b) { merged.Add(a + b); i++; }
                else merged.Add(parts[i]);
            }
            parts = merged;
        }
        return parts;
    }
}
