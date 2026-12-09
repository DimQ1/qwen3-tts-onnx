using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Qwen3Tts.Onnx;

/// <summary>
/// Pronunciation fixes applied to the text before tokenization: whole words are replaced by another spelling that the
/// model reads right, e.g. <c>"съешь": "съЕшь"</c> (upper-case stressed vowel: the model otherwise often says "съёшь"). lexicon.json
/// next to the model (or <see cref="EngineOptions.LexiconFile"/>): <c>{ "word": "replacement" }</c>, keys case-insensitive,
/// "$"-keys skipped, comments allowed. A capitalized or upper-case word keeps its case in the replacement.
/// </summary>
public sealed class Lexicon
{
    private readonly Dictionary<string, string> _map;
    private readonly Regex? _words;

    public IReadOnlyDictionary<string, string> Entries => _map;

    public Lexicon(IEnumerable<KeyValuePair<string, string>> entries)
    {
        _map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var (k, v) in entries) _map[k.Normalize(NormalizationForm.FormC)] = v;
        if (_map.Count > 0)
            _words = new Regex(@"(?<![\p{L}\p{M}])(" + string.Join('|', _map.Keys.OrderByDescending(k => k.Length).Select(Regex.Escape)) + @")(?![\p{L}\p{M}])",
                               RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
    }

    public static Lexicon Load(string? path)
    {
        if (path is null || !File.Exists(path)) return new([]);
        using var doc = JsonDocument.Parse(File.ReadAllText(path), new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true });
        return new(doc.RootElement.EnumerateObject().Where(p => !p.Name.StartsWith('$'))
                      .Select(p => KeyValuePair.Create(p.Name, p.Value.GetString() ?? "")));
    }

    public string Apply(string text)
    {
        if (_words is null) return text;
        return _words.Replace(text.Normalize(NormalizationForm.FormC), m =>
        {
            var to = _map[m.Value];
            if (m.Value.Length > 1 && m.Value.All(c => !char.IsLetter(c) || char.IsUpper(c))) return to.ToUpperInvariant();
            if (char.IsUpper(m.Value[0])) return char.ToUpperInvariant(to[0]) + to[1..];
            return to;
        });
    }
}
