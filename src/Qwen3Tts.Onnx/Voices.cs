using System.Globalization;
using System.Text.Json;

namespace Qwen3Tts.Onnx;

/// <summary>A named voice from voices.json: a weighted mix of the model's built-in speakers.</summary>
public sealed record VoiceDef(string Name, IReadOnlyList<(string Speaker, float Weight)> Mix, string? Description);

/// <summary>
/// Voices beyond the 9 built-in speakers, without training. In Qwen3-TTS CustomVoice a speaker is one row of the
/// codec embedding table, placed in the prompt as a codec tag. The rows share a large common part (cosine 0.90-0.97
/// between speakers, norm ~10), so a voice is built around their mean m:
/// <code>v = m + Σ w_i (e_i - m)</code>
/// With weights summing to 1 this is the plain weighted average of the rows; a single speaker with a weight above 1
/// exaggerates what sets it apart from the others, below 1 moves it towards the average voice.
/// </summary>
public static class Voices
{
    /// <summary>
    /// Reads voices.json: <c>{ "name": { "mix": { "serena": 0.6, "vivian": 0.4 }, "description": "..." } }</c>.
    /// Missing file = no extra voices.
    /// </summary>
    public static Dictionary<string, VoiceDef> Load(string? path)
    {
        var result = new Dictionary<string, VoiceDef>(StringComparer.OrdinalIgnoreCase);
        if (path is null || !File.Exists(path)) return result;
        using var doc = JsonDocument.Parse(File.ReadAllText(path), new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true });
        foreach (var v in doc.RootElement.EnumerateObject())
        {
            if (v.Name.StartsWith('$')) continue;   // "$comment" etc.
            var mix = v.Value.GetProperty("mix").EnumerateObject().Select(p => (p.Name.ToLowerInvariant(), p.Value.GetSingle())).ToList();
            string? desc = v.Value.TryGetProperty("description", out var d) ? d.GetString() : null;
            result[v.Name] = new VoiceDef(v.Name, mix, desc);
        }
        return result;
    }

    /// <summary>Inline mix: <c>serena:0.6+vivian:0.4</c> (a name without a weight counts 1).</summary>
    public static List<(string Speaker, float Weight)> ParseMix(string spec) =>
        spec.Split('+', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(part =>
        {
            var kv = part.Split(':', 2, StringSplitOptions.TrimEntries);
            float w = kv.Length == 2 ? float.Parse(kv[1], CultureInfo.InvariantCulture) : 1f;
            return (kv[0].ToLowerInvariant(), w);
        }).ToList();

    public static bool IsInlineMix(string spec) => spec.Contains('+') || spec.Contains(':');

    /// <summary>Canonical text of a mix (also the prefix-cache key).</summary>
    public static string Format(IEnumerable<(string Speaker, float Weight)> mix) =>
        string.Join('+', mix.Select(m => $"{m.Speaker}:{m.Weight.ToString("0.###", CultureInfo.InvariantCulture)}"));

    /// <summary>v = m + Σ w_i (e_i - m), m = mean of all built-in speaker rows.</summary>
    internal static float[] Build(IReadOnlyList<(string Speaker, float Weight)> mix, ModelConfig cfg, Func<int, ReadOnlySpan<float>> row, int hidden)
    {
        var mean = new float[hidden];
        foreach (var id in cfg.Speakers.Values)
            System.Numerics.Tensors.TensorPrimitives.Add(mean, row(id), mean);
        System.Numerics.Tensors.TensorPrimitives.Divide(mean, cfg.Speakers.Count, mean);
        var v = (float[])mean.Clone();
        var diff = new float[hidden];
        foreach (var (spk, w) in mix)
        {
            if (!cfg.Speakers.TryGetValue(spk, out int id))
                throw new ArgumentException($"Unknown speaker '{spk}' in voice mix. Built-in: {string.Join(", ", cfg.Speakers.Keys)}");
            System.Numerics.Tensors.TensorPrimitives.Subtract(row(id), mean, diff);
            System.Numerics.Tensors.TensorPrimitives.MultiplyAdd(diff, w, v, v);
        }
        return v;
    }
}
