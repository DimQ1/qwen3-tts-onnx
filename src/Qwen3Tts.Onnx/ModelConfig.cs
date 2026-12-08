using System.Text.Json;

namespace Qwen3Tts.Onnx;

/// <summary>Runtime description written by tools/export/build_lm_onnx.py (qwen3_tts_onnx.json).</summary>
public sealed class ModelConfig
{
    public required string Directory { get; init; }
    public required string Precision { get; init; }
    public required string HeadMode { get; init; }
    public int HiddenSize { get; init; }
    public int NumCodeGroups { get; init; }
    public int TextVocabSize { get; init; }
    public required LmShape Talker { get; init; }
    public required LmShape CodePredictor { get; init; }
    public required IReadOnlyDictionary<string, int> Tokens { get; init; }
    public required IReadOnlyDictionary<string, int> Codec { get; init; }
    public required IReadOnlyDictionary<string, int> Languages { get; init; }
    public required IReadOnlyDictionary<string, int> Speakers { get; init; }
    public required IReadOnlyDictionary<string, string?> SpeakerDialect { get; init; }
    public int SampleRate { get; init; }
    public int SamplesPerFrame { get; init; }

    public int CodecEos => Codec["codec_eos_token_id"];

    public sealed record LmShape(int Layers, int KvHeads, int HeadDim, int VocabSize, int MaxPositions);

    public static ModelConfig Load(string dir)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(dir, "qwen3_tts_onnx.json")));
        var r = doc.RootElement;
        static LmShape Shape(JsonElement e) => new(e.GetProperty("layers").GetInt32(), e.GetProperty("kv_heads").GetInt32(),
            e.GetProperty("head_dim").GetInt32(), e.GetProperty("vocab_size").GetInt32(), e.GetProperty("max_positions").GetInt32());
        static Dictionary<string, int> Ints(JsonElement e) => e.EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetInt32());
        return new ModelConfig
        {
            Directory = dir,
            Precision = r.GetProperty("precision").GetString()!,
            HeadMode = r.TryGetProperty("head_mode", out var hm) ? hm.GetString()! : "gather",
            HiddenSize = r.GetProperty("hidden_size").GetInt32(),
            NumCodeGroups = r.GetProperty("num_code_groups").GetInt32(),
            TextVocabSize = r.GetProperty("text_vocab_size").GetInt32(),
            Talker = Shape(r.GetProperty("talker")),
            CodePredictor = Shape(r.GetProperty("code_predictor")),
            Tokens = Ints(r.GetProperty("tokens")),
            Codec = Ints(r.GetProperty("codec")),
            Languages = Ints(r.GetProperty("languages")),
            Speakers = Ints(r.GetProperty("speakers")),
            SpeakerDialect = r.GetProperty("speaker_dialect").EnumerateObject()
                .ToDictionary(p => p.Name, p => p.Value.ValueKind == JsonValueKind.String ? p.Value.GetString() : null),
            SampleRate = r.GetProperty("sample_rate").GetInt32(),
            SamplesPerFrame = r.GetProperty("samples_per_frame").GetInt32(),
        };
    }
}
