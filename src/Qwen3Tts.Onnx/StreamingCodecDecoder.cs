using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Qwen3Tts.Onnx;

/// <summary>
/// Exact streaming codec decoder (tools/export/export_codec_stream.py):
/// <c>codec_pre</c> (RVQ + causal pre-conv + sliding-window transformer with its own KV cache) runs only on new frames,
/// the vocoder then runs either
/// <list type="bullet">
/// <item><c>codec_post_stream</c> (export_codec_post_stream.py): stateful, every causal conv carries its input
/// history in one flat state vector, so only the new latents are processed; or, for older exports,</item>
/// <item><c>codec_post</c>: stateless, on [8 context latents + new latents] (receptive field 8 frames), which with
/// chunks of 8 frames doubles the work of the most expensive graph.</item>
/// </list>
/// Either way the concatenated output equals a one-shot decode of the whole sequence.
/// </summary>
internal sealed class StreamingCodecDecoder : IDisposable
{
    private const int EmbedDim = 512, LatentDim = 1024, PostContext = 8;
    private readonly InferenceSession _pre;
    private readonly InferenceSession? _post, _postStream;
    private readonly int _postStateSize;
    private OrtValue? _postState;
    private IDisposableReadOnlyCollection<OrtValue>? _lastPostOutputs;
    private readonly RunOptions _ro = new();
    private readonly int _layers, _heads, _headDim, _groups;
    public int SamplesPerFrame { get; }

    private OrtValue _prevEmbed = null!;
    private OrtValue _pastKey = null!, _pastValue = null!;
    private IDisposableReadOnlyCollection<OrtValue>? _lastOutputs;
    private long _pos;
    private readonly float[] _latHist = new float[LatentDim * PostContext];   // [1024, ctx] channel-major, last ctx frames
    private int _latLen;

    /// <param name="cpuOps">The decoder runs on the CPU EP: use codec_post_stream_snake.onnx (fused SnakeBeta,
    /// <see cref="CustomOps"/>) when it exists. Q3_SNAKE=0 turns it off.</param>
    /// <param name="winograd">With cpuOps, prefer codec_post_stream_wino.onnx (k=7 convolutions as Winograd F(4,7),
    /// 95.7 dB against the original graph): 12-20 % less vocoder CPU time, but more memory traffic. The vocoder is
    /// off the critical path in every engine mode (CPU: the memory-bound LM slows by as much as it saves; WebGPU:
    /// the GPU LM sets the pace), so the engine leaves it off; Q3_WINO=1 / 0 overrides.</param>
    public StreamingCodecDecoder(string dir, SessionOptions options, int groups, bool cpuOps = false, bool winograd = false)
    {
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(Path.Combine(dir, "codec_stream.json")));
        var r = doc.RootElement;
        _layers = r.GetProperty("layers").GetInt32();
        _heads = r.GetProperty("heads").GetInt32();
        _headDim = r.GetProperty("head_dim").GetInt32();
        SamplesPerFrame = r.GetProperty("samples_per_frame").GetInt32();
        _groups = groups;
        _pre = new InferenceSession(Path.Combine(dir, "codec_pre.onnx"), options);
        var streamPath = Path.Combine(dir, "codec_post_stream.onnx");
        var snakePath = Path.Combine(dir, "codec_post_stream_snake.onnx");
        if (cpuOps && File.Exists(snakePath) && Environment.GetEnvironmentVariable("Q3_SNAKE") != "0")
        {
            CustomOps.Register(options);
            streamPath = snakePath;
            FusedSnake = true;
            // the same graph with its k=7 convolutions as Winograd F(4,7)/F(6,7) (tools/export/wino_vocoder.py)
            var winoPath = Path.Combine(dir, "codec_post_stream_wino.onnx");
            var env = Environment.GetEnvironmentVariable("Q3_WINO");
            if (File.Exists(winoPath) && (env == "1" || (winograd && env != "0")))
            {
                streamPath = winoPath;
                Winograd = true;
            }
        }
        if (File.Exists(streamPath) && r.TryGetProperty("post_state_size", out var n))
        {
            _postStateSize = n.GetInt32();
            _postStream = new InferenceSession(streamPath, options);
        }
        else _post = new InferenceSession(Path.Combine(dir, "codec_post.onnx"), options);
        Reset();
    }

    public bool FusedSnake { get; }
    /// <summary>The vocoder graph with Winograd convolutions is in use.</summary>
    public bool Winograd { get; }

    public void Reset()
    {
        if (_lastOutputs is not null) { _lastOutputs.Dispose(); _lastOutputs = null; }
        else { _prevEmbed?.Dispose(); _pastKey?.Dispose(); _pastValue?.Dispose(); }
        _prevEmbed = OrtValue.CreateTensorValueFromMemory(new float[EmbedDim * 2], [1, EmbedDim, 2]);
        _pastKey = OrtValue.CreateTensorValueFromMemory(Array.Empty<float>(), [_layers, 1, _heads, 0, _headDim]);
        _pastValue = OrtValue.CreateTensorValueFromMemory(Array.Empty<float>(), [_layers, 1, _heads, 0, _headDim]);
        _pos = 0;
        _latLen = 0;
        if (_postStream is not null)
        {
            if (_lastPostOutputs is not null) { _lastPostOutputs.Dispose(); _lastPostOutputs = null; }
            else _postState?.Dispose();
            _postState = OrtValue.CreateTensorValueFromMemory(new float[_postStateSize], [_postStateSize]);
        }
    }

    public bool Stateful => _postStream is not null;

    /// <summary>Decodes new frames [start, end) and returns their PCM samples (24 kHz).</summary>
    public float[] Decode(IReadOnlyList<int[]> frames, int start, int end)
    {
        int s = end - start;
        if (s <= 0) return [];
        var codes = new long[_groups * s];
        for (int t = 0; t < s; t++)
        {
            var f = frames[start + t];
            for (int g = 0; g < _groups; g++) codes[g * s + t] = f[g];
        }
        using var codesV = OrtValue.CreateTensorValueFromMemory(codes, [1, _groups, s]);
        using var posV = OrtValue.CreateTensorValueFromMemory(new[] { _pos }, []);
        var outs = _pre.Run(_ro, ["codes", "prev_embed", "past_key", "past_value", "start_pos"],
            [codesV, _prevEmbed, _pastKey, _pastValue, posV], ["latent", "next_embed", "present_key", "present_value"]);
        // the state tensors of this call become the inputs of the next one (no copies)
        if (_lastOutputs is not null) _lastOutputs.Dispose();
        else { _prevEmbed.Dispose(); _pastKey.Dispose(); _pastValue.Dispose(); }
        _lastOutputs = outs;
        _prevEmbed = outs[1]; _pastKey = outs[2]; _pastValue = outs[3];
        _pos += s;

        if (_postStream is not null)
        {
            var po = _postStream.Run(_ro, ["latent", "state"], [outs[0], _postState!], ["audio", "next_state"]);
            var pcm = po[0].GetTensorDataAsSpan<float>().ToArray();
            if (_lastPostOutputs is not null) _lastPostOutputs.Dispose(); else _postState!.Dispose();
            _lastPostOutputs = po;
            _postState = po[1];
            return pcm;
        }

        // post: [ctx latents | new latents] along time, channel-major layout [1,1024,T]
        var lat = outs[0].GetTensorDataAsSpan<float>();
        int ctx = _latLen, T = ctx + s;
        var input = new float[LatentDim * T];
        for (int c = 0; c < LatentDim; c++)
        {
            _latHist.AsSpan(c * PostContext + (PostContext - ctx), ctx).CopyTo(input.AsSpan(c * T, ctx));
            lat.Slice(c * s, s).CopyTo(input.AsSpan(c * T + ctx, s));
        }
        // keep the last PostContext latent frames for the next call
        int keep = Math.Min(PostContext, T);
        for (int c = 0; c < LatentDim; c++)
            input.AsSpan(c * T + T - keep, keep).CopyTo(_latHist.AsSpan(c * PostContext + PostContext - keep, keep));
        _latLen = keep;

        using var latV = OrtValue.CreateTensorValueFromMemory(input, [1, LatentDim, T]);
        using var audio = _post!.Run(_ro, ["latent"], [latV], ["audio"]);
        return audio[0].GetTensorDataAsSpan<float>()[(ctx * SamplesPerFrame)..].ToArray();
    }

    public void Dispose()
    {
        if (_lastOutputs is not null) _lastOutputs.Dispose();
        else { _prevEmbed.Dispose(); _pastKey.Dispose(); _pastValue.Dispose(); }
        if (_lastPostOutputs is not null) _lastPostOutputs.Dispose(); else _postState?.Dispose();
        _ro.Dispose(); _pre.Dispose(); _post?.Dispose(); _postStream?.Dispose();
    }
}
