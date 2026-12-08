using Microsoft.ML.OnnxRuntime;

namespace Qwen3Tts.Onnx;

/// <summary>
/// Runs cp_frame.onnx (tools/export/build_cp_frame.py): all 15 code-predictor steps of one frame, including
/// top-k sampling, in a single Run. Inputs are the talker hidden state + code-0 embedding and 15 uniforms;
/// outputs are codebooks 1..15 and the sum of their embeddings (the talker's next input needs it).
/// <para>CPU: host buffers bound once. GPU: device buffers bound once, filled and read with explicit copies; every
/// shape in the graph is static, so the whole frame can be captured (WebGPU graph capture / CUDA graphs) and
/// replayed, which removes the per-kernel launch cost that dominates these tiny M=1 steps.</para>
/// </summary>
internal sealed class CpFrameRunner : IDisposable
{
    private readonly InferenceSession _session;
    private readonly OrtIoBinding _binding;
    private readonly RunOptions _run = new();
    private readonly float[] _embeds, _rand, _invTemp, _sum, _codes;
    private readonly OrtValue[] _host;
    private readonly OrtValue[]? _device;
    private readonly OrtAllocator? _allocator;
    private readonly IDeviceCopy? _copy;
    private readonly long[] _bytes;
    private readonly List<OrtValue> _kv = [];

    public int Steps { get; }
    public bool Captured { get; }

    public CpFrameRunner(string path, SessionOptions options, int hidden, int steps, DeviceContext? device = null, bool capture = false)
    {
        Steps = steps;
        _session = new InferenceSession(path, options);
        _embeds = new float[2 * hidden]; _rand = new float[steps]; _invTemp = [1f]; _sum = new float[hidden]; _codes = new float[steps];
        long[][] dims = [[1, 2, hidden], [steps], [1], [steps], [1, hidden]];
        _host =
        [
            OrtValue.CreateTensorValueFromMemory(_embeds, dims[0]),
            OrtValue.CreateTensorValueFromMemory(_rand, dims[1]),
            OrtValue.CreateTensorValueFromMemory(_invTemp, dims[2]),
            OrtValue.CreateTensorValueFromMemory(_codes, dims[3]),
            OrtValue.CreateTensorValueFromMemory(_sum, dims[4]),
        ];
        _bytes = [_embeds.Length * 4L, _rand.Length * 4L, 4, _codes.Length * 4L, _sum.Length * 4L];
        string[] names = ["inputs_embeds", "rand", "inv_temperature", "codes", "embed_sum"];
        _binding = _session.CreateIoBinding();
        if (device is not null)
        {
            _allocator = new OrtAllocator(_session, device.Memory);
            _copy = device.Copy;
            _device = dims.Select(d => OrtValue.CreateAllocatedTensorValue(_allocator, Microsoft.ML.OnnxRuntime.Tensors.TensorElementType.Float, d)).ToArray();
            for (int i = 0; i < 3; i++) _binding.BindInput(names[i], _device[i]);
            for (int i = 3; i < 5; i++) _binding.BindOutput(names[i], _device[i]);
            Captured = capture;
        }
        else
        {
            for (int i = 3; i < 5; i++) _binding.BindOutput(names[i], _host[i]);
        }
        BindStaticKv();
    }

    /// <summary>
    /// A static-KV frame graph (build_cp_frame.py --kv static) takes one cache per layer and kind as input kv.{i}.{kind}
    /// and returns every step's present s{j}/present.{i}.{kind}. All of them are bound to the same buffer, so
    /// GroupQueryAttention sees past == present and updates the cache in place (required for WebGPU graph capture).
    /// </summary>
    private void BindStaticKv()
    {
        var byKey = new Dictionary<string, OrtValue>(StringComparer.Ordinal);
        foreach (var (name, meta) in _session.InputMetadata)
        {
            if (!name.StartsWith("kv.", StringComparison.Ordinal)) continue;
            long[] shape = meta.Dimensions.Select(d => (long)d).ToArray();
            var v = OrtValue.CreateAllocatedTensorValue(_allocator ?? OrtAllocator.DefaultInstance, meta.ElementDataType, shape);
            _kv.Add(v);
            byKey[name[3..]] = v;
            _binding.BindInput(name, v);
        }
        if (byKey.Count == 0) return;
        foreach (var name in _session.OutputNames)
        {
            int at = name.IndexOf("/present.", StringComparison.Ordinal);
            if (at >= 0) _binding.BindOutput(name, byKey[name[(at + "/present.".Length)..]]);
        }
    }

    /// <param name="embeds">[2*H]: talker hidden state, then the code-0 embedding.</param>
    /// <param name="rand">15 uniforms in [0,1); all zero = greedy.</param>
    public void Run(ReadOnlySpan<float> embeds, ReadOnlySpan<float> rand, float invTemperature, Span<int> codes)
    {
        embeds.CopyTo(_embeds);
        rand.CopyTo(_rand);
        _invTemp[0] = invTemperature;
        if (_device is not null)
        {
            for (int i = 0; i < 3; i++) _copy!.Upload(_host[i], _device[i], _bytes[i]);
            _session.RunWithBinding(_run, _binding);
            for (int i = 3; i < 5; i++) _copy!.Download(_device[i], _host[i], _bytes[i]);
        }
        else
        {
            // CPU: inputs bound per Run (cheap; a GPU EP would copy a host input at bind time)
            _binding.BindInput("inputs_embeds", _host[0]);
            _binding.BindInput("rand", _host[1]);
            _binding.BindInput("inv_temperature", _host[2]);
            _session.RunWithBinding(_run, _binding);
        }
        for (int i = 0; i < Steps; i++) codes[i] = (int)MathF.Round(_codes[i]);
    }

    /// <summary>Sum of the codec embeddings of codebooks 1..15 of the last frame.</summary>
    public ReadOnlySpan<float> EmbedSum => _sum;

    public void Dispose()
    {
        // device tensors belong to the session's allocator: release them before the session
        _binding.Dispose(); _run.Dispose();
        if (_device is not null) foreach (var v in _device) v.Dispose();
        foreach (var v in _kv) v.Dispose();
        _allocator?.Dispose();
        _session.Dispose();
        foreach (var v in _host) v.Dispose();
    }
}
