using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Qwen3Tts.Onnx;

/// <summary>
/// Runs a decoder graph built by build_lm_onnx.py (GroupQueryAttention + KV cache) with IOBinding:
/// <list type="bullet">
/// <item>KV cache tensors live on the EP device (CUDA/WebGPU memory or CPU) with a fixed capacity and are bound
/// as both past_* input and present_* output, so GQA appends new keys/values in place (no per-step copies).</item>
/// <item>Per-step inputs (embeddings, seqlens_k, head index) are written to pre-allocated host tensors. On CPU those
/// are bound directly; on a GPU they are copied into device tensors that stay bound (see <see cref="IDeviceCopy"/>).</item>
/// <item>total_sequence_length is a CPU input of GQA on every EP and is bound once.</item>
/// <item>logits/hidden are bound to CPU tensors that ORT fills at the end of each run.</item>
/// </list>
/// </summary>
internal sealed class LmRunner : IDecoderLm
{
    private readonly InferenceSession _session;
    private readonly OrtIoBinding _binding;
    private readonly RunOptions _runOptions = new();
    private readonly ModelConfig.LmShape _shape;
    private readonly TensorElementType _kvType;
    private readonly OrtAllocator? _deviceAllocator;
    private readonly IDeviceCopy? _copy;
    private readonly OrtMemoryInfo _kvMemInfo;
    private readonly int _embedDim;

    private OrtValue[] _kv = [];
    private long _capacity;
    private int _length;

    // host staging (CPU: also the bound tensors)
    private readonly Staged _embeds1;            // [1,1,E]
    private Staged? _embedsN;                    // [1,S,E] prefill, re-created per size
    private readonly Staged _seqlens;            // int32 [1]
    private readonly Staged? _headIndex;         // int64 []
    private readonly OrtValue _total;            // int32 [] (CPU input on all EPs)
    private readonly OrtValue _logits;           // float [1,V]
    private readonly OrtValue? _hiddenOut;       // float [1,H]
    private readonly OrtValue? _dLogits, _dHidden;  // device outputs (CUDA graph mode)
    private readonly bool _cudaGraph;
    private readonly Dictionary<int, RunOptions> _graphRuns = [];
    private Staged? _boundEmbeds;
    private OrtValue? _boundHead;
    private readonly Dictionary<OrtValue, OrtValue> _deviceHeads = new(ReferenceEqualityComparer.Instance);

    public bool HasHeadIndex { get; }
    /// <summary>The graph has no GroupQueryAttention (explicit_talker.py): positions and an additive mask are inputs.</summary>
    public bool ExplicitAttention { get; }
    public bool HasHeadWeightInput { get; }
    public int Length => _length;
    /// <summary>
    /// Pass the KV capacity as total_sequence_length instead of the live length. GPU GQA then masks by seqlens_k
    /// alone, so every step has the same host-side parameters - required to replay a captured CUDA graph.
    /// </summary>
    public bool FixedTotal { get; set; }
    public string DeviceName => _kvMemInfo.Name;
    public TensorElementType KvType => _kvType;
    public InferenceSession Session => _session;
    public ReadOnlySpan<float> Logits => _logits.GetTensorDataAsSpan<float>();
    public ReadOnlySpan<float> Hidden => _hiddenOut is null ? default : _hiddenOut.GetTensorDataAsSpan<float>();

    /// <param name="device">EP device memory and copier, null for the CPU EP.</param>
    /// <param name="cudaGraph">
    /// The session was created with enable_cuda_graph: single-token and short fixed-size runs are captured once per
    /// shape (gpu_graph_id = seq) and replayed, which removes the per-kernel launch cost. All inputs and outputs are
    /// then device tensors at fixed addresses, and total_sequence_length is pinned to the capacity.
    /// Only for runners whose KV capacity never grows after the first Reserve.
    /// </param>
    public LmRunner(string path, SessionOptions options, ModelConfig.LmShape shape, int hidden, DeviceContext? device = null,
                    bool cudaGraph = false)
    {
        _session = new InferenceSession(path, options);
        _shape = shape;
        var meta = _session.InputMetadata;
        _kvType = meta["past_key_values.0.key"].ElementDataType;
        HasHeadIndex = meta.ContainsKey("head_index");
        HasHeadWeightInput = meta.ContainsKey("lm_head_weight");
        ExplicitAttention = meta.ContainsKey("attn_bias");
        _embedDim = (int)meta["inputs_embeds"].Dimensions[2];

        _kvMemInfo = device?.Memory ?? OrtMemoryInfo.DefaultInstance;
        _deviceAllocator = device is null ? null : new OrtAllocator(_session, device.Memory);
        _copy = device?.Copy;

        _binding = _session.CreateIoBinding();
        var cpu = OrtAllocator.DefaultInstance;
        _embeds1 = NewStaged(TensorElementType.Float, [1, 1, _embedDim]);
        _seqlens = NewStaged(TensorElementType.Int32, [1]);
        _total = OrtValue.CreateAllocatedTensorValue(cpu, TensorElementType.Int32, []);
        if (!ExplicitAttention)
        {
            _binding.BindInput("seqlens_k", _seqlens.Bound);
            _binding.BindInput("total_sequence_length", _total);
        }
        _cudaGraph = cudaGraph && _deviceAllocator is not null;
        FixedTotal = _cudaGraph;
        _logits = OrtValue.CreateAllocatedTensorValue(cpu, TensorElementType.Float, [1, shape.VocabSize]);
        if (_cudaGraph) _dLogits = OrtValue.CreateAllocatedTensorValue(_deviceAllocator!, TensorElementType.Float, [1, shape.VocabSize]);
        _binding.BindOutput("logits", _dLogits ?? _logits);
        if (_session.OutputMetadata.ContainsKey("hidden"))
        {
            _hiddenOut = OrtValue.CreateAllocatedTensorValue(cpu, TensorElementType.Float, [1, hidden]);
            if (_cudaGraph) _dHidden = OrtValue.CreateAllocatedTensorValue(_deviceAllocator!, TensorElementType.Float, [1, hidden]);
            _binding.BindOutput("hidden", _dHidden ?? _hiddenOut);
        }
        if (HasHeadIndex)
        {
            _headIndex = NewStaged(TensorElementType.Int64, []);
            _binding.BindInput("head_index", _headIndex.Bound);
        }
    }

    /// <summary>A host tensor plus, on a GPU EP, its device twin (the one that is bound).</summary>
    private sealed class Staged(OrtValue host, OrtValue? device, long bytes) : IDisposable
    {
        public OrtValue Host { get; } = host;
        public OrtValue Bound => device ?? Host;
        public long Bytes { get; } = bytes;
        public void Dispose() { Host.Dispose(); device?.Dispose(); }
    }

    private Staged NewStaged(TensorElementType type, long[] dims)
    {
        var host = OrtValue.CreateAllocatedTensorValue(OrtAllocator.DefaultInstance, type, dims);
        var bytes = (long)host.GetTensorMutableRawData().Length;
        var dev = _deviceAllocator is null ? null : OrtValue.CreateAllocatedTensorValue(_deviceAllocator, type, dims);
        return new Staged(host, dev, bytes);
    }

    private void Push(Staged s)
    {
        if (_copy is not null) _copy.Upload(s.Host, s.Bound, s.Bytes);
    }

    /// <summary>Makes sure the KV buffers hold at least <paramref name="capacity"/> positions. Existing content is discarded.</summary>
    public void Reserve(long capacity)
    {
        if (capacity <= _capacity) return;
        if (_cudaGraph && _capacity > 0)
            throw new InvalidOperationException("A CUDA-graph runner cannot grow its KV cache with Reserve: use Fit/Grow.");
        SetKv(capacity, keep: false);
    }

    /// <summary>KV content can be kept while the buffer grows (CPU EP and CUDA; WebGPU copies whole tensors only).</summary>
    public bool CanGrow => _copy is null || _copy.CanCopyRows;
    public long Capacity => _capacity;

    /// <summary>
    /// GPU attention (ORT's CUDA GroupQueryAttention on Turing) costs time in proportion to the KV buffer's capacity,
    /// not only to the live length: a 1600-position talker cache adds ~2.2 ms per step over a 64-position one. So the
    /// cache is sized in buckets of 256·2^k that track the live length (<see cref="Fit"/> at a new utterance,
    /// <see cref="Grow"/> when it fills up) instead of one buffer for the longest possible utterance.
    /// </summary>
    public static long Bucket(long n) { long b = 256; while (b < n) b *= 2; return b; }

    /// <summary>Sizes the cache to the bucket of <paramref name="capacity"/> (shrinking too). Content is discarded.</summary>
    public void Fit(long capacity)
    {
        long b = Bucket(capacity);
        if (b != _capacity) SetKv(b, keep: false);
        _length = 0;
    }

    /// <summary>Grows the cache to the bucket of <paramref name="capacity"/>, keeping the cached positions.</summary>
    public void Grow(long capacity)
    {
        long b = Bucket(capacity);
        if (b > _capacity) SetKv(b, keep: true);
    }

    /// <summary>
    /// CUDA-graph runners keep one KV set per capacity bucket for the session's lifetime: a captured graph replays
    /// with the addresses it was recorded with, so returning to a bucket reuses its buffers and its graphs
    /// (gpu_graph_id = 8 * bucket index + seq). At most ~440 MB for the 256..2048 buckets of the talker in fp16.
    /// </summary>
    private readonly Dictionary<long, OrtValue[]> _kvBuckets = [];
    private readonly Dictionary<long, int> _bucketIds = [];
    private int _graphBase;

    private void SetKv(long capacity, bool keep)
    {
        var old = _kv;
        long oldCap = _capacity;
        OrtValue[] kv;
        if (_cudaGraph && _kvBuckets.TryGetValue(capacity, out var cached)) kv = cached;
        else
        {
            var alloc = _deviceAllocator ?? OrtAllocator.DefaultInstance;
            kv = new OrtValue[_shape.Layers * 2];
            long[] dims = [1, _shape.KvHeads, capacity, _shape.HeadDim];
            for (int i = 0; i < kv.Length; i++)
            {
                OrtValue v;
                if (_cudaGraph && _copy is CudaDeviceCopy cuda)
                {
                    // outside the session arena: a bucket allocated after some graphs were captured could otherwise
                    // share memory with their intermediates and be overwritten (even with -inf) by every replay
                    long bytes = dims.Aggregate(1L, (a, d) => a * d) * (_kvType == TensorElementType.Float ? 4 : 2);
                    nint ptr = cuda.Malloc(bytes);
                    _rawDevice.Add(ptr);
                    v = OrtValue.CreateTensorValueWithData(_kvMemInfo, _kvType, dims, ptr, bytes);
                }
                else v = OrtValue.CreateAllocatedTensorValue(alloc, _kvType, dims);
                // GPU attention kernels work on whole tiles of the shared buffer and weight the unused tail by 0,
                // but 0 * NaN = NaN, so the uninitialised memory must not hold stale NaN bit patterns.
                if (_copy is not null) _copy.Zero(v);
                else v.GetTensorMutableRawData().Clear();
                kv[i] = v;
            }
            if (_cudaGraph) _kvBuckets[capacity] = kv;
        }
        if (keep && _length > 0 && old.Length > 0)
        {
            // [1, kv heads, capacity, head dim]: one row of length*headDim elements per head
            long es = _kvType == TensorElementType.Float ? 4 : 2, row = (long)_length * _shape.HeadDim * es;
            for (int i = 0; i < kv.Length; i++)
            {
                if (_copy is not null) _copy.CopyRows(old[i], oldCap * _shape.HeadDim * es, kv[i], capacity * _shape.HeadDim * es, row, _shape.KvHeads);
                else
                {
                    var s = old[i].GetTensorMutableRawData(); var d = kv[i].GetTensorMutableRawData();
                    for (int h = 0; h < _shape.KvHeads; h++)
                        s.Slice((int)(h * oldCap * _shape.HeadDim * es), (int)row).CopyTo(d.Slice((int)(h * capacity * _shape.HeadDim * es)));
                }
            }
        }
        if (!_cudaGraph) foreach (var v in old) v.Dispose();
        _kv = kv;
        for (int i = 0; i < _shape.Layers; i++)
            for (int j = 0; j < 2; j++)
            {
                var kind = j == 0 ? "key" : "value";
                _binding.BindInput($"past_key_values.{i}.{kind}", kv[i * 2 + j]);
                _binding.BindOutput($"present.{i}.{kind}", kv[i * 2 + j]);   // same buffer -> GQA shares past/present
            }
        _capacity = capacity;
        if (!keep) _length = 0;
        if (_cudaGraph)
        {
            if (!_bucketIds.TryGetValue(capacity, out int id)) _bucketIds[capacity] = id = _bucketIds.Count + 1;
            _graphBase = 8 * id;
        }
    }

    public void Reset() => _length = 0;

    /// <summary>
    /// KV of a constant prompt prefix (role tokens + codec tags of one speaker/language), saved once and copied back
    /// on the device at the next utterance. A multi-token prefill costs ~110 ms on CUDA (MatMulNBits with M &gt; 1,
    /// uncaptured), a captured single-token step ~5 ms, so the prompt then costs one cached copy plus one step.
    /// </summary>
    private readonly Dictionary<string, (OrtValue[] Kv, int Length)> _prefixes = [];
    private readonly List<nint> _rawDevice = [];
    public bool CanCachePrefix => _copy is CudaDeviceCopy;

    public void SavePrefix(string key)
    {
        if (!CanCachePrefix || _prefixes.ContainsKey(key) || _length == 0) return;
        long es = _kvType == TensorElementType.Float ? 4 : 2, row = (long)_length * _shape.HeadDim * es;
        var saved = new OrtValue[_kv.Length];
        var cuda = (CudaDeviceCopy)_copy!;
        for (int i = 0; i < saved.Length; i++)
        {
            // not from the session arena: a later CUDA-graph replay could reuse that memory for its intermediates
            long bytes = row * _shape.KvHeads;
            nint ptr = cuda.Malloc(bytes);
            _rawDevice.Add(ptr);
            saved[i] = OrtValue.CreateTensorValueWithData(_kvMemInfo, _kvType, [1, _shape.KvHeads, _length, _shape.HeadDim], ptr, bytes);
            _copy!.CopyRows(_kv[i], _capacity * _shape.HeadDim * es, saved[i], row, row, _shape.KvHeads);
        }
        _prefixes[key] = (saved, _length);
    }

    /// <summary>Puts a saved prefix at the start of the cache (which must hold it) and continues after it.</summary>
    public bool RestorePrefix(string key)
    {
        if (!_prefixes.TryGetValue(key, out var p) || p.Length > _capacity) return false;
        long es = _kvType == TensorElementType.Float ? 4 : 2, row = (long)p.Length * _shape.HeadDim * es;
        for (int i = 0; i < _kv.Length; i++)
            _copy!.CopyRows(p.Kv[i], row, _kv[i], _capacity * _shape.HeadDim * es, row, _shape.KvHeads);
        _length = p.Length;
        return true;
    }

    /// <summary>Runs <paramref name="seq"/> new positions. <paramref name="embeds"/> holds seq*E floats.</summary>
    void IDecoderLm.Run(ReadOnlySpan<float> embeds, int seq, int headIndex) => Run(embeds, seq, headIndex);

    /// <summary>
    /// Longer runs are split into runs of at most this many rows (0: never). ORT's CUDA MatMulNBits is fast up to
    /// 4 rows and then switches path: talker int8-fp16 on a GTX 1660 Ti costs 4.9 / 6.7 / 9.6 ms for 1 / 2 / 4 rows
    /// but 110 ms for 8, so a 16-row prompt took ~370 ms in one run and ~40 ms in four (each a captured graph).
    /// </summary>
    public int MaxRowsPerRun { get; set; }

    /// <summary>CUDA-graph runners capture runs of up to this many rows; longer ones run uncaptured.</summary>
    public int MaxCapturedRows { get; set; } = int.TryParse(Environment.GetEnvironmentVariable("Q3_CAPROWS"), out var c) ? c : 4;

    public void Run(ReadOnlySpan<float> embeds, int seq, int headIndex = -1, OrtValue? headWeight = null)
    {
        if (MaxRowsPerRun > 0 && seq > MaxRowsPerRun)
        {
            for (int s = 0; s < seq; s += MaxRowsPerRun)
            {
                int n = Math.Min(MaxRowsPerRun, seq - s);
                RunRows(embeds.Slice(s * _embedDim, n * _embedDim), n, headIndex, headWeight);
            }
            return;
        }
        RunRows(embeds, seq, headIndex, headWeight);
    }

    private void RunRows(ReadOnlySpan<float> embeds, int seq, int headIndex, OrtValue? headWeight)
    {
        int total = _length + seq;
        if (total > _capacity) throw new InvalidOperationException($"KV capacity {_capacity} exceeded ({total}).");
        Staged e;
        if (seq == 1) e = _embeds1;
        else if (seq <= 4)
        {
            // captured graphs (seq <= 4) replay with the addresses they were recorded with: one tensor per size
            if (!_embedsSmall.TryGetValue(seq, out e!)) _embedsSmall[seq] = e = NewStaged(TensorElementType.Float, [1, seq, _embedDim]);
        }
        else
        {
            if (_embedsN is null || _embedsN.Bytes != (long)seq * _embedDim * sizeof(float))
            {
                _embedsN?.Dispose();
                _embedsN = NewStaged(TensorElementType.Float, [1, seq, _embedDim]);
            }
            e = _embedsN;
        }
        embeds.CopyTo(e.Host.GetTensorMutableDataAsSpan<float>());
        Push(e);
        if (!ReferenceEquals(e, _boundEmbeds)) { _binding.BindInput("inputs_embeds", e.Bound); _boundEmbeds = e; }

        if (ExplicitAttention) SetPositions(seq);
        else
        {
            _seqlens.Host.GetTensorMutableDataAsSpan<int>()[0] = total - 1;
            Push(_seqlens);
            _total.GetTensorMutableDataAsSpan<int>()[0] = FixedTotal ? (int)_capacity : total;
        }
        if (_headIndex is not null)
        {
            _headIndex.Host.GetTensorMutableDataAsSpan<long>()[0] = headIndex;
            Push(_headIndex);
        }
        if (headWeight is not null)
        {
            var hw = _copy is null ? headWeight : DeviceHead(headWeight);
            if (!ReferenceEquals(hw, _boundHead)) { _binding.BindInput("lm_head_weight", hw); _boundHead = hw; }
        }
        _session.RunWithBinding(RunOptionsFor(seq), _binding);

        if (_cudaGraph)
        {
            _copy!.Download(_dLogits!, _logits, _logits.GetTensorMutableRawData().Length);
            if (_dHidden is not null) _copy.Download(_dHidden, _hiddenOut!, _hiddenOut!.GetTensorMutableRawData().Length);
        }
        _length = total;
    }

    // Explicit-attention graphs: position_ids [1,S] and attn_bias [S,capacity]. A captured graph replays with the
    // addresses it was recorded with, so short runs keep one tensor per (bucket, seq); long prefills share one.
    private readonly Dictionary<int, Staged> _posSmall = [];
    private readonly Dictionary<int, Staged> _embedsSmall = [];
    private readonly Dictionary<(long, int), Staged> _biasSmall = [];
    private Staged? _posN, _biasN, _boundPos, _boundBias;

    private Staged PosTensor(int seq)
    {
        if (seq <= 4)
        {
            if (!_posSmall.TryGetValue(seq, out var s)) _posSmall[seq] = s = NewStaged(TensorElementType.Int64, [1, seq]);
            return s;
        }
        if (_posN is null || _posN.Bytes != seq * 8L) { _posN?.Dispose(); _posN = NewStaged(TensorElementType.Int64, [1, seq]); }
        return _posN;
    }

    private Staged BiasTensor(int seq)
    {
        if (seq <= 4)
        {
            if (!_biasSmall.TryGetValue((_capacity, seq), out var s))
                _biasSmall[(_capacity, seq)] = s = NewStaged(TensorElementType.Float16, [seq, _capacity]);
            return s;
        }
        if (_biasN is null || _biasN.Bytes != seq * _capacity * 2)
        { _biasN?.Dispose(); _biasN = NewStaged(TensorElementType.Float16, [seq, _capacity]); }
        return _biasN;
    }

    /// <summary>Positions _length.._length+seq-1; each query row sees the keys up to its own position (causal).</summary>
    private void SetPositions(int seq)
    {
        var p = PosTensor(seq);
        var ps = p.Host.GetTensorMutableDataAsSpan<long>();
        for (int s = 0; s < seq; s++) ps[s] = _length + s;
        Push(p);
        var b = BiasTensor(seq);
        var bs = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(b.Host.GetTensorMutableRawData());
        int cap = (int)_capacity;
        for (int s = 0; s < seq; s++)
        {
            var row = bs.Slice(s * cap, cap);
            int n = _length + s + 1;
            row[..n].Clear();             // fp16 0
            row[n..].Fill(0xFC00);        // fp16 -inf
        }
        Push(b);
        if (!ReferenceEquals(p, _boundPos)) { _binding.BindInput("position_ids", p.Bound); _boundPos = p; }
        if (!ReferenceEquals(b, _boundBias)) { _binding.BindInput("attn_bias", b.Bound); _boundBias = b; }
    }

    private RunOptions RunOptionsFor(int seq)
    {
        if (!_cudaGraph) return _runOptions;
        // one captured graph per input shape and KV bucket; long prompts (rare, variable) run uncaptured
        int id = seq <= MaxCapturedRows ? _graphBase + seq : -1;
        if (!_graphRuns.TryGetValue(id, out var ro))
        {
            ro = new RunOptions();
            ro.AddRunConfigEntry("gpu_graph_id", id.ToString());
            _graphRuns[id] = ro;
        }
        return ro;
    }

    /// <summary>Uploads a host head matrix once and reuses the device copy.</summary>
    private OrtValue DeviceHead(OrtValue host)
    {
        if (_deviceHeads.TryGetValue(host, out var dev)) return dev;
        var info = host.GetTensorTypeAndShape();
        if (_cudaGraph && _copy is CudaDeviceCopy cuda)
        {
            // persistent content: keep it out of the arena that captured graphs reuse (see SetKv)
            long bytes = host.GetTensorMutableRawData().Length;
            nint ptr = cuda.Malloc(bytes);
            _rawDevice.Add(ptr);
            dev = OrtValue.CreateTensorValueWithData(_kvMemInfo, info.ElementDataType, info.Shape, ptr, bytes);
        }
        else dev = OrtValue.CreateAllocatedTensorValue(_deviceAllocator!, info.ElementDataType, info.Shape);
        _copy!.Upload(host, dev, host.GetTensorMutableRawData().Length);
        _deviceHeads[host] = dev;
        return dev;
    }

    public void Dispose()
    {
        if (_cudaGraph) foreach (var set in _kvBuckets.Values) foreach (var v in set) v.Dispose();
        else foreach (var v in _kv) v.Dispose();
        foreach (var v in _deviceHeads.Values) v.Dispose();
        foreach (var (kv, _) in _prefixes.Values) foreach (var v in kv) v.Dispose();
        foreach (var s in _posSmall.Values) s.Dispose();
        foreach (var s in _embedsSmall.Values) s.Dispose();
        foreach (var s in _biasSmall.Values) s.Dispose();
        _posN?.Dispose(); _biasN?.Dispose();
        _embeds1.Dispose(); _embedsN?.Dispose(); _seqlens.Dispose(); _headIndex?.Dispose();
        _total.Dispose(); _logits.Dispose(); _hiddenOut?.Dispose(); _dLogits?.Dispose(); _dHidden?.Dispose();
        foreach (var ro in _graphRuns.Values) ro.Dispose();
        _binding.Dispose(); _runOptions.Dispose();
        _deviceAllocator?.Dispose();
        _session.Dispose();
        if (_copy is CudaDeviceCopy cudaCopy) foreach (var p in _rawDevice) cudaCopy.Free(p);   // after every view of it
    }
}

/// <summary>Where a GPU runner keeps its tensors and how it fills them.</summary>
internal sealed record DeviceContext(OrtMemoryInfo Memory, IDeviceCopy Copy);
