using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;

namespace Qwen3Tts.Onnx.Native;

/// <summary>
/// The Qwen3 decoder stack (talker or code predictor) on the CPU without ONNX Runtime: the same math as
/// tools/export/build_lm_onnx.py's graph (RMSNorm, fused QKV, per-head q/k RMSNorm, rotate-half RoPE, causal GQA over
/// a KV cache, fused gate/up SiLU MLP), with weight-only int8 matrices (<see cref="Q8Matrix"/>) and fp32 everything
/// else. One decode step is ~30 parallel regions on a <see cref="WorkerPool"/>; nothing allocates per step.
/// </summary>
internal sealed unsafe class NativeLm : IDecoderLm
{
    private sealed class Layer : IDisposable
    {
        public required float[] InNorm, QNorm, KNorm, PostNorm;
        public required Q8Matrix Qkv, O, GateUp, Down;
        public void Dispose() { Qkv.Dispose(); O.Dispose(); GateUp.Dispose(); Down.Dispose(); }
    }

    private readonly int _h, _nh, _nkv, _hd, _inter, _qDim, _kvDim, _vocab;
    private readonly float _eps, _scale;
    private readonly double _theta;
    private readonly Layer[] _layers;
    private readonly float[] _finalNorm;
    private readonly float* _headF32;          // talker: one fp32 head [H, V]
    private readonly Q8Matrix[] _headsQ8;       // code predictor: 15 int8 heads
    private readonly WorkerPool _pool;

    private byte* _kv;                          // [layer][k|v][kv head][capacity][head dim], fp16 (or fp32 with Q3_KV=f32)
    /// <summary>Q3_KV=f32 keeps the cache in fp32; the default fp16 halves the bytes attention streams per step.</summary>
    internal static readonly bool s_kvHalf = Environment.GetEnvironmentVariable("Q3_KV") != "f32";
    private readonly int _kvElem = s_kvHalf ? 2 : 4;
    private int _capacity;
    private float* _cos, _sin;                // [capacity][head dim / 2]
    private int _ropeCapacity;
    private float* _buf;                        // activations for up to _maxRows tokens
    private int _maxRows;
    private float* _res, _x, _qkv, _attn, _tmp, _gu, _act, _scores;
    private readonly float[] _logits, _hidden;
    private int _length;

    public int Length => _length;
    public int Layers => _layers.Length;
    public ReadOnlySpan<float> Logits => _logits;
    public ReadOnlySpan<float> Hidden => _hidden;
    public int HeadCount => _headsQ8.Length > 0 ? _headsQ8.Length : 1;
    public long WeightBytes { get; }
    /// <summary>Bytes read per single-token step (the selected head only).</summary>
    public long StepBytes { get; }

    public NativeLm(string path, WorkerPool pool)
    {
        _pool = pool;
        using var r = new BinaryReader(new BufferedStream(File.OpenRead(path), 1 << 20));
        if (new string(r.ReadChars(4)) != "Q3N1") throw new InvalidDataException($"{path} is not a native LM file");
        int version = r.ReadInt32();
        if (version != 2) throw new InvalidDataException($"{path}: unsupported version {version}");
        _h = r.ReadInt32(); int layers = r.ReadInt32(); _nh = r.ReadInt32(); _nkv = r.ReadInt32(); _hd = r.ReadInt32();
        _inter = r.ReadInt32(); int headCount = r.ReadInt32(); _vocab = r.ReadInt32(); int headKind = r.ReadInt32();
        _eps = r.ReadSingle(); _theta = r.ReadSingle();
        _qDim = _nh * _hd; _kvDim = _nkv * _hd; _scale = 1f / MathF.Sqrt(_hd);
        float[] Vec(int n) { var a = new float[n]; r.BaseStream.ReadExactly(MemoryMarshal.AsBytes(a.AsSpan())); return a; }
        _layers = new Layer[layers];
        long bytes = 0;
        for (int i = 0; i < layers; i++)
        {
            _layers[i] = new Layer
            {
                InNorm = Vec(_h), QNorm = Vec(_hd), KNorm = Vec(_hd), PostNorm = Vec(_h),
                Qkv = new Q8Matrix(r), O = new Q8Matrix(r), GateUp = new Q8Matrix(r), Down = new Q8Matrix(r),
            };
            var l = _layers[i];
            bytes += l.Qkv.Bytes + l.O.Bytes + l.GateUp.Bytes + l.Down.Bytes;
        }
        _finalNorm = Vec(_h);
        long head;
        if (headKind == 0)
        {
            _headsQ8 = [];
            long n = (long)_h * _vocab;
            _headF32 = (float*)NativeMemory.AlignedAlloc((nuint)(n * 4), 64);
            r.BaseStream.ReadExactly(new Span<byte>(_headF32, checked((int)(n * 4))));
            head = n * 4;
            bytes += head;
        }
        else
        {
            _headsQ8 = new Q8Matrix[headCount];
            for (int j = 0; j < headCount; j++) { _headsQ8[j] = new Q8Matrix(r); bytes += _headsQ8[j].Bytes; }
            head = _headsQ8[0].Bytes;
        }
        WeightBytes = bytes;
        StepBytes = _layers.Sum(l => l.Qkv.Bytes + l.O.Bytes + l.GateUp.Bytes + l.Down.Bytes) + head;
        _logits = new float[_vocab];
        _hidden = new float[_h];
        EnsureRows(2);
    }

    public void Reset() => _length = 0;
    public long Capacity => _capacity;
    public bool CanGrow => true;
    public void Fit(long capacity) { Reserve(capacity); _length = 0; }
    public void Grow(long capacity) => Reserve(capacity);

    /// <summary>Makes room for <paramref name="capacity"/> positions (keeps the cached ones).</summary>
    public void Reserve(long capacityLong)
    {
        int capacity = checked((int)capacityLong);
        if (capacity <= _capacity) return;
        long per = (long)_nkv * capacity * _hd;
        int e = _kvElem;
        var kv = (byte*)NativeMemory.AlignedAlloc((nuint)(_layers.Length * 2L * per * e), 64);
        if (_kv != null)
        {
            long oldPer = (long)_nkv * _capacity * _hd;
            for (int l = 0; l < _layers.Length * 2; l++)
                for (int h = 0; h < _nkv; h++)
                    Buffer.MemoryCopy(_kv + (l * oldPer + (long)h * _capacity * _hd) * e, kv + (l * per + (long)h * capacity * _hd) * e,
                                      per * e, (long)_length * _hd * e);
            NativeMemory.AlignedFree(_kv);
        }
        _kv = kv;
        _capacity = capacity;
        EnsureRope(capacity);
    }

    private void EnsureRope(int capacity)
    {
        if (capacity <= _ropeCapacity) return;
        int half = _hd / 2;
        if (_cos != null) { NativeMemory.AlignedFree(_cos); NativeMemory.AlignedFree(_sin); }
        _cos = (float*)NativeMemory.AlignedAlloc((nuint)((long)capacity * half * 4), 64);
        _sin = (float*)NativeMemory.AlignedAlloc((nuint)((long)capacity * half * 4), 64);
        // same as build_lm_onnx.rope_cache: inv = 1 / theta^(2i/d) and pos * inv in float64, then cast
        for (int i = 0; i < half; i++)
        {
            double inv = 1.0 / Math.Pow(_theta, 2.0 * i / _hd);
            for (int p = 0; p < capacity; p++)
            {
                double f = p * inv;
                _cos[(long)p * half + i] = (float)Math.Cos(f);
                _sin[(long)p * half + i] = (float)Math.Sin(f);
            }
        }
        _ropeCapacity = capacity;
    }

    private void EnsureRows(int rows)
    {
        if (rows <= _maxRows) return;
        if (_buf != null) NativeMemory.AlignedFree(_buf);
        long[] sizes = [(long)rows * _h, (long)rows * _h, (long)rows * (_qDim + 2 * _kvDim), (long)rows * _qDim,
                        (long)rows * _h, (long)rows * 2 * _inter, (long)rows * _inter, (long)_pool.Count * Math.Max(_nh / _nkv, 1) * Math.Max(_capacity, 64)];
        long total = sizes.Sum(s => (s + 15) & ~15L);
        _buf = (float*)NativeMemory.AlignedAlloc((nuint)(total * 4), 64);
        float* p = _buf;
        float* Next(long n) { var q = p; p += (n + 15) & ~15L; return q; }
        _res = Next(sizes[0]); _x = Next(sizes[1]); _qkv = Next(sizes[2]); _attn = Next(sizes[3]);
        _tmp = Next(sizes[4]); _gu = Next(sizes[5]); _act = Next(sizes[6]); _scores = Next(sizes[7]);
        _maxRows = rows;
        _scoreStride = (int)(sizes[7] / _pool.Count);
    }
    private int _scoreStride;

    /// <summary>Appends <paramref name="seq"/> tokens; afterwards Hidden/Logits hold the last token's results.</summary>
    /// <param name="headIndex">code predictor: which of the 15 heads produces the logits.</param>
    public void Run(ReadOnlySpan<float> embeds, int seq, int headIndex = -1)
    {
        if (_length + seq > _capacity) Reserve(Math.Max(_length + seq, _capacity * 2));
        if (_scoreStride < Math.Max(_nh / _nkv, 1) * _capacity) { _maxRows = 0; }
        EnsureRows(Math.Max(seq, 2));
        long pr = Stopwatch.GetTimestamp();
        embeds[..(seq * _h)].CopyTo(new Span<float>(_res, seq * _h));
        float* mlpOut = null;
        for (int i = 0; i < _layers.Length; i++)
        {
            var l = _layers[i];
            // residual += previous MLP output (SkipSimplifiedLayerNormalization), then RMSNorm
            for (int t = 0; t < seq; t++)
            {
                var res = Row(_res, t, _h);
                if (mlpOut != null) TensorPrimitives.Add(res, Row(mlpOut, t, _h), res);
                RmsNorm(res, l.InNorm, Row(_x, t, _h));
            }
            int qkvDim = _qDim + 2 * _kvDim;
            long p0 = Stopwatch.GetTimestamp();
            l.Qkv.Gemm(_x, seq, _qkv, _pool);
            long p1 = Stopwatch.GetTimestamp();
            Attention(i, l, seq, qkvDim);
            long p2 = Stopwatch.GetTimestamp();
            l.O.Gemm(_attn, seq, _tmp, _pool);
            long p3 = Stopwatch.GetTimestamp();
            Prof[0] += (p1 - p0) + (p3 - p2); Prof[1] += p2 - p1;
            for (int t = 0; t < seq; t++)
            {
                var res = Row(_res, t, _h);
                TensorPrimitives.Add(res, Row(_tmp, t, _h), res);
                RmsNorm(res, l.PostNorm, Row(_x, t, _h));
            }
            long p4 = Stopwatch.GetTimestamp();
            l.GateUp.Gemm(_x, seq, _gu, _pool);
            Prof[0] += Stopwatch.GetTimestamp() - p4;
            for (int t = 0; t < seq; t++)
            {
                var g = new Span<float>(_gu + (long)t * 2 * _inter, _inter);
                var u = new Span<float>(_gu + (long)t * 2 * _inter + _inter, _inter);
                var a = Row(_act, t, _inter);
                TensorPrimitives.Sigmoid(g, a);                 // SiLU(g) * u = g * sigmoid(g) * u
                TensorPrimitives.Multiply(a, g, a);
                TensorPrimitives.Multiply(a, u, a);
            }
            long p5 = Stopwatch.GetTimestamp();
            l.Down.Gemm(_act, seq, _tmp, _pool);
            Prof[0] += Stopwatch.GetTimestamp() - p5;
            mlpOut = _tmp;
        }
        var last = Row(_res, seq - 1, _h);
        TensorPrimitives.Add(last, Row(mlpOut, seq - 1, _h), last);
        RmsNorm(last, _finalNorm, _hidden);
        _length += seq;
        long ph = Stopwatch.GetTimestamp();
        fixed (float* hn = _hidden, lg = _logits)
        {
            if (_headsQ8.Length > 0)
            {
                if ((uint)headIndex >= (uint)_headsQ8.Length) throw new ArgumentOutOfRangeException(nameof(headIndex));
                _headsQ8[headIndex].Gemv(hn, lg, _pool);
            }
            else HeadF32(hn, lg);
        }
        Prof[2] += Stopwatch.GetTimestamp() - ph;
        Prof[3] += Stopwatch.GetTimestamp() - pr;
    }

    /// <summary>Timestamps per section (matmul, attention, head, whole Run), for native-bench.</summary>
    internal static readonly long[] Prof = new long[4];

    private static Span<float> Row(float* p, int t, int n) => new(p + (long)t * n, n);

    private void RmsNorm(ReadOnlySpan<float> x, ReadOnlySpan<float> w, Span<float> y)
    {
        float ms = TensorPrimitives.SumOfSquares(x) / x.Length;
        float inv = 1f / MathF.Sqrt(ms + _eps);
        TensorPrimitives.Multiply(x, inv, y);
        TensorPrimitives.Multiply(y, w, y);
    }

    private byte* K(int layer, int kvHead) => _kv + ((long)(layer * 2) * _nkv + kvHead) * _capacity * _hd * _kvElem;
    private byte* V(int layer, int kvHead) => _kv + ((long)(layer * 2 + 1) * _nkv + kvHead) * _capacity * _hd * _kvElem;

    /// <summary>Writes one cached row; fp16 values are clamped to the fp16 range first.</summary>
    private void StoreKv(byte* dst, Span<float> src)
    {
        if (_kvElem == 4) { src.CopyTo(new Span<float>(dst, src.Length)); return; }
        TensorPrimitives.Min(src, 65504f, src);
        TensorPrimitives.Max(src, -65504f, src);
        TensorPrimitives.ConvertToHalf(src, new Span<Half>(dst, src.Length));
    }

    /// <summary>Reads cached row <paramref name="j"/> as fp32 (reference path).</summary>
    private ReadOnlySpan<float> LoadKv(byte* head, int j, Span<float> tmp)
    {
        byte* p = head + (long)j * _hd * _kvElem;
        if (_kvElem == 4) return new ReadOnlySpan<float>(p, _hd);
        TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>(p, _hd), tmp);
        return tmp;
    }

    private void Attention(int layer, Layer l, int seq, int qkvDim)
    {
        int half = _hd / 2;
        // q/k RMSNorm per head, RoPE, append k/v to the cache
        for (int t = 0; t < seq; t++)
        {
            int pos = _length + t;
            float* row = _qkv + (long)t * qkvDim;
            float* c = _cos + (long)pos * half, s = _sin + (long)pos * half;
            for (int h = 0; h < _nh; h++) { var q = new Span<float>(row + h * _hd, _hd); RmsNorm(q, l.QNorm, q); Rope(q, c, s); }
            for (int h = 0; h < _nkv; h++)
            {
                var k = new Span<float>(row + _qDim + h * _hd, _hd);
                RmsNorm(k, l.KNorm, k);
                Rope(k, c, s);
                StoreKv(K(layer, h) + (long)pos * _hd * _kvElem, k);
                StoreKv(V(layer, h) + (long)pos * _hd * _kvElem, new Span<float>(row + _qDim + _kvDim + h * _hd, _hd));
            }
        }
        if (_nh == 2 * _nkv && _hd % 32 == 0 && Avx2.IsSupported && Fma.IsSupported && !s_slowAttention)
        {
            if (_kvElem == 2) AttentionPairs<KvF16>(layer, seq, qkvDim); else AttentionPairs<KvF32>(layer, seq, qkvDim);
            return;
        }
        int items = seq * _nh, group = _nh / _nkv;
        int parts = Math.Min(_pool.Count, items);
        void Work(int p)
        {
            if (p >= parts) return;
            var (s0, s1) = WorkerPool.Range(items, parts, p);
            var scores = new Span<float>(_scores + (long)p * _scoreStride, _scoreStride);
            Span<float> tmp = stackalloc float[_hd];
            for (int it = s0; it < s1; it++)
            {
                int t = it / _nh, h = it % _nh, kvh = h / group;
                int n = _length + t + 1;                                       // causal: positions 0..pos
                var q = new ReadOnlySpan<float>(_qkv + (long)t * qkvDim + h * _hd, _hd);
                byte* kc = K(layer, kvh), vc = V(layer, kvh);
                var sc = scores[..n];
                for (int j = 0; j < n; j++) sc[j] = TensorPrimitives.Dot(q, LoadKv(kc, j, tmp)) * _scale;
                float max = TensorPrimitives.Max(sc);
                TensorPrimitives.Subtract(sc, max, sc);
                TensorPrimitives.Exp(sc, sc);
                TensorPrimitives.Multiply(sc, 1f / TensorPrimitives.Sum(sc), sc);
                var o = new Span<float>(_attn + (long)t * _qDim + h * _hd, _hd);
                o.Clear();
                for (int j = 0; j < n; j++) TensorPrimitives.MultiplyAdd(LoadKv(vc, j, tmp), sc[j], o, o);
            }
        }
        if (parts == 1) Work(0); else _pool.Run(Work);
    }

    /// <summary>Q3_ATTN=slow selects the per-head TensorPrimitives attention (reference for the paired kernel).</summary>
    internal static bool s_slowAttention = Environment.GetEnvironmentVariable("Q3_ATTN") == "slow";

    /// <summary>
    /// Attention for two query heads per KV head (GQA group 2): one pass over the cached keys scores both heads
    /// (inline AVX2 dot products instead of one TensorPrimitives call per position), and both heads accumulate the
    /// values together in registers, 32 dimensions per pass. Work is split over (token, KV head) items.
    /// </summary>
    private void AttentionPairs<T>(int layer, int seq, int qkvDim) where T : struct, IKvLoad
    {
        int items = seq * _nkv, parts = Math.Min(_pool.Count, items), hd = _hd, cap = _capacity;
        float scale = _scale;
        void Work(int p)
        {
            if (p >= parts) return;
            var (s0, s1) = WorkerPool.Range(items, parts, p);
            float* sc0 = _scores + (long)p * _scoreStride, sc1 = sc0 + cap;
            for (int it = s0; it < s1; it++)
            {
                int t = it / _nkv, kvh = it % _nkv;
                int n = _length + t + 1;
                float* q0 = _qkv + (long)t * qkvDim + 2 * kvh * hd, q1 = q0 + hd;
                byte* kc = K(layer, kvh), vc = V(layer, kvh);
                for (int j = 0; j < n; j++)
                {
                    byte* k = kc + (long)j * hd * T.Elem;
                    Vector256<float> a0 = default, a1 = default, b0 = default, b1 = default;
                    for (int c = 0; c < hd; c += 16)
                    {
                        var k0 = T.Load(k + c * T.Elem); var k1 = T.Load(k + (c + 8) * T.Elem);
                        a0 = Fma.MultiplyAdd(k0, Avx.LoadVector256(q0 + c), a0); a1 = Fma.MultiplyAdd(k1, Avx.LoadVector256(q0 + c + 8), a1);
                        b0 = Fma.MultiplyAdd(k0, Avx.LoadVector256(q1 + c), b0); b1 = Fma.MultiplyAdd(k1, Avx.LoadVector256(q1 + c + 8), b1);
                    }
                    sc0[j] = Vector256.Sum(Avx.Add(a0, a1)) * scale;
                    sc1[j] = Vector256.Sum(Avx.Add(b0, b1)) * scale;
                }
                Softmax(new Span<float>(sc0, n));
                Softmax(new Span<float>(sc1, n));
                float* o0 = _attn + (long)t * _qDim + 2 * kvh * hd, o1 = o0 + hd;
                for (int c = 0; c < hd; c += 32)
                {
                    Vector256<float> x0 = default, x1 = default, x2 = default, x3 = default;
                    Vector256<float> y0 = default, y1 = default, y2 = default, y3 = default;
                    byte* v = vc + c * T.Elem;
                    for (int j = 0; j < n; j++, v += hd * T.Elem)
                    {
                        var p0 = Vector256.Create(sc0[j]); var p1 = Vector256.Create(sc1[j]);
                        var v0 = T.Load(v); var v1 = T.Load(v + 8 * T.Elem);
                        var v2 = T.Load(v + 16 * T.Elem); var v3 = T.Load(v + 24 * T.Elem);
                        x0 = Fma.MultiplyAdd(v0, p0, x0); x1 = Fma.MultiplyAdd(v1, p0, x1);
                        x2 = Fma.MultiplyAdd(v2, p0, x2); x3 = Fma.MultiplyAdd(v3, p0, x3);
                        y0 = Fma.MultiplyAdd(v0, p1, y0); y1 = Fma.MultiplyAdd(v1, p1, y1);
                        y2 = Fma.MultiplyAdd(v2, p1, y2); y3 = Fma.MultiplyAdd(v3, p1, y3);
                    }
                    Avx.Store(o0 + c, x0); Avx.Store(o0 + c + 8, x1); Avx.Store(o0 + c + 16, x2); Avx.Store(o0 + c + 24, x3);
                    Avx.Store(o1 + c, y0); Avx.Store(o1 + c + 8, y1); Avx.Store(o1 + c + 16, y2); Avx.Store(o1 + c + 24, y3);
                }
            }
        }
        if (parts == 1) Work(0); else _pool.Run(Work);
    }

    internal interface IKvLoad { static abstract int Elem { get; } static abstract Vector256<float> Load(byte* p); }

    internal struct KvF32 : IKvLoad
    {
        public static int Elem => 4;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Load(byte* p) => Avx.LoadVector256((float*)p);
    }

    /// <summary>fp16 to fp32 without F16C: the 15 magnitude bits shifted into a float and scaled by 2^112 (exact for
    /// normal and subnormal values), then the sign bit.</summary>
    internal struct KvF16 : IKvLoad
    {
        public static int Elem => 2;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Load(byte* p)
        {
            var h = Avx2.ConvertToVector256Int32((ushort*)p);
            var mag = Avx2.ShiftLeftLogical(Avx2.And(h, Vector256.Create(0x7fff)), 13).AsSingle();
            var sign = Avx2.ShiftLeftLogical(Avx2.And(h, Vector256.Create(0x8000)), 16).AsSingle();
            return Avx.Or(Avx.Multiply(mag, Vector256.Create(5.192296858534828e33f)), sign);
        }
    }

    private static void Softmax(Span<float> sc)
    {
        float max = TensorPrimitives.Max(sc);
        TensorPrimitives.Subtract(sc, max, sc);
        TensorPrimitives.Exp(sc, sc);
        TensorPrimitives.Multiply(sc, 1f / TensorPrimitives.Sum(sc), sc);
    }

    private void Rope(Span<float> x, float* cos, float* sin)
    {
        int half = _hd / 2;
        for (int i = 0; i < half; i++)
        {
            float x1 = x[i], x2 = x[i + half];
            x[i] = x1 * cos[i] - x2 * sin[i];
            x[i + half] = x2 * cos[i] + x1 * sin[i];
        }
    }

    private void HeadF32(float* x, float* y)
    {
        nint xp = (nint)x, yp = (nint)y, wp = (nint)_headF32;
        int groups = _vocab / 8, parts = Math.Min(_pool.Count, groups);
        _pool.Run(p =>
        {
            if (p >= parts) return;
            var (g0, g1) = WorkerPool.Range(groups, parts, p);
            int c0 = g0 * 8, n = (g1 - g0) * 8;
            float* xs = (float*)xp, w = (float*)wp;
            var acc = new Span<float>((float*)yp + c0, n);
            acc.Clear();
            for (int k = 0; k < _h; k++)
                TensorPrimitives.MultiplyAdd(new ReadOnlySpan<float>(w + (long)k * _vocab + c0, n), xs[k], acc, acc);
        });
    }

    public void Dispose()
    {
        foreach (var l in _layers) l.Dispose();
        foreach (var h in _headsQ8) h.Dispose();
        if (_headF32 != null) NativeMemory.AlignedFree(_headF32);
        if (_kv != null) NativeMemory.AlignedFree(_kv);
        if (_cos != null) { NativeMemory.AlignedFree(_cos); NativeMemory.AlignedFree(_sin); }
        if (_buf != null) NativeMemory.AlignedFree(_buf);
    }
}
