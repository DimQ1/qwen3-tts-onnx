using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Qwen3Tts.Onnx.Native;

/// <summary>
/// Weight-only int8 matrix for y = x · W, W [K, N] (tools/export/export_native.py): tiles of 32 rows × 32 columns,
/// [N/32 column groups][K/32 row blocks], each 1024 int8 followed by the fp16 column scales of its 32 / Block row
/// blocks (Block 32: one set of 32 scales, 1088 bytes; Block 16: two sets, 1152 bytes). Activations stay fp32: the
/// int8 weights are widened (vpmovsxbd + cvtdq2ps) and FMA'd with a broadcast activation, so the result equals
/// x · dequant(W) up to float summation order. At M = 1 the kernel is bound by memory bandwidth; each thread streams
/// the tiles of its own column groups front to back, with a software prefetch a few tiles ahead.
/// Bits 6 (block field | 6 &lt;&lt; 8): the 32×32 weights are stored as q + 31 in 6 bits, 24 bytes per row instead of 32:
/// a 512-byte plane of nibbles (byte j = column j | column j + 16 &lt;&lt; 4) and a 256-byte plane of the top 2 bits
/// (byte j of qword k = column 8k + j at bits 2k), then the scales. A tile is unpacked to int8 in L1 and runs the
/// int8 loop, so results equal an int8 matrix holding the same 6-bit levels.
/// </summary>
internal sealed unsafe class Q8Matrix : IDisposable
{
    public int K { get; }
    public int N { get; }
    /// <summary>Input rows per scale: 16 or 32.</summary>
    public int Block { get; }
    public int Tile { get; }
    /// <summary>Weight bits: 8 (int8) or 6 (packed, see the class remarks).</summary>
    public int Bits { get; }
    private readonly int _wBytes;
    private readonly byte* _data;
    public long Bytes => (long)(K / 32) * (N / 32) * Tile;

    /// <summary>
    /// Row-pair layout (header flag 1 &lt;&lt; 16, export_native.py --layout pairs): each tile's bytes are ordered
    /// [16 row pairs][32 columns][2 rows], so 16 bytes sign-extended to int16 (vpmovsxbw) hold 8 columns × 2 rows and one
    /// vpmaddwd with a broadcast pair of int16 activations gives 8 column partial sums. Activations are quantized to
    /// int16 per 32-row block (scale max|x| / 32767, rounding error ≤ 1.5e-5 of the block's largest value, well below the
    /// int8 weight error), and each block's int32 sums are scaled once. 2 µops per 8 weights instead of 3 (widen to
    /// fp32 + FMA): less work per byte, so the 6-bit kernel stops being compute-bound and both use less power.
    /// </summary>
    public bool Pairs { get; }

    /// <summary>
    /// Row-quad layout (header flag 1 &lt;&lt; 17, export_native.py --layout quads; 6 or 4 bits): each unpacked tile is
    /// [8 row quads][32 columns][4 rows] of unsigned levels u = q + qmax. Activations are rounded to int8 per 32-row
    /// block, and vpmaddubsw (u8 × s8, pairs of rows into int16) plus vpmaddwd with ones (both pairs into int32) gives 8
    /// column sums of 4 rows per 32-byte vector. Two vpmaddubsw results are added in int16 first (6-bit: 2 · 62 · 127 · 2
    /// &lt; 32767), so 64 multiply-adds cost 5 µops instead of 12 in the int16 kernel. The offset is removed per block:
    /// Σ u·x = Σ q·x + qmax · Σ x.
    /// </summary>
    public bool Quads { get; }
    private readonly int _off;

    /// <summary>Use the int8-activation kernel for Quads matrices (Q3_ACT8=0 falls back to unpack + fp32 per row).</summary>
    internal static bool Act8 = Environment.GetEnvironmentVariable("Q3_ACT8") != "0";

    public Q8Matrix(BinaryReader r)
    {
        K = r.ReadInt32(); N = r.ReadInt32();
        int bb = r.ReadInt32();
        Block = bb & 0xFF;
        Pairs = (bb >> 16 & 1) != 0;
        Quads = (bb >> 17 & 1) != 0;
        bb &= 0xFFFF;
        Bits = bb >> 8 is 0 ? 8 : bb >> 8;
        if (K % 32 != 0 || N % 32 != 0) throw new InvalidDataException($"Q8 matrix {K}x{N} is not a multiple of 32");
        if (Block is not (16 or 32)) throw new InvalidDataException($"Q8 block {Block} is not supported");
        if (Bits is not (8 or 6 or 5 or 4)) throw new InvalidDataException($"{Bits}-bit weights are not supported");
        if (Bits is 4 or 5 && !Quads) throw new InvalidDataException($"{Bits}-bit weights need the quad layout");
        if (Quads && (Bits == 8 || Pairs)) throw new InvalidDataException("the quad layout is for packed 6- or 4-bit weights");
        _off = (1 << (Bits - 1)) - 1;
        _wBytes = Bits switch { 8 => 1024, 6 => 768, 5 => 640, _ => 512 };
        Tile = _wBytes + 64 * (32 / Block);
        _data = (byte*)NativeMemory.AlignedAlloc((nuint)Bytes, 64);
        r.BaseStream.ReadExactly(new Span<byte>(_data, checked((int)Bytes)));
    }

    public static bool Supported => Avx2.IsSupported && Fma.IsSupported;

    /// <summary>Software prefetch distance in tiles for the M = 1 kernel (0 = hardware prefetch only; 8 measured best on an i7-10750H, +5-10%).</summary>
    internal static int PrefetchTiles = int.TryParse(Environment.GetEnvironmentVariable("Q3_PREFETCH"), out var v) ? v : 8;

    /// <summary>y[N] = x[K] · W (M = 1), parallel over column groups.</summary>
    public void Gemv(float* x, float* y, WorkerPool pool)
    {
        int groups = N / 32, parts = Math.Min(pool.Count, groups);
        if (Quads && Act8)
        {
            QuantizeX8(x, K, out var xq, out var sx, out var xs);
            if (parts <= 1) { GemvQuads(xq, sx, xs, y, 0, groups); return; }
            nint qp = (nint)xq, sp = (nint)sx, sp2 = (nint)xs, op = (nint)y;
            pool.Run(p =>
            {
                if (p >= parts) return;
                var (s, e) = WorkerPool.Range(groups, parts, p);
                GemvQuads((sbyte*)qp, (float*)sp, (int*)sp2, (float*)op, s, e);
            });
            return;
        }
        if (Pairs)
        {
            QuantizeX(x, K, out var xq, out var sx);
            if (parts <= 1) { GemvPairs(xq, sx, y, 0, groups); return; }
            nint qp = (nint)xq, sp = (nint)sx, op = (nint)y;
            pool.Run(p =>
            {
                if (p >= parts) return;
                var (s, e) = WorkerPool.Range(groups, parts, p);
                GemvPairs((short*)qp, (float*)sp, (float*)op, s, e);
            });
            return;
        }
        if (parts <= 1) { GemvGroups(x, y, 0, groups); return; }
        nint xp = (nint)x, yp = (nint)y;
        pool.Run(p =>
        {
            if (p >= parts) return;
            var (s, e) = WorkerPool.Range(groups, parts, p);
            GemvGroups((float*)xp, (float*)yp, s, e);
        });
    }

    [ThreadStatic] private static short* t_xq;
    [ThreadStatic] private static float* t_sx;
    private const int MaxK = 16384;

    /// <summary>x[K] fp32 → int16 per 32-element block (q = round(x · 32767 / max|x_b|)) and the block scales.</summary>
    private static void QuantizeX(float* x, int k, out short* xq, out float* sx)
    {
        if (k > MaxK) throw new ArgumentOutOfRangeException(nameof(k));
        if (t_xq == null)
        {
            t_xq = (short*)NativeMemory.AlignedAlloc(MaxK * 2, 64);
            t_sx = (float*)NativeMemory.AlignedAlloc(MaxK / 32 * 4, 64);
        }
        xq = t_xq; sx = t_sx;
        var absMask = Vector256.Create(0x7FFFFFFF).AsSingle();
        for (int b = 0; b < k / 32; b++)
        {
            float* xb = x + b * 32;
            var v0 = Avx.LoadVector256(xb); var v1 = Avx.LoadVector256(xb + 8);
            var v2 = Avx.LoadVector256(xb + 16); var v3 = Avx.LoadVector256(xb + 24);
            var m = Avx.Max(Avx.Max(Avx.And(v0, absMask), Avx.And(v1, absMask)), Avx.Max(Avx.And(v2, absMask), Avx.And(v3, absMask)));
            var m4 = Sse.Max(m.GetLower(), m.GetUpper());
            m4 = Sse.Max(m4, Sse.Shuffle(m4, m4, 0b_01_00_11_10));
            m4 = Sse.Max(m4, Sse.Shuffle(m4, m4, 0b_10_11_00_01));
            float max = m4.ToScalar();
            sx[b] = max / 32767f;
            var inv = Vector256.Create(max > 0 ? 32767f / max : 0f);
            var i0 = Avx.ConvertToVector256Int32(Avx.Multiply(v0, inv)); var i1 = Avx.ConvertToVector256Int32(Avx.Multiply(v1, inv));
            var i2 = Avx.ConvertToVector256Int32(Avx.Multiply(v2, inv)); var i3 = Avx.ConvertToVector256Int32(Avx.Multiply(v3, inv));
            // packs work per 128-bit lane: [i0 lo, i1 lo, i0 hi, i1 hi] -> restore element order with vpermq
            var p01 = Avx2.Permute4x64(Avx2.PackSignedSaturate(i0, i1).AsInt64(), 0b_11_01_10_00).AsInt16();
            var p23 = Avx2.Permute4x64(Avx2.PackSignedSaturate(i2, i3).AsInt64(), 0b_11_01_10_00).AsInt16();
            Avx.Store(xq + b * 32, p01); Avx.Store(xq + b * 32 + 16, p23);
        }
    }

    [ThreadStatic] private static sbyte* t_x8;
    [ThreadStatic] private static float* t_s8;
    [ThreadStatic] private static int* t_sum8;

    /// <summary>x[K] fp32 → int8 per 32-element block (q = round(x · 127 / max|x_b|)), block scales, and the sums of
    /// each 16-element half of the levels (for the unsigned-weight offset).</summary>
    private static void QuantizeX8(float* x, int k, out sbyte* xq, out float* sx, out int* xs)
    {
        if (k > MaxK) throw new ArgumentOutOfRangeException(nameof(k));
        if (t_x8 == null)
        {
            t_x8 = (sbyte*)NativeMemory.AlignedAlloc(MaxK, 64);
            t_s8 = (float*)NativeMemory.AlignedAlloc(MaxK / 32 * 4, 64);
            t_sum8 = (int*)NativeMemory.AlignedAlloc(MaxK / 16 * 4, 64);
        }
        xq = t_x8; sx = t_s8; xs = t_sum8;
        var absMask = Vector256.Create(0x7FFFFFFF).AsSingle();
        for (int b = 0; b < k / 32; b++)
        {
            float* xb = x + b * 32;
            var v0 = Avx.LoadVector256(xb); var v1 = Avx.LoadVector256(xb + 8);
            var v2 = Avx.LoadVector256(xb + 16); var v3 = Avx.LoadVector256(xb + 24);
            var m = Avx.Max(Avx.Max(Avx.And(v0, absMask), Avx.And(v1, absMask)), Avx.Max(Avx.And(v2, absMask), Avx.And(v3, absMask)));
            var m4 = Sse.Max(m.GetLower(), m.GetUpper());
            m4 = Sse.Max(m4, Sse.Shuffle(m4, m4, 0b_01_00_11_10));
            m4 = Sse.Max(m4, Sse.Shuffle(m4, m4, 0b_10_11_00_01));
            float max = m4.ToScalar();
            sx[b] = max / 127f;
            var inv = Vector256.Create(max > 0 ? 127f / max : 0f);
            var i0 = Avx.ConvertToVector256Int32(Avx.Multiply(v0, inv)); var i1 = Avx.ConvertToVector256Int32(Avx.Multiply(v1, inv));
            var i2 = Avx.ConvertToVector256Int32(Avx.Multiply(v2, inv)); var i3 = Avx.ConvertToVector256Int32(Avx.Multiply(v3, inv));
            // sums of the two 16-element halves
            var h0 = Avx2.Add(i0, i1); var h1 = Avx2.Add(i2, i3);
            xs[2 * b] = HorizontalSum(h0); xs[2 * b + 1] = HorizontalSum(h1);
            // int32 -> int16 -> int8, restoring element order after the per-lane packs
            var p01 = Avx2.PackSignedSaturate(i0, i1);                 // [i0 lo, i1 lo, i0 hi, i1 hi]
            var p23 = Avx2.PackSignedSaturate(i2, i3);
            var b8 = Avx2.PackSignedSaturate(p01, p23);                // per lane: [i0 lo, i1 lo, i2 lo, i3 lo | i0 hi, ...]
            var ord = Avx2.PermuteVar8x32(b8.AsInt32(), Vector256.Create(0, 4, 1, 5, 2, 6, 3, 7)).AsSByte();
            Avx.Store(xq + b * 32, ord);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int HorizontalSum(Vector256<int> v)
    {
        var s = Sse2.Add(v.GetLower(), v.GetUpper());
        s = Sse2.Add(s, Sse2.Shuffle(s, 0b_01_00_11_10));
        s = Sse2.Add(s, Sse2.Shuffle(s, 0b_10_11_00_01));
        return s.ToScalar();
    }

    /// <summary>M = 1 kernel of the row-quad layout (see <see cref="Quads"/>): unpacks in registers.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void GemvQuads(sbyte* xq, float* sx, int* xs, float* y, int g0, int g1)
    {
        switch (Bits)
        {
            case 6: GemvQuadsBits(6, xq, sx, xs, y, g0, g1); break;
            case 5: GemvQuadsBits(5, xq, sx, xs, y, g0, g1); break;
            default: GemvQuadsBits(4, xq, sx, xs, y, g0, g1); break;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private void GemvQuadsBits(int bits, sbyte* xq, float* sx, int* xs, float* y, int g0, int g1)
    {
        int kb = K / 32, tile = Tile, block = Block, sets = 32 / block, pf = PrefetchTiles * tile, wBytes = _wBytes, pps = block / 8;
        var ones = Vector256.Create((short)1);
        for (int g = g0; g < g1; g++)
        {
            byte* t = _data + (long)g * kb * tile;
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
            for (int b = 0; b < kb; b++, t += tile)
            {
                if (pf > 0)
                    for (int c = 0; c < tile; c += 64) Sse.Prefetch0(t + pf + c);
                ushort* sc = (ushort*)(t + wBytes);
                int* xp = (int*)(xq + b * 32);
                var sxv = Vector256.Create(sx[b]);
                for (int s = 0; s < sets; s++, sc += 32)
                {
                    Vector256<int> c0 = default, c1 = default, c2 = default, c3 = default;
                    for (int P = s * pps; P < (s + 1) * pps; P++)
                    {
                        var x0 = Vector256.Create(xp[2 * P]).AsSByte();              // rows 8P..8P+3 in every 32-bit lane
                        var x1 = Vector256.Create(xp[2 * P + 1]).AsSByte();          // rows 8P+4..8P+7
                        QuadVecs(t, bits, P, 0, out var v0, out var w0); c0 = Mac(c0, v0, w0, x0, x1, ones);
                        QuadVecs(t, bits, P, 1, out var v1, out var w1); c1 = Mac(c1, v1, w1, x0, x1, ones);
                        QuadVecs(t, bits, P, 2, out var v2, out var w2); c2 = Mac(c2, v2, w2, x0, x1, ones);
                        QuadVecs(t, bits, P, 3, out var v3, out var w3); c3 = Mac(c3, v3, w3, x0, x1, ones);
                    }
                    int sum = block == 32 ? xs[2 * b] + xs[2 * b + 1] : xs[2 * b + s];
                    var corr = Vector256.Create(_off * sum);
                    a0 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.Subtract(c0, corr)), Avx.Multiply(HalfToSingle(sc), sxv), a0);
                    a1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.Subtract(c1, corr)), Avx.Multiply(HalfToSingle(sc + 8), sxv), a1);
                    a2 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.Subtract(c2, corr)), Avx.Multiply(HalfToSingle(sc + 16), sxv), a2);
                    a3 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.Subtract(c3, corr)), Avx.Multiply(HalfToSingle(sc + 24), sxv), a3);
                }
            }
            float* yg = y + g * 32;
            Avx.Store(yg, a0); Avx.Store(yg + 8, a1); Avx.Store(yg + 16, a2); Avx.Store(yg + 24, a3);
        }
    }
    /// <summary>Quad tile (unsigned levels, [8][32 cols][4 rows]) → row-major int8 q = u − off, for the fp32 kernels.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Unquad(byte* src, sbyte* dst)
    {
        // per 128-bit lane (4 columns x 4 rows): gather row r of the 4 columns into bytes 4r..4r+3
        var shuf = Vector256.Create((byte)0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
                                    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        var off = Vector256.Create((sbyte)_off);
        for (int p = 0; p < 8; p++)
            for (int j = 0; j < 4; j++)                                         // columns 8j..8j+7
            {
                var v = Avx2.Subtract(Avx2.Shuffle(Avx.LoadVector256(src + p * 128 + j * 32), shuf).AsSByte(), off);
                // lane 0: rows 0..3 of columns 8j..8j+3 (4 bytes per row), lane 1: columns 8j+4..8j+7
                var i = v.AsInt32();
                for (int r = 0; r < 4; r++)
                {
                    int* d = (int*)(dst + (4 * p + r) * 32 + 8 * j);
                    d[0] = i.GetElement(r);
                    d[1] = i.GetElement(4 + r);
                }
            }
    }

    /// <summary>M = 1 kernel of the row-pair layout (see <see cref="Pairs"/>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void GemvPairs(short* xq, float* sx, float* y, int g0, int g1)
    {
        int kb = K / 32, tile = Tile, block = Block, sets = 32 / block, pf = PrefetchTiles * tile, wBytes = _wBytes, pairs = block / 2;
        bool six = Bits == 6;
        sbyte* ub = stackalloc sbyte[1024 + 32];
        ub = (sbyte*)(((nint)ub + 31) & ~(nint)31);
        for (int g = g0; g < g1; g++)
        {
            byte* t = _data + (long)g * kb * tile;
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
            for (int b = 0; b < kb; b++, t += tile)
            {
                if (pf > 0)
                    for (int c = 0; c < tile; c += 64) Sse.Prefetch0(t + pf + c);
                sbyte* w = (sbyte*)t;
                if (six) { Unpack6(t, ub); w = ub; }
                ushort* sc = (ushort*)(t + wBytes);
                int* xp = (int*)(xq + b * 32);
                var sxv = Vector256.Create(sx[b]);
                for (int s = 0; s < sets; s++, sc += 32)
                {
                    Vector256<int> c0 = default, c1 = default, c2 = default, c3 = default;
                    for (int p = 0; p < pairs; p++, w += 64, xp++)
                    {
                        var xv = Vector256.Create(*xp).AsInt16();                  // (x[2p], x[2p+1]) in every 32-bit lane
                        c0 = Avx2.Add(c0, Avx2.MultiplyAddAdjacent(Avx2.ConvertToVector256Int16(w), xv));
                        c1 = Avx2.Add(c1, Avx2.MultiplyAddAdjacent(Avx2.ConvertToVector256Int16(w + 16), xv));
                        c2 = Avx2.Add(c2, Avx2.MultiplyAddAdjacent(Avx2.ConvertToVector256Int16(w + 32), xv));
                        c3 = Avx2.Add(c3, Avx2.MultiplyAddAdjacent(Avx2.ConvertToVector256Int16(w + 48), xv));
                    }
                    a0 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(c0), Avx.Multiply(HalfToSingle(sc), sxv), a0);
                    a1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(c1), Avx.Multiply(HalfToSingle(sc + 8), sxv), a1);
                    a2 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(c2), Avx.Multiply(HalfToSingle(sc + 16), sxv), a2);
                    a3 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(c3), Avx.Multiply(HalfToSingle(sc + 24), sxv), a3);
                }
            }
            float* yg = y + g * 32;
            Avx.Store(yg, a0); Avx.Store(yg + 8, a1); Avx.Store(yg + 16, a2); Avx.Store(yg + 24, a3);
        }
    }

    /// <summary>Row-pair tile (1024 int8) → row-major int8 [32 rows][32 columns], for the M &gt; 1 kernel.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Unpair(sbyte* src, sbyte* dst)
    {
        // per 128-bit lane: even bytes (row 2p) to the low 8, odd bytes (row 2p+1) to the high 8
        var shuf = Vector256.Create((byte)0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
                                    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
        for (int p = 0; p < 16; p++)
            for (int h = 0; h < 2; h++)
            {
                var v = Avx.LoadVector256((byte*)src + p * 64 + h * 32);        // columns 16h..16h+15, both rows
                var s = Avx2.Permute4x64(Avx2.Shuffle(v, shuf).AsInt64(), 0b_11_01_10_00).AsByte();
                Sse2.Store((byte*)dst + (2 * p) * 32 + h * 16, s.GetLower());
                Sse2.Store((byte*)dst + (2 * p + 1) * 32 + h * 16, s.GetUpper());
            }
    }

    /// <summary>y[M, N] = x[M, K] · W, parallel over column groups; each tile is widened once for all M rows.</summary>
    /// <remarks>GemmGroups takes x packed as [K/32][M][32].</remarks>
    public void Gemm(float* x, int m, float* y, WorkerPool pool)
    {
        if (m == 1) { Gemv(x, y, pool); return; }
        int groups = N / 32, parts = Math.Min(pool.Count, groups), kb = K / 32;
        // x rows are K floats apart (4 KB at K = 1024): every row would land in the same L1 sets. Pack x as
        // [K/32][M][32] so the rows a tile meets are contiguous.
        float* packed = (float*)NativeMemory.AlignedAlloc((nuint)((long)m * K * 4), 64);
        for (int b = 0; b < kb; b++)
            for (int i = 0; i < m; i++)
                Buffer.MemoryCopy(x + (long)i * K + b * 32, packed + ((long)b * m + i) * 32, 128, 128);
        nint xp = (nint)packed, yp = (nint)y;
        try
        {
            pool.Run(p =>
            {
                if (p >= parts) return;
                var (s, e) = WorkerPool.Range(groups, parts, p);
                GemmGroups((float*)xp, m, (float*)yp, s, e);
            });
        }
        finally { NativeMemory.AlignedFree(packed); }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void GemvGroups(float* x, float* y, int g0, int g1)
    {
        int kb = K / 32, tile = Tile, block = Block, sets = 32 / block, pf = PrefetchTiles * tile, wBytes = _wBytes;
        bool six = Bits == 6;
        sbyte* ub = stackalloc sbyte[2048 + 32];
        ub = (sbyte*)(((nint)ub + 31) & ~(nint)31);
        for (int g = g0; g < g1; g++)
        {
            byte* t = _data + (long)g * kb * tile;
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
            for (int b = 0; b < kb; b++, t += tile)
            {
                if (pf > 0)
                    for (int c = 0; c < tile; c += 64) Sse.Prefetch0(t + pf + c);
                float* xb = x + b * 32;
                sbyte* w = (sbyte*)t;
                if (Quads)
                {
                    UnpackU(t, (byte*)ub);
                    Unquad((byte*)ub, ub + 1024); w = ub + 1024;
                }
                else if (six) { Unpack6(t, ub); w = ub; }
                ushort* sc = (ushort*)(t + wBytes);
                for (int s = 0; s < sets; s++, sc += 32)
                {
                    Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default;
                    for (int r = 0; r < block; r++, w += 32)
                    {
                        var xv = Vector256.Create(xb[s * block + r]);
                        b0 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(w)), xv, b0);
                        b1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(w + 8)), xv, b1);
                        b2 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(w + 16)), xv, b2);
                        b3 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(w + 24)), xv, b3);
                    }
                    a0 = Fma.MultiplyAdd(b0, HalfToSingle(sc), a0);
                    a1 = Fma.MultiplyAdd(b1, HalfToSingle(sc + 8), a1);
                    a2 = Fma.MultiplyAdd(b2, HalfToSingle(sc + 16), a2);
                    a3 = Fma.MultiplyAdd(b3, HalfToSingle(sc + 24), a3);
                }
            }
            float* yg = y + g * 32;
            Avx.Store(yg, a0); Avx.Store(yg + 8, a1); Avx.Store(yg + 16, a2); Avx.Store(yg + 24, a3);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void GemmGroups(float* x, int m, float* y, int g0, int g1)
    {
        int kb = K / 32, tile = Tile, block = Block, wBytes = _wBytes;
        bool six = Bits == 6;
        float* buf = stackalloc float[32 * 32 + 8];
        buf = (float*)(((nint)buf + 31) & ~(nint)31);
        sbyte* ub = stackalloc sbyte[2048 + 32];
        ub = (sbyte*)(((nint)ub + 31) & ~(nint)31);
        bool pairs = Pairs;
        for (int g = g0; g < g1; g++)
        {
            for (int i = 0; i < m; i++) new Span<float>(y + (long)i * N + g * 32, 32).Clear();
            byte* t = _data + (long)g * kb * tile;
            for (int b = 0; b < kb; b++, t += tile)
            {
                // widen + scale the tile once, then run every row against it from L1
                sbyte* w = (sbyte*)t;
                if (Quads)
                {
                    UnpackU(t, (byte*)ub);
                    Unquad((byte*)ub, ub + 1024); w = ub + 1024;
                }
                else if (six) { Unpack6(t, ub); w = ub; }
                if (pairs) { Unpair(w, ub + 1024); w = ub + 1024; }
                for (int r = 0; r < 32; r++, w += 32)
                {
                    ushort* sc = (ushort*)(t + wBytes) + (r / block) * 32;
                    float* d = buf + r * 32;
                    Avx.Store(d, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(w)), HalfToSingle(sc)));
                    Avx.Store(d + 8, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(w + 8)), HalfToSingle(sc + 8)));
                    Avx.Store(d + 16, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(w + 16)), HalfToSingle(sc + 16)));
                    Avx.Store(d + 24, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(w + 24)), HalfToSingle(sc + 24)));
                }
                int i = 0;
                // two rows at a time: 8 independent FMA chains instead of 4 (latency 4 cycles would cap one row)
                for (; i + 1 < m; i += 2)
                {
                    float* xr = x + ((long)b * m + i) * 32, xs = xr + 32;
                    float* yr = y + (long)i * N + g * 32, ys = yr + N;
                    Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default;
                    Vector256<float> e0 = default, e1 = default, e2 = default, e3 = default;
                    for (int r = 0; r < 32; r++)
                    {
                        var xv = Vector256.Create(xr[r]);
                        var xw = Vector256.Create(xs[r]);
                        float* d = buf + r * 32;
                        var w0 = Avx.LoadAlignedVector256(d); var w1 = Avx.LoadAlignedVector256(d + 8);
                        var w2 = Avx.LoadAlignedVector256(d + 16); var w3 = Avx.LoadAlignedVector256(d + 24);
                        c0 = Fma.MultiplyAdd(w0, xv, c0); e0 = Fma.MultiplyAdd(w0, xw, e0);
                        c1 = Fma.MultiplyAdd(w1, xv, c1); e1 = Fma.MultiplyAdd(w1, xw, e1);
                        c2 = Fma.MultiplyAdd(w2, xv, c2); e2 = Fma.MultiplyAdd(w2, xw, e2);
                        c3 = Fma.MultiplyAdd(w3, xv, c3); e3 = Fma.MultiplyAdd(w3, xw, e3);
                    }
                    Avx.Store(yr, Avx.Add(Avx.LoadVector256(yr), c0));
                    Avx.Store(yr + 8, Avx.Add(Avx.LoadVector256(yr + 8), c1));
                    Avx.Store(yr + 16, Avx.Add(Avx.LoadVector256(yr + 16), c2));
                    Avx.Store(yr + 24, Avx.Add(Avx.LoadVector256(yr + 24), c3));
                    Avx.Store(ys, Avx.Add(Avx.LoadVector256(ys), e0));
                    Avx.Store(ys + 8, Avx.Add(Avx.LoadVector256(ys + 8), e1));
                    Avx.Store(ys + 16, Avx.Add(Avx.LoadVector256(ys + 16), e2));
                    Avx.Store(ys + 24, Avx.Add(Avx.LoadVector256(ys + 24), e3));
                }
                for (; i < m; i++)
                {
                    float* xr = x + ((long)b * m + i) * 32;
                    float* yr = y + (long)i * N + g * 32;
                    Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default;
                    for (int r = 0; r < 32; r++)
                    {
                        var xv = Vector256.Create(xr[r]);
                        float* d = buf + r * 32;
                        c0 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(d), xv, c0);
                        c1 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(d + 8), xv, c1);
                        c2 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(d + 16), xv, c2);
                        c3 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(d + 24), xv, c3);
                    }
                    Avx.Store(yr, Avx.Add(Avx.LoadVector256(yr), c0));
                    Avx.Store(yr + 8, Avx.Add(Avx.LoadVector256(yr + 8), c1));
                    Avx.Store(yr + 16, Avx.Add(Avx.LoadVector256(yr + 16), c2));
                    Avx.Store(yr + 24, Avx.Add(Avx.LoadVector256(yr + 24), c3));
                }
            }
        }
    }

    /// <summary>Unpacks a 6-bit tile (32 rows × 32 columns) to int8 q = u − 31, row-major, 32-byte aligned.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Unpack6(byte* t, sbyte* dst)
    {
        var m0f = Vector256.Create((byte)0x0F);
        var m03 = Vector256.Create((byte)0x03);
        var shifts = Vector256.Create(0UL, 2UL, 4UL, 6UL);
        var off = Vector256.Create((sbyte)31);
        byte* hi = t + 512;
        for (int r = 0; r < 32; r++)
        {
            var v = Avx2.BroadcastVector128ToVector256(t + r * 16);                    // lane 0: low nibbles, lane 1: high
            var lo = Avx2.And(v, m0f);
            var hn = Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), m0f);
            var n = Avx2.Blend(lo.AsInt32(), hn.AsInt32(), 0xF0).AsByte();
            var h = Avx2.ShiftRightLogicalVariable(Vector256.Create(*(ulong*)(hi + r * 8)), shifts);   // qword k: columns 8k..8k+7
            var hb = Avx2.ShiftLeftLogical(Avx2.And(h.AsByte(), m03).AsUInt16(), 4).AsByte();
            Avx.Store(dst + r * 32, Avx2.Subtract(Avx2.Or(n, hb).AsSByte(), off));
        }
    }

    /// <summary>
    /// Unsigned levels of quad-layout vectors 8P + j (v0) and 8P + 4 + j (v1) of a packed tile (see export_native.py
    /// pack_quads): one 32-byte nibble chunk holds both, the 6-bit planes hold bits 4-5 of four vectors per chunk at
    /// bits 2j, the 5-bit plane bit 4 of eight vectors at bit 4i + j. With constant P and j everything folds to
    /// immediate shifts.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void QuadVecs(byte* t, int bits, int P, int j, out Vector256<byte> v0, out Vector256<byte> v1)
    {
        var m0f = Vector256.Create((byte)0x0F);
        var c = Avx.LoadVector256(t + (4 * P + j) * 32);
        v0 = Avx2.And(c, m0f);
        v1 = Avx2.And(Avx2.ShiftRightLogical(c.AsUInt16(), 4).AsByte(), m0f);
        if (bits == 6)
        {
            var m30 = Vector256.Create((byte)0x30);
            var h0 = Avx.LoadVector256(t + 512 + 2 * P * 32).AsUInt16();
            var h1 = Avx.LoadVector256(t + 512 + (2 * P + 1) * 32).AsUInt16();
            Vector256<ushort> s0, s1;
            switch (j)
            {
                case 0: s0 = Avx2.ShiftLeftLogical(h0, 4); s1 = Avx2.ShiftLeftLogical(h1, 4); break;
                case 1: s0 = Avx2.ShiftLeftLogical(h0, 2); s1 = Avx2.ShiftLeftLogical(h1, 2); break;
                case 2: s0 = h0; s1 = h1; break;
                default: s0 = Avx2.ShiftRightLogical(h0, 2); s1 = Avx2.ShiftRightLogical(h1, 2); break;
            }
            v0 = Avx2.Or(v0, Avx2.And(s0.AsByte(), m30));
            v1 = Avx2.Or(v1, Avx2.And(s1.AsByte(), m30));
        }
        else if (bits == 5)
        {
            var m10 = Vector256.Create((byte)0x10);
            var h = Avx.LoadVector256(t + 512 + P * 32).AsUInt16();
            Vector256<ushort> s0, s1;
            switch (j)
            {
                case 0: s0 = Avx2.ShiftLeftLogical(h, 4); s1 = h; break;
                case 1: s0 = Avx2.ShiftLeftLogical(h, 3); s1 = Avx2.ShiftRightLogical(h, 1); break;
                case 2: s0 = Avx2.ShiftLeftLogical(h, 2); s1 = Avx2.ShiftRightLogical(h, 2); break;
                default: s0 = Avx2.ShiftLeftLogical(h, 1); s1 = Avx2.ShiftRightLogical(h, 3); break;
            }
            v0 = Avx2.Or(v0, Avx2.And(s0.AsByte(), m10));
            v1 = Avx2.Or(v1, Avx2.And(s1.AsByte(), m10));
        }
    }

    /// <summary>Unpacks a quad-layout tile to its unsigned levels, 32 vectors [8 quads][32 cols][4 rows].</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void UnpackU(byte* t, byte* dst)
    {
        int bits = Bits;
        for (int P = 0; P < 4; P++)
        {
            QuadVecs(t, bits, P, 0, out var a0, out var b0);
            QuadVecs(t, bits, P, 1, out var a1, out var b1);
            QuadVecs(t, bits, P, 2, out var a2, out var b2);
            QuadVecs(t, bits, P, 3, out var a3, out var b3);
            byte* d = dst + 8 * P * 32;
            Avx.Store(d, a0); Avx.Store(d + 32, a1); Avx.Store(d + 64, a2); Avx.Store(d + 96, a3);
            Avx.Store(d + 128, b0); Avx.Store(d + 160, b1); Avx.Store(d + 192, b2); Avx.Store(d + 224, b3);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Mac(Vector256<int> c, Vector256<byte> v0, Vector256<byte> v1, Vector256<sbyte> x0, Vector256<sbyte> x1, Vector256<short> ones)
        => Avx2.Add(c, Avx2.MultiplyAddAdjacent(Avx2.Add(Avx2.MultiplyAddAdjacent(v0, x0), Avx2.MultiplyAddAdjacent(v1, x1)), ones));
    /// <summary>8 positive normal fp16 values → fp32 with integer ops (bits &lt;&lt; 13, exponent rebias 127 − 15).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> HalfToSingle(ushort* p)
    {
        var i = Avx2.ConvertToVector256Int32(p);
        return Avx2.Add(Avx2.ShiftLeftLogical(i, 13), Vector256.Create(0x38000000)).AsSingle();
    }

    public void Dispose() => NativeMemory.AlignedFree(_data);
}
