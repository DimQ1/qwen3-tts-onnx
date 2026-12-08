using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;

namespace Qwen3Tts.Onnx;

/// <summary>
/// CPU custom ops written in C# and registered through ONNX Runtime's C API (OrtCustomOp + function pointers to
/// [UnmanagedCallersOnly] methods), so no native library is built and nothing but onnxruntime.dll is used.
/// <para><b>qwen3tts.Snake</b>(x [1, C, T], exp_alpha [1, C, 1], inv_beta [1, C, 1]) = x + inv_beta · sin²(exp_alpha · x):
/// the vocoder's SnakeBeta in one vectorized pass (tools/export/fuse_snake.py rewrites the graph). ORT runs the
/// exported form as five ops with a scalar Sin, ~25 % of the vocoder's CPU time.</para>
/// </summary>
internal static unsafe class CustomOps
{
    // OrtApi function indices (onnxruntime_c_api.h of ORT 1.32; the table is append-only, so they are stable)
    private const int GetErrorMessage = 2, CreateCustomOpDomain = 26, CustomOpDomain_Add = 27, AddCustomOpDomain = 28,
        GetTensorMutableData = 51, GetDimensionsCount = 61, GetDimensions = 62, GetTensorTypeAndShape = 65,
        KernelContext_GetInput = 90, KernelContext_GetOutput = 91, ReleaseStatus = 93, ReleaseTensorTypeAndShapeInfo = 99,
        KernelContext_ParallelFor = 274;
    private const int OrtApiVersion = 32;

    [StructLayout(LayoutKind.Sequential)]
    private struct OrtCustomOp
    {
        public uint Version;
        public nint CreateKernel, GetName, GetExecutionProviderType, GetInputType, GetInputTypeCount, GetOutputType,
            GetOutputTypeCount, KernelCompute, KernelDestroy, GetInputCharacteristic, GetOutputCharacteristic,
            GetInputMemoryType, GetVariadicInputMinArity, GetVariadicInputHomogeneity, GetVariadicOutputMinArity,
            GetVariadicOutputHomogeneity, CreateKernelV2, KernelComputeV2, InferOutputShapeFn, GetStartVersion,
            GetEndVersion, GetMayInplace, ReleaseMayInplace, GetAliasMap, ReleaseAliasMap;
    }

    private static readonly object Gate = new();
    private static nint* _api;
    private static nint _domain;
    private static byte* _name;

    /// <summary>Adds the qwen3tts op domain to CPU session options (idempotent per options object).</summary>
    public static void Register(SessionOptions options)
    {
        lock (Gate)
        {
            if (_domain == 0) Init();
            Check(((delegate* unmanaged<nint, nint, nint>)_api[AddCustomOpDomain])(options.DangerousGetHandle(), _domain));
        }
    }

    private static void Init()
    {
        nint lib = NativeLibrary.Load("onnxruntime", typeof(SessionOptions).Assembly, DllImportSearchPath.SafeDirectories | DllImportSearchPath.AssemblyDirectory);
        var getBase = (delegate* unmanaged<nint>)NativeLibrary.GetExport(lib, "OrtGetApiBase");
        nint* apiBase = (nint*)getBase();                                     // { GetApi, GetVersionString }
        _api = (nint*)((delegate* unmanaged<uint, nint>)apiBase[0])(OrtApiVersion);
        if (_api == null) throw new InvalidOperationException($"ONNX Runtime does not provide C API version {OrtApiVersion}.");

        _name = (byte*)NativeMemory.Alloc(6);
        "Snake\0"u8.CopyTo(new Span<byte>(_name, 6));
        var op = (OrtCustomOp*)NativeMemory.AllocZeroed((nuint)sizeof(OrtCustomOp));
        op->Version = 14;   // the legacy CreateKernel/KernelCompute pair; newer members are left null
        op->CreateKernel = (nint)(delegate* unmanaged<nint, nint, nint, nint>)&CreateKernel;
        op->GetName = (nint)(delegate* unmanaged<nint, nint>)&GetName;
        op->GetExecutionProviderType = (nint)(delegate* unmanaged<nint, nint>)&GetEp;
        op->GetInputType = (nint)(delegate* unmanaged<nint, nuint, int>)&FloatType;
        op->GetInputTypeCount = (nint)(delegate* unmanaged<nint, nuint>)&Three;
        op->GetOutputType = (nint)(delegate* unmanaged<nint, nuint, int>)&FloatType;
        op->GetOutputTypeCount = (nint)(delegate* unmanaged<nint, nuint>)&One;
        op->KernelCompute = (nint)(delegate* unmanaged<nint, nint, void>)&SnakeCompute;
        op->KernelDestroy = (nint)(delegate* unmanaged<nint, void>)&Destroy;
        op->GetInputCharacteristic = (nint)(delegate* unmanaged<nint, nuint, int>)&Required;
        op->GetOutputCharacteristic = (nint)(delegate* unmanaged<nint, nuint, int>)&Required;
        op->GetInputMemoryType = (nint)(delegate* unmanaged<nint, nuint, int>)&DefaultMem;
        op->GetVariadicInputMinArity = (nint)(delegate* unmanaged<nint, int>)&OneInt;
        op->GetVariadicInputHomogeneity = (nint)(delegate* unmanaged<nint, int>)&OneInt;
        op->GetVariadicOutputMinArity = (nint)(delegate* unmanaged<nint, int>)&OneInt;
        op->GetVariadicOutputHomogeneity = (nint)(delegate* unmanaged<nint, int>)&OneInt;

        byte* domainName = (byte*)NativeMemory.Alloc(9);
        "qwen3tts\0"u8.CopyTo(new Span<byte>(domainName, 9));
        nint domain;
        Check(((delegate* unmanaged<byte*, nint*, nint>)_api[CreateCustomOpDomain])(domainName, &domain));
        Check(((delegate* unmanaged<nint, OrtCustomOp*, nint>)_api[CustomOpDomain_Add])(domain, op));
        _domain = domain;   // lives for the process: sessions keep pointers to the domain and the op
    }

    private static void Check(nint status)
    {
        if (status == 0) return;
        string msg = Marshal.PtrToStringUTF8(((delegate* unmanaged<nint, nint>)_api[GetErrorMessage])(status)) ?? "?";
        ((delegate* unmanaged<nint, void>)_api[ReleaseStatus])(status);
        throw new InvalidOperationException("ONNX Runtime custom op: " + msg);
    }

    [UnmanagedCallersOnly] private static nint CreateKernel(nint op, nint api, nint info) => 1;
    [UnmanagedCallersOnly] private static nint GetName(nint op) => (nint)_name;
    [UnmanagedCallersOnly] private static nint GetEp(nint op) => 0;                      // CPU EP
    [UnmanagedCallersOnly] private static int FloatType(nint op, nuint i) => 1;         // ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
    [UnmanagedCallersOnly] private static nuint Three(nint op) => 3;
    [UnmanagedCallersOnly] private static nuint One(nint op) => 1;
    [UnmanagedCallersOnly] private static int Required(nint op, nuint i) => 0;          // INPUT_OUTPUT_REQUIRED
    [UnmanagedCallersOnly] private static int DefaultMem(nint op, nuint i) => 0;        // OrtMemTypeDefault
    [UnmanagedCallersOnly] private static int OneInt(nint op) => 1;
    [UnmanagedCallersOnly] private static void Destroy(nint kernel) { }

    private struct SnakeJob
    {
        public float* X, Y, Alpha, InvBeta;
        public long T;
    }

    [UnmanagedCallersOnly]
    private static void SnakeCompute(nint kernel, nint ctx)
    {
        try
        {
            nint x = Input(ctx, 0), a = Input(ctx, 1), b = Input(ctx, 2);
            Span<long> dims = stackalloc long[8];
            int rank = Shape(x, dims);
            long c = rank >= 2 ? dims[rank - 2] : 1, t = dims[rank - 1], rows = 1;
            for (int i = 0; i < rank - 1; i++) rows *= dims[i];
            nint y;
            fixed (long* d = dims)
                Check(((delegate* unmanaged<nint, nuint, long*, nuint, nint*, nint>)_api[KernelContext_GetOutput])(ctx, 0, d, (nuint)rank, &y));
            var job = new SnakeJob { X = Data(x), Y = Data(y), Alpha = Data(a), InvBeta = Data(b), T = t };
            // row r = (batch, channel) uses the parameters of channel r % C
            if (rows * t < 32768) for (long r = 0; r < rows; r++) SnakeRow(&job, r, c);
            else
            {
                var p = new SnakeParallel { Job = job, Channels = c };
                Check(((delegate* unmanaged<nint, delegate* unmanaged<void*, nuint, void>, nuint, nuint, void*, nint>)_api[KernelContext_ParallelFor])(
                    ctx, &SnakeTask, (nuint)rows, 0, &p));
            }
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine("qwen3tts.Snake failed: " + ex.Message);
            Environment.FailFast("qwen3tts.Snake failed", ex);
        }
    }

    private struct SnakeParallel { public SnakeJob Job; public long Channels; }

    [UnmanagedCallersOnly]
    private static void SnakeTask(void* user, nuint row)
    {
        var p = (SnakeParallel*)user;
        SnakeRow(&p->Job, (long)row, p->Channels);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SnakeRow(SnakeJob* j, long row, long channels)
    {
        long t = j->T;
        float alpha = j->Alpha[row % channels], ib = j->InvBeta[row % channels];
        float* x = j->X + row * t, y = j->Y + row * t;
        Span<float> tmp = stackalloc float[1024];
        for (long s = 0; s < t; s += 1024)
        {
            int n = (int)Math.Min(1024, t - s);
            var xs = new ReadOnlySpan<float>(x + s, n);
            var ts = tmp[..n];
            TensorPrimitives.Multiply(xs, alpha, ts);
            TensorPrimitives.Sin(ts, ts);
            TensorPrimitives.Multiply(ts, ts, ts);
            TensorPrimitives.MultiplyAdd(ts, ib, xs, new Span<float>(y + s, n));
        }
    }

    private static nint Input(nint ctx, int i)
    {
        nint v;
        Check(((delegate* unmanaged<nint, nuint, nint*, nint>)_api[KernelContext_GetInput])(ctx, (nuint)i, &v));
        return v;
    }

    private static float* Data(nint value)
    {
        void* p;
        Check(((delegate* unmanaged<nint, void**, nint>)_api[GetTensorMutableData])(value, &p));
        return (float*)p;
    }

    private static int Shape(nint value, Span<long> dims)
    {
        nint info;
        Check(((delegate* unmanaged<nint, nint*, nint>)_api[GetTensorTypeAndShape])(value, &info));
        try
        {
            nuint n;
            Check(((delegate* unmanaged<nint, nuint*, nint>)_api[GetDimensionsCount])(info, &n));
            if ((int)n > dims.Length) throw new InvalidOperationException("rank too high");
            fixed (long* d = dims) Check(((delegate* unmanaged<nint, long*, nuint, nint>)_api[GetDimensions])(info, d, n));
            return (int)n;
        }
        finally { ((delegate* unmanaged<nint, void>)_api[ReleaseTensorTypeAndShapeInfo])(info); }
    }
}
