using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.EP.WebGpu;

namespace Qwen3Tts.Onnx;

public enum ExecutionBackend { Cpu, Cuda, WebGpu }

public sealed class BackendOptions
{
    /// <summary>Threads for CPU sessions (0 = physical cores).</summary>
    public int CpuThreads { get; set; }
    /// <summary>CPU threads of the codec decoder when it shares the CPU with the LM (0 = a third of the cores).</summary>
    public int DecoderThreads { get; set; }
    public int CudaDeviceId { get; set; }
    /// <summary>Folder(s) with CUDA 13 runtime DLLs; auto-detected from CUDA_PATH when empty.</summary>
    public string? CudaBinDir { get; set; }
    /// <summary>Folder with cudnn64_9.dll; auto-detected from CUDNN_PATH or Program Files\NVIDIA\CUDNN when empty.</summary>
    public string? CudnnBinDir { get; set; }
    /// <summary>Substring of the adapter vendor/description to prefer for WebGPU (default: discrete NVIDIA/AMD first).</summary>
    public string? WebGpuAdapter { get; set; }
    /// <summary>Capture the code predictor's fixed-shape steps as CUDA graphs (CUDA only).</summary>
    public bool CudaGraph { get; set; } = true;
    public bool EnableProfiling { get; set; }
    /// <summary>Extra provider options for the GPU EP (CUDA or WebGPU), e.g. WebGPU <c>enableMatmulFp32Accumulation=1</c>.</summary>
    public Dictionary<string, string> EpOptions { get; } = new(StringComparer.Ordinal);
    /// <summary>Extra session config entries for every session, e.g. <c>session.kernel_dispatch_policy=latency</c>.</summary>
    public Dictionary<string, string> SessionConfig { get; } = new(StringComparer.Ordinal);
    public OrtLoggingLevel LogLevel { get; set; } = OrtLoggingLevel.ORT_LOGGING_LEVEL_WARNING;
}

/// <summary>Creates session options for CPU, CUDA and the WebGPU plugin EP inside one process (switchable at runtime).</summary>
public static class OrtBackends
{
    private static readonly Lock Gate = new();
    private static bool _cudaPathsReady;
    private static OrtEpDevice? _webGpuDevice;
    private static bool _webGpuRegistered;

    public static int PhysicalCores => Math.Max(1, Environment.ProcessorCount / 2);

    public static string Describe(ExecutionBackend b) => b switch
    {
        ExecutionBackend.Cpu => "CPU (MLAS)",
        ExecutionBackend.Cuda => "CUDA",
        ExecutionBackend.WebGpu => $"WebGPU ({_webGpuDevice?.HardwareDevice.Vendor} {DeviceName(_webGpuDevice)})",
        _ => b.ToString(),
    };

    private static string DeviceName(OrtEpDevice? d)
    {
        if (d is null) return "";
        try { return d.HardwareDevice.Metadata.Entries.TryGetValue("Description", out var s) ? s : $"0x{d.HardwareDevice.DeviceId:X}"; }
        catch { return ""; }
    }

    /// <param name="threads">CPU intra-op threads (null = <see cref="BackendOptions.CpuThreads"/> or physical cores).</param>
    /// <param name="spin">CPU: let idle intra-op threads spin. Good for the LM (hundreds of short runs per second),
    /// bad for a bursty session that shares the cores with it.</param>
    public static SessionOptions Create(ExecutionBackend backend, BackendOptions o, int? threads = null, bool cudaGraph = false, bool spin = true)
    {
        var so = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            LogSeverityLevel = o.LogLevel,
            EnableProfiling = o.EnableProfiling,
        };
        so.AddSessionConfigEntry("session.disable_prepacking", "0");
        foreach (var (k, v) in o.SessionConfig) so.AddSessionConfigEntry(k, v);
        switch (backend)
        {
            case ExecutionBackend.Cpu:
                so.IntraOpNumThreads = threads ?? (o.CpuThreads > 0 ? o.CpuThreads : PhysicalCores);
                so.AddSessionConfigEntry("session.intra_op.allow_spinning", spin ? "1" : "0");
                break;
            case ExecutionBackend.Cuda:
                EnsureCudaDllPaths(o);
                var cuda = new OrtCUDAProviderOptions();
                var cudaOptions = new Dictionary<string, string>
                {
                    ["device_id"] = o.CudaDeviceId.ToString(),
                    ["cudnn_conv_algo_search"] = "HEURISTIC",
                    ["do_copy_in_default_stream"] = "1",
                    ["arena_extend_strategy"] = "kSameAsRequested",
                    ["use_tf32"] = "0",
                    ["enable_cuda_graph"] = cudaGraph ? "1" : "0",
                };
                foreach (var (k, v) in o.EpOptions) cudaOptions[k] = v;
                cuda.UpdateOptions(cudaOptions);
                so.AppendExecutionProvider_CUDA(cuda);
                so.IntraOpNumThreads = 1;
                break;
            case ExecutionBackend.WebGpu:
                var dev = GetWebGpuDevice(o);
                var webGpu = new Dictionary<string, string>
                {
                    ["enableGraphCapture"] = cudaGraph ? "1" : "0",
                    // fp16 MatMul/Gemm accumulate in fp32 (plugin EP 0.6): fp16 logit error vs CPU drops ~4x (talker)
                    // and ~9x (code predictor), no measurable cost on the 1660 Ti; no effect on fp32 graphs.
                    ["enableMatmulFp32Accumulation"] = "1",
                    // int64 kernels on the GPU (Cast of TopK indices in cp_frame.onnx); without it they fall back to the CPU
                    ["enableInt64"] = "1",
                };
                foreach (var (k, v) in o.EpOptions) webGpu[k] = v;
                so.AppendExecutionProvider(OrtEnv.Instance(), [dev], webGpu);
                so.IntraOpNumThreads = 1;
                break;
        }
        return so;
    }

    /// <summary>Device memory and host->device copier of the EP (null for CPU) - KV caches and per-step inputs stay on the GPU.</summary>
    internal static DeviceContext? Device(ExecutionBackend b, BackendOptions o) => b switch
    {
        ExecutionBackend.Cuda => new DeviceContext(
            new OrtMemoryInfo(OrtMemoryInfo.allocatorCUDA, OrtAllocatorType.DeviceAllocator, o.CudaDeviceId, OrtMemType.Default),
            new CudaDeviceCopy(o.CudaDeviceId)),
        ExecutionBackend.WebGpu => new DeviceContext(GetWebGpuDevice(o).GetMemoryInfo(OrtDeviceMemoryType.DEFAULT), new OrtDeviceCopy()),
        _ => null,
    };

    /// <summary>Lists WebGPU adapters exposed by the plugin EP (registers the library on first use).</summary>
    public static IReadOnlyList<OrtEpDevice> WebGpuDevices()
    {
        RegisterWebGpu();
        return OrtEnv.Instance().GetEpDevices().Where(d => d.EpName == WebGpuEp.GetEpName()).ToList();
    }

    public static string DescribeDevice(OrtEpDevice d) => $"{d.EpName}: {d.HardwareDevice.Vendor} {DeviceName(d)} (vendor 0x{d.HardwareDevice.VendorId:X4}, type {d.HardwareDevice.Type})";

    private static void RegisterWebGpu()
    {
        lock (Gate)
        {
            if (_webGpuRegistered) return;
            OrtEnv.Instance().RegisterExecutionProviderLibrary("webgpu_ep", WebGpuEp.GetLibraryPath());
            _webGpuRegistered = true;
        }
    }

    private static OrtEpDevice GetWebGpuDevice(BackendOptions o)
    {
        lock (Gate)
        {
            if (_webGpuDevice is not null) return _webGpuDevice;
            var devices = WebGpuDevices();
            if (devices.Count == 0) throw new InvalidOperationException("No WebGPU adapter found by the WebGPU EP.");
            OrtEpDevice? pick = null;
            if (!string.IsNullOrEmpty(o.WebGpuAdapter))
                pick = devices.FirstOrDefault(d => DescribeDevice(d).Contains(o.WebGpuAdapter, StringComparison.OrdinalIgnoreCase));
            pick ??= devices.FirstOrDefault(d => d.HardwareDevice.VendorId is 0x10DE or 0x1002) ?? devices[0];
            return _webGpuDevice = pick;
        }
    }

    /// <summary>The CUDA EP (ORT 1.32) links against CUDA 13 + cuDNN 9; put their folders on PATH before the EP DLL loads.</summary>
    public static void EnsureCudaDllPaths(BackendOptions o)
    {
        lock (Gate)
        {
            if (_cudaPathsReady) return;
            var dirs = new List<string>();
            void Add(string? d) { if (!string.IsNullOrEmpty(d) && Directory.Exists(d) && !dirs.Contains(d)) dirs.Add(d); }
            Add(o.CudaBinDir);
            Add(o.CudnnBinDir);
            var cudaPath = Environment.GetEnvironmentVariable("CUDA_PATH");
            if (!string.IsNullOrEmpty(cudaPath)) { Add(Path.Combine(cudaPath, "bin", "x64")); Add(Path.Combine(cudaPath, "bin")); }
            var cudnnEnv = Environment.GetEnvironmentVariable("CUDNN_PATH");
            if (!string.IsNullOrEmpty(cudnnEnv)) Add(Path.Combine(cudnnEnv, "bin"));
            var cudnnRoot = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "NVIDIA", "CUDNN");
            if (o.CudnnBinDir is null && Directory.Exists(cudnnRoot))
            {
                // newest cuDNN 9.x build for CUDA 13.x: ...\CUDNN\v9.17\bin\13.1\cudnn64_9.dll (or \bin\13.1\x64)
                var hit = Directory.EnumerateFiles(cudnnRoot, "cudnn64_9.dll", SearchOption.AllDirectories)
                    .Where(f => f.Contains(Path.DirectorySeparatorChar + "13."))
                    .OrderByDescending(f => f, StringComparer.OrdinalIgnoreCase).FirstOrDefault();
                Add(hit is null ? null : Path.GetDirectoryName(hit));
            }
            var path = Environment.GetEnvironmentVariable("PATH") ?? "";
            Environment.SetEnvironmentVariable("PATH", string.Join(';', dirs) + ";" + path);
            _cudaPathsReady = true;
        }
    }
}
