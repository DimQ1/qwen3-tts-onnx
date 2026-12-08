using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;

namespace Qwen3Tts.Onnx;

/// <summary>
/// Host -> EP-device copies into tensors that stay bound to an IOBinding. Binding a host tensor to an input that the
/// EP wants on the device makes ORT copy it at BindInput time, synchronously, every step. Keeping the per-step inputs
/// device-resident and overwriting them in place is cheaper and leaves the binding untouched.
/// </summary>
internal interface IDeviceCopy
{
    /// <summary>Copies <paramref name="bytes"/> bytes of a host tensor into a device tensor of the same layout.</summary>
    void Upload(OrtValue host, OrtValue device, long bytes);
    void Download(OrtValue device, OrtValue host, long bytes);
    void Zero(OrtValue device);
    /// <summary>Device-to-device copy of <paramref name="height"/> rows of <paramref name="width"/> bytes between pitched buffers.</summary>
    void CopyRows(OrtValue src, long srcPitch, OrtValue dst, long dstPitch, long width, long height);
    bool CanCopyRows { get; }
}

/// <summary>CUDA EP: the CUDA runtime that the EP already loads (cudart64_13.dll), called directly.</summary>
internal sealed unsafe class CudaDeviceCopy : IDeviceCopy
{
    private readonly int _device;
    private readonly delegate* unmanaged<int, int> _setDevice;
    private readonly delegate* unmanaged<nint, nint, nuint, int, int> _memcpy;
    private readonly delegate* unmanaged<nint, int, nuint, int> _memset;
    private readonly delegate* unmanaged<nint, nuint, nint, nuint, nuint, nuint, int, int> _memcpy2D;
    private readonly delegate* unmanaged<int> _deviceSync;
    private readonly delegate* unmanaged<nint*, nuint, int> _malloc;
    private readonly delegate* unmanaged<nint, int> _free;
    private const int HostToDevice = 1, DeviceToHost = 2;

    public CudaDeviceCopy(int device)
    {
        _device = device;
        nint lib = 0;
        foreach (var name in new[] { "cudart64_13", "cudart64_12", "cudart64_110" })
            if (NativeLibrary.TryLoad(name, typeof(CudaDeviceCopy).Assembly, DllImportSearchPath.SafeDirectories | DllImportSearchPath.UseDllDirectoryForDependencies, out lib)
                || NativeLibrary.TryLoad(name, out lib))
                break;
        if (lib == 0) throw new DllNotFoundException("CUDA runtime (cudart64_13.dll) not found on PATH.");
        _setDevice = (delegate* unmanaged<int, int>)NativeLibrary.GetExport(lib, "cudaSetDevice");
        _memcpy = (delegate* unmanaged<nint, nint, nuint, int, int>)NativeLibrary.GetExport(lib, "cudaMemcpy");
        _memset = (delegate* unmanaged<nint, int, nuint, int>)NativeLibrary.GetExport(lib, "cudaMemset");
        _memcpy2D = (delegate* unmanaged<nint, nuint, nint, nuint, nuint, nuint, int, int>)NativeLibrary.GetExport(lib, "cudaMemcpy2D");
        _deviceSync = (delegate* unmanaged<int>)NativeLibrary.GetExport(lib, "cudaDeviceSynchronize");
        _malloc = (delegate* unmanaged<nint*, nuint, int>)NativeLibrary.GetExport(lib, "cudaMalloc");
        _free = (delegate* unmanaged<nint, int>)NativeLibrary.GetExport(lib, "cudaFree");
    }

    private static nint Ptr(OrtValue v, out nuint size)
    {
        var span = v.GetTensorMutableRawData();   // device pointer + byte size; never dereferenced on the host
        size = (nuint)span.Length;
        fixed (byte* p = span) return (nint)p;
    }

    public void Upload(OrtValue host, OrtValue device, long bytes)
    {
        Check(_setDevice(_device));
        var src = Ptr(host, out _);
        var dst = Ptr(device, out var cap);
        if ((nuint)bytes > cap) throw new ArgumentOutOfRangeException(nameof(bytes));
        // cudaMemcpy is synchronous for the host and ORT synchronises its stream before RunWithBinding returns,
        // so the next run sees the data and no kernel can still be reading the old values.
        Check(_memcpy(dst, src, (nuint)bytes, HostToDevice));
    }


    public void Download(OrtValue device, OrtValue host, long bytes)
    {
        Check(_setDevice(_device));
        var src = Ptr(device, out var cap);
        var dst = Ptr(host, out _);
        if ((nuint)bytes > cap) throw new ArgumentOutOfRangeException(nameof(bytes));
        Check(_memcpy(dst, src, (nuint)bytes, DeviceToHost));
    }

    public void Zero(OrtValue device)
    {
        Check(_setDevice(_device));
        var dst = Ptr(device, out var size);
        Check(_memset(dst, 0, size));
        Check(_deviceSync());   // device memset is asynchronous for the host
    }

    public bool CanCopyRows => true;

    /// <summary>
    /// Device memory outside ORT's arena. A captured CUDA graph keeps the addresses of its intermediate tensors, which
    /// the arena considers free between runs: a tensor allocated from it after capture can share memory with them and
    /// be overwritten by every replay. Anything that must keep its content across runs is allocated here instead.
    /// </summary>
    public nint Malloc(long bytes)
    {
        Check(_setDevice(_device));
        nint p;
        Check(_malloc(&p, (nuint)bytes));
        return p;
    }

    public void Free(nint p) { if (p != 0) _free(p); }

    public void CopyRows(OrtValue src, long srcPitch, OrtValue dst, long dstPitch, long width, long height)
    {
        Check(_setDevice(_device));
        var s = Ptr(src, out var sc); var d = Ptr(dst, out var dc);
        if ((nuint)(srcPitch * (height - 1) + width) > sc || (nuint)(dstPitch * (height - 1) + width) > dc) throw new ArgumentOutOfRangeException(nameof(height));
        Check(_memcpy2D(d, (nuint)dstPitch, s, (nuint)srcPitch, (nuint)width, (nuint)height, 3));   // cudaMemcpyDeviceToDevice
        // A device-to-device copy returns before it finishes, and ORT runs (a replayed CUDA graph above all) on its own
        // non-blocking stream, which does not wait for the legacy stream: without this the next step can read stale KV.
        Check(_deviceSync());
    }

    private static void Check(int err)
    {
        if (err != 0) throw new InvalidOperationException($"CUDA runtime error {err}");
    }
}

/// <summary>Plugin EPs (WebGPU): ORT's own data transfer through <see cref="OrtEnv.CopyTensors"/>.</summary>
internal sealed class OrtDeviceCopy : IDeviceCopy
{
    public void Upload(OrtValue host, OrtValue device, long bytes) =>
        OrtEnv.Instance().CopyTensors([host], [device], null);

    public void Download(OrtValue device, OrtValue host, long bytes) =>
        OrtEnv.Instance().CopyTensors([device], [host], null);

    public void Zero(OrtValue device)
    {
        var info = device.GetTensorTypeAndShape();
        using var zero = OrtValue.CreateAllocatedTensorValue(OrtAllocator.DefaultInstance, info.ElementDataType, info.Shape);
        zero.GetTensorMutableRawData().Clear();
        OrtEnv.Instance().CopyTensors([zero], [device], null);
    }

    public bool CanCopyRows => false;
    public void CopyRows(OrtValue src, long srcPitch, OrtValue dst, long dstPitch, long width, long height) =>
        throw new NotSupportedException("OrtEnv.CopyTensors copies whole tensors only.");
}
