using System.Runtime.InteropServices;
using Qwen3Tts.Onnx.Audio;

namespace Qwen3Tts.Cli;

/// <summary>Streaming PCM playback through the Windows waveOut API (winmm.dll), no third-party packages.
/// Chunks are queued as they arrive, so playback starts with the first decoded chunk.</summary>
internal sealed unsafe partial class WaveOutPlayer : IDisposable
{
    [StructLayout(LayoutKind.Sequential)]
    private struct WaveFormatEx
    {
        public ushort wFormatTag, nChannels; public uint nSamplesPerSec, nAvgBytesPerSec; public ushort nBlockAlign, wBitsPerSample, cbSize;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct WaveHdr
    {
        public IntPtr lpData; public uint dwBufferLength, dwBytesRecorded; public IntPtr dwUser; public uint dwFlags, dwLoops; public IntPtr lpNext, reserved;
    }

    private const uint WHDR_DONE = 1;
    [LibraryImport("winmm.dll")] private static partial int waveOutOpen(out IntPtr h, uint dev, ref WaveFormatEx fmt, IntPtr cb, IntPtr inst, uint flags);
    [LibraryImport("winmm.dll")] private static partial int waveOutPrepareHeader(IntPtr h, WaveHdr* hdr, uint size);
    [LibraryImport("winmm.dll")] private static partial int waveOutUnprepareHeader(IntPtr h, WaveHdr* hdr, uint size);
    [LibraryImport("winmm.dll")] private static partial int waveOutWrite(IntPtr h, WaveHdr* hdr, uint size);
    [LibraryImport("winmm.dll")] private static partial int waveOutReset(IntPtr h);
    [LibraryImport("winmm.dll")] private static partial int waveOutClose(IntPtr h);

    private readonly IntPtr _h;
    private readonly List<(IntPtr Hdr, IntPtr Data)> _queued = [];

    public WaveOutPlayer(int sampleRate)
    {
        var fmt = new WaveFormatEx { wFormatTag = 1, nChannels = 1, nSamplesPerSec = (uint)sampleRate, wBitsPerSample = 16, nBlockAlign = 2, nAvgBytesPerSec = (uint)sampleRate * 2 };
        int rc = waveOutOpen(out _h, 0xFFFFFFFF, ref fmt, IntPtr.Zero, IntPtr.Zero, 0);
        if (rc != 0) throw new InvalidOperationException($"waveOutOpen failed: {rc}");
    }

    public void Enqueue(ReadOnlySpan<float> samples)
    {
        Reap();
        if (samples.IsEmpty) return;
        int bytes = samples.Length * 2;
        var data = (IntPtr)NativeMemory.Alloc((nuint)bytes);
        WavFile.ToPcm16(samples, new Span<short>((void*)data, samples.Length));
        var hdr = (WaveHdr*)NativeMemory.AllocZeroed((nuint)sizeof(WaveHdr));
        hdr->lpData = data; hdr->dwBufferLength = (uint)bytes;
        waveOutPrepareHeader(_h, hdr, (uint)sizeof(WaveHdr));
        waveOutWrite(_h, hdr, (uint)sizeof(WaveHdr));
        _queued.Add(((IntPtr)hdr, data));
    }

    public void WaitUntilDone(CancellationToken ct = default)
    {
        while (_queued.Count > 0 && !ct.IsCancellationRequested) { Reap(); Thread.Sleep(15); }
    }

    private void Reap()
    {
        for (int i = _queued.Count - 1; i >= 0; i--)
        {
            var hdr = (WaveHdr*)_queued[i].Hdr;
            if ((hdr->dwFlags & WHDR_DONE) == 0) continue;
            waveOutUnprepareHeader(_h, hdr, (uint)sizeof(WaveHdr));
            NativeMemory.Free((void*)_queued[i].Data);
            NativeMemory.Free(hdr);
            _queued.RemoveAt(i);
        }
    }

    public void Dispose()
    {
        waveOutReset(_h);
        Reap();
        waveOutClose(_h);
    }
}
