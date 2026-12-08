namespace Qwen3Tts.Onnx.Audio;

/// <summary>Minimal 16-bit PCM mono WAV writer/reader (no dependencies).</summary>
public static class WavFile
{
    public static void Write(string path, ReadOnlySpan<float> samples, int sampleRate)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        using var fs = File.Create(path);
        using var w = new BinaryWriter(fs);
        int dataBytes = samples.Length * 2;
        w.Write("RIFF"u8); w.Write(36 + dataBytes); w.Write("WAVE"u8);
        w.Write("fmt "u8); w.Write(16); w.Write((short)1); w.Write((short)1);
        w.Write(sampleRate); w.Write(sampleRate * 2); w.Write((short)2); w.Write((short)16);
        w.Write("data"u8); w.Write(dataBytes);
        var pcm = new short[samples.Length];
        ToPcm16(samples, pcm);
        w.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(pcm.AsSpan()));
    }

    public static void ToPcm16(ReadOnlySpan<float> src, Span<short> dst)
    {
        for (int i = 0; i < src.Length; i++)
            dst[i] = (short)Math.Clamp(MathF.Round(src[i] * 32767f), -32768, 32767);
    }
}
