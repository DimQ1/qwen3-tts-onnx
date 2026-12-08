namespace Qwen3Tts.Onnx.Native;

/// <summary>
/// A fixed set of threads for the native LM: Run(body) executes body(0..Count-1) in parallel, the caller doing part 0.
/// A decode step issues ~30 parallel regions per talker/code-predictor step (hundreds per frame), so dispatch must
/// cost microseconds: idle workers spin briefly on a generation counter, then block on their own event so an idle
/// engine uses no CPU.
/// </summary>
internal sealed class WorkerPool : IDisposable
{
    private readonly Thread[] _threads;
    private readonly ManualResetEventSlim[] _wake;
    private readonly int[] _sleeping;
    private Action<int> _body = static _ => { };
    private int _generation;
    private int _pending;
    private volatile bool _disposed;
    private const int SpinIterations = 20000;   // ~a few hundred microseconds before a worker blocks

    public int Count { get; }

    public WorkerPool(int count)
    {
        Count = Math.Max(1, count);
        _threads = new Thread[Count - 1];
        _wake = new ManualResetEventSlim[Count - 1];
        _sleeping = new int[Count - 1];
        for (int i = 0; i < _threads.Length; i++)
        {
            _wake[i] = new ManualResetEventSlim(false, 0);
            int id = i;
            _threads[i] = new Thread(() => Worker(id)) { IsBackground = true, Name = $"q3-lm-{id + 1}", Priority = ThreadPriority.AboveNormal };
            _threads[i].Start();
        }
    }

    /// <summary>Runs body(part) for part = 0..Count-1 and returns when all parts are done.</summary>
    public void Run(Action<int> body)
    {
        if (_threads.Length == 0) { body(0); return; }
        _body = body;
        Volatile.Write(ref _pending, _threads.Length);
        Interlocked.Increment(ref _generation);
        for (int i = 0; i < _threads.Length; i++)
            if (Volatile.Read(ref _sleeping[i]) != 0) _wake[i].Set();
        body(0);
        var sw = new SpinWait();
        while (Volatile.Read(ref _pending) != 0) sw.SpinOnce(-1);
    }

    private void Worker(int id)
    {
        int seen = Volatile.Read(ref _generation);
        while (true)
        {
            int spins = 0;
            while (Volatile.Read(ref _generation) == seen)
            {
                if (_disposed) return;
                if (++spins < SpinIterations) { Thread.SpinWait(8); continue; }
                _wake[id].Reset();
                Interlocked.Exchange(ref _sleeping[id], 1);
                if (Volatile.Read(ref _generation) == seen && !_disposed) _wake[id].Wait();
                Interlocked.Exchange(ref _sleeping[id], 0);
                spins = 0;
            }
            if (_disposed) return;
            seen = Volatile.Read(ref _generation);
            try { _body(id + 1); }
            finally { Interlocked.Decrement(ref _pending); }
        }
    }

    /// <summary>Splits [0, n) into Count nearly equal contiguous ranges; returns part p's range.</summary>
    public static (int Start, int End) Range(int n, int parts, int p)
    {
        int q = n / parts, r = n % parts;
        int start = p * q + Math.Min(p, r);
        return (start, start + q + (p < r ? 1 : 0));
    }

    public void Dispose()
    {
        _disposed = true;
        foreach (var w in _wake) w.Set();
        foreach (var t in _threads) t.Join();
        foreach (var w in _wake) w.Dispose();
    }
}
