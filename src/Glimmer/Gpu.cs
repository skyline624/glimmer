using System.Runtime.InteropServices;
using System.Text;

namespace Glimmer;

internal static unsafe partial class Cuda
{
    const string Lib = "libcuda.so.1";
    [LibraryImport(Lib)] internal static partial int cuInit(uint flags);
    [LibraryImport(Lib)] internal static partial int cuGetErrorName(int code, out nint name);
    [LibraryImport(Lib)] internal static partial int cuDeviceGet(out int device, int ordinal);
    [LibraryImport(Lib)] internal static partial int cuDevicePrimaryCtxSetFlags_v2(int device, uint flags);
    [LibraryImport(Lib)] internal static partial int cuDevicePrimaryCtxRetain(out nint context, int device);
    [LibraryImport(Lib)] internal static partial int cuDevicePrimaryCtxRelease_v2(int device);
    [LibraryImport(Lib)] internal static partial int cuCtxSetCurrent(nint context);
    [LibraryImport(Lib)] internal static partial int cuMemGetInfo_v2(out nuint free, out nuint total);
    [LibraryImport(Lib)] internal static partial int cuMemAlloc_v2(out nint ptr, nuint bytes);
    [LibraryImport(Lib)] internal static partial int cuMemAllocHost_v2(out nint ptr, nuint bytes);
    [LibraryImport(Lib)] internal static partial int cuMemcpyHtoDAsync_v2(nint dst, nint src, nuint bytes, nint stream);
    [LibraryImport(Lib)] internal static partial int cuMemcpyDtoHAsync_v2(nint dst, nint src, nuint bytes, nint stream);
    [LibraryImport(Lib)] internal static partial int cuMemcpyDtoDAsync_v2(nint dst, nint src, nuint bytes, nint stream);
    [LibraryImport(Lib)] internal static partial int cuMemsetD32Async(nint dst, uint value, nuint count, nint stream);
    [LibraryImport(Lib)] internal static partial int cuStreamCreate(out nint stream, uint flags);
    [LibraryImport(Lib)] internal static partial int cuStreamSynchronize(nint stream);
    [LibraryImport(Lib)] internal static partial int cuEventCreate(out nint evt, uint flags);
    [LibraryImport(Lib)] internal static partial int cuEventRecord(nint evt, nint stream);
    [LibraryImport(Lib)] internal static partial int cuEventSynchronize(nint evt);
    [LibraryImport(Lib)] internal static partial int cuEventElapsedTime(out float ms, nint start, nint end);
    [LibraryImport(Lib)] internal static partial int cuModuleLoadDataEx(out nint module, byte* image, uint count, int* options, void** values);
    [LibraryImport(Lib, StringMarshalling = StringMarshalling.Utf8)] internal static partial int cuModuleGetFunction(out nint function, nint module, string name);
    [LibraryImport(Lib)] internal static partial int cuFuncGetAttribute(out int value, int attribute, nint function);
    [LibraryImport(Lib)] internal static partial int cuLaunchKernel(nint kernel, uint gx, uint gy, uint gz, uint bx, uint by, uint bz, uint shared, nint stream, void** args, void** extra);

    [LibraryImport(Lib)] internal static partial int cuStreamBeginCapture_v2(nint stream, int mode);
    [LibraryImport(Lib)] internal static partial int cuStreamEndCapture(nint stream, out nint graph);
    [LibraryImport(Lib)] internal static partial int cuGraphInstantiateWithFlags(out nint exec, nint graph, ulong flags);
    [LibraryImport(Lib)] internal static partial int cuGraphLaunch(nint exec, nint stream);
    [LibraryImport(Lib)] internal static partial int cuGraphExecDestroy(nint exec);
    [LibraryImport(Lib)] internal static partial int cuGraphDestroy(nint graph);

    internal static void Check(int code, [System.Runtime.CompilerServices.CallerArgumentExpression(nameof(code))] string call = "")
    {
        if (code == 0) return;
        cuGetErrorName(code, out var name);
        throw new InvalidOperationException($"{Marshal.PtrToStringUTF8(name)} ({code}) : {call}");
    }
}

public readonly record struct Kernel(string Name, nint Handle, int Threads, int Registers);

/// <summary>Session CUDA d'une carte. Un seul fil l'utilise à la fois (appeler Use() en changeant de fil).
/// Les adresses GPU sont des nint : la mémoire vit autant que le processus.</summary>
public sealed unsafe class Gpu
{
    readonly nint context, stream;
    public long Allocated { get; private set; }

    public Gpu(int ordinal)
    {
        Cuda.Check(Cuda.cuInit(0));
        Cuda.Check(Cuda.cuDeviceGet(out int device, ordinal));
        // Attente bloquante : aucun cœur CPU occupé à attendre la carte.
        Cuda.cuDevicePrimaryCtxSetFlags_v2(device, 4);
        Cuda.Check(Cuda.cuDevicePrimaryCtxRetain(out context, device));
        Use();
        Cuda.Check(Cuda.cuStreamCreate(out stream, 0));
    }

    public void Use() => Cuda.Check(Cuda.cuCtxSetCurrent(context));
    public long FreeBytes { get { Cuda.Check(Cuda.cuMemGetInfo_v2(out var free, out _)); return (long)free; } }

    public nint Alloc(long bytes)
    {
        Cuda.Check(Cuda.cuMemAlloc_v2(out var p, (nuint)bytes), $"cuMemAlloc({bytes >> 20} Mio, libre {FreeBytes >> 20} Mio)");
        Allocated += bytes;
        return p;
    }
    public nint AllocHost(long bytes) { Cuda.Check(Cuda.cuMemAllocHost_v2(out var p, (nuint)bytes)); return p; }
    public void Upload(nint device, nint host, long bytes) { if (bytes > 0) Cuda.Check(Cuda.cuMemcpyHtoDAsync_v2(device, host, (nuint)bytes, stream)); }
    public void Download(nint host, nint device, long bytes) { if (bytes > 0) Cuda.Check(Cuda.cuMemcpyDtoHAsync_v2(host, device, (nuint)bytes, stream)); }
    public void Copy(nint dst, nint src, long bytes) => Cuda.Check(Cuda.cuMemcpyDtoDAsync_v2(dst, src, (nuint)bytes, stream));
    public void Fill(nint device, uint value, long words) => Cuda.Check(Cuda.cuMemsetD32Async(device, value, (nuint)words, stream));
    public void Wait() => Cuda.Check(Cuda.cuStreamSynchronize(stream));

    /// <summary>Envoi synchrone d'un tableau (chargement et tests).</summary>
    public void Upload<T>(nint device, ReadOnlySpan<T> data) where T : unmanaged { fixed (T* p = data) { Upload(device, (nint)p, (long)data.Length * sizeof(T)); Wait(); } }
    public T[] Read<T>(nint device, int count) where T : unmanaged
    {
        var a = new T[count];
        fixed (T* p = a) { Download((nint)p, device, (long)count * sizeof(T)); Wait(); }
        return a;
    }

    public nint NewEvent(bool timing) { Cuda.Check(Cuda.cuEventCreate(out var e, timing ? 0u : 3u)); return e; }
    public void Record(nint evt) => Cuda.Check(Cuda.cuEventRecord(evt, stream));
    public void Wait(nint evt) => Cuda.Check(Cuda.cuEventSynchronize(evt));
    public static double Milliseconds(nint start, nint end) { Cuda.Check(Cuda.cuEventElapsedTime(out float ms, start, end)); return ms; }

    public Kernel Load(KernelSource source)
    {
        byte[] log = new byte[32768], text = Encoding.UTF8.GetBytes(source.Ptx + '\0');
        nint module;
        fixed (byte* l = log, t = text)
        {
            // Journal d'erreurs, sa taille, puis limite de registres : un bloc doit tenir dans les 65 536 registres d'un SM.
            int* options = stackalloc int[] { 5, 6, 0 };
            void** values = stackalloc void*[] { l, (void*)log.Length, (void*)Math.Min(source.Registers, 65536 / source.Threads) };
            int status = Cuda.cuModuleLoadDataEx(out module, t, 3, options, values);
            if (status != 0)
                throw new InvalidOperationException($"PTX refusé ({source.Name}, {status}) : {Marshal.PtrToStringUTF8((nint)l)}\n" +
                    string.Join('\n', source.Ptx.Split('\n').Select((s, i) => $"{i + 1,5} {s}")));
        }
        Cuda.Check(Cuda.cuModuleGetFunction(out var f, module, source.Name));
        Cuda.Check(Cuda.cuFuncGetAttribute(out int registers, 4, f));
        return new(source.Name, f, source.Threads, registers);
    }

    /// <summary>Enregistre une suite de lancements en un graphe, relancé ensuite par un seul appel ; 0 si la mémoire manque.</summary>
    public nint Capture(Action enqueue)
    {
        Cuda.Check(Cuda.cuStreamBeginCapture_v2(stream, 1));
        nint graph;
        try { enqueue(); } finally { Cuda.Check(Cuda.cuStreamEndCapture(stream, out graph)); }
        int status = Cuda.cuGraphInstantiateWithFlags(out nint exec, graph, 0);
        Cuda.Check(Cuda.cuGraphDestroy(graph));
        if (status == 2) return 0;
        Cuda.Check(status);
        return exec;
    }
    public void LaunchGraph(nint exec) => Cuda.Check(Cuda.cuGraphLaunch(exec, stream));
    public void FreeGraph(nint exec) => Cuda.Check(Cuda.cuGraphExecDestroy(exec));

    /// <summary>Profileur : si présent, encadre chaque lancement d'événements horodatés.</summary>
    public Profiler? Profile { get; set; }

    public void Launch(Kernel k, int blocks, params ReadOnlySpan<Arg> args)
    {
        ulong* values = stackalloc ulong[args.Length];
        void** pointers = stackalloc void*[args.Length];
        for (int i = 0; i < args.Length; i++) { values[i] = args[i].Bits; pointers[i] = values + i; }
        Profile?.Begin(this, k.Name);
        Cuda.Check(Cuda.cuLaunchKernel(k.Handle, (uint)blocks, 1, 1, (uint)k.Threads, 1, 1, 0, stream, pointers, null), $"lancement de {k.Name} ({blocks} blocs)");
        Profile?.End(this);
    }
}

public readonly record struct Arg(ulong Bits)
{
    public static implicit operator Arg(nint p) => new((ulong)p);
    public static implicit operator Arg(int v) => new((uint)v);
    public static implicit operator Arg(float v) => new(BitConverter.SingleToUInt32Bits(v));
}

/// <summary>Temps GPU par noyau, par événements horodatés (ralentit légèrement, réservé aux mesures).</summary>
public sealed class Profiler
{
    readonly List<(string Name, nint Start, nint End)> spans = [];
    readonly Stack<nint> free = new();
    nint start; string name = "";
    public Dictionary<string, (int Count, double Ms)> Totals { get; } = [];
    nint Event(Gpu g) => free.Count > 0 ? free.Pop() : g.NewEvent(true);
    internal void Begin(Gpu g, string n) { name = n; start = Event(g); g.Record(start); }
    internal void End(Gpu g) { var e = Event(g); g.Record(e); spans.Add((name, start, e)); }
    public void Collect(Gpu g)
    {
        g.Wait();
        foreach (var (n, s, e) in spans)
        {
            var (c, ms) = Totals.GetValueOrDefault(n);
            Totals[n] = (c + 1, ms + Gpu.Milliseconds(s, e));
            free.Push(s); free.Push(e);
        }
        spans.Clear();
    }
}
