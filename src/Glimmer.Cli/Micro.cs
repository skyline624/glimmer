using Glimmer;

/// <summary>Microbanc des produits matriciels en charge continue (données aléatoires, carte en régime de puissance).</summary>
static class Micro
{
    public static void Run(int[] tokens, int[] widths, int[] warps, int[] tiles, int[] stacks, double seconds)
    {
        var gpu = new Gpu(0);
        const long area = 2L << 30;
        nint w = gpu.Alloc(area), s = gpu.Alloc(64 << 20), z = gpu.Alloc(64 << 20), x = gpu.Alloc(512 * 19968), xs = gpu.Alloc(3 * Layout.ScaleBytes), sums = gpu.Alloc(3 * Layout.SumBytes), ratios = gpu.Alloc(78 * Layout.RatioBytes), y = gpu.Alloc(512L * 39936 * 4);
        var noise = new byte[64 << 20]; new Random(1).NextBytes(noise);
        for (long o = 0; o < area; o += noise.Length) gpu.Upload<byte>(w + (nint)o, noise);
        gpu.Upload<byte>(x, noise.AsSpan(0, 512 * 19968));
        gpu.Fill(s, 0x10001000, 16 << 20); gpu.Fill(z, 0x10001000, 16 << 20); gpu.Fill(ratios, 0x3f000000, 78 * 512); gpu.Fill(xs, 0x3a000000, 3 * 512); gpu.Fill(sums, 0x40004000, 3 * Layout.SumBytes / 4);
        nint a = gpu.NewEvent(true), b = gpu.NewEvent(true);
        foreach (int width in widths)
        foreach (int n in tokens)
        foreach (int tile in n == 1 ? [1] : tiles.Where(t => t <= Math.Max(8, n)))
        foreach (int warp in warps)
        foreach (int stack in n == 1 ? [1] : stacks)
        foreach (bool twice in n == 1 ? [false] : new[] { false, true })
        {
            Kernel k;
            int slabs = Layout.Slabs(width), rows = width == 6656 ? 39936 : 6656, per = warp * 16 * stack;
            if (rows % per != 0) continue;
            try { k = gpu.Load(n == 1 ? ProductKernels.Vector(width, warp) : ProductKernels.Matrix(width, tile, warp, stack, twice)); } catch (ArgumentException) { continue; }
            int blocks = rows / per * (n == 1 ? 1 : slabs), columns = (n + tile - 1) / tile;
            int copies = (int)(area / ((long)rows * width / 2)), launches = 0; double total = 0;
            for (int phase = 0; phase < 2; phase++) // montée en régime puis mesure
            {
                launches = 0; total = 0;
                while (total < seconds * 1000 * (phase == 0 ? 0.7 : 1))
                {
                    gpu.Record(a);
                    for (int i = 0; i < 64; i++, launches++)
                    {
                        nint wi = w + (nint)((long)(launches % copies) * rows * width / 2);
                        if (n == 1) gpu.Launch(k, blocks, wi, s, z, x, xs, ratios, sums, y); else gpu.Launch(k, blocks * columns, wi, s, z, x, xs, ratios, sums, y, width, columns, rows);
                    }
                    gpu.Record(b); gpu.Wait();
                    total += Gpu.Milliseconds(a, b);
                }
            }
            double ms = total / launches;
            Console.WriteLine($"{width,6} × {rows,6}, {n,4} jetons (tuile {tile,2}), {warp,2} warps × {stack}{(twice ? "d" : " ")} : {ms * 1000,8:F1} µs, {(double)rows * width / 256 * 131 / ms / 1e6,6:F0} Go/s de poids, {(double)rows * width * n / ms / 1e9,6:F1} Tmac/s, {k.Registers} registres");
        }
    }
}

/// <summary>Débit soutenu des Tensor Cores seuls, avec des opérandes aléatoires en registres : le plancher énergétique.</summary>
static class Peak
{
    public static void Run()
    {
        var gpu = new Gpu(0);
        nint y = gpu.Alloc(1 << 20); var noise = new byte[1 << 20]; new Random(1).NextBytes(noise); gpu.Upload<byte>(y, noise);
        nint a = gpu.NewEvent(true), b = gpu.NewEvent(true);
        foreach (int ops in new[] { 4, 32 })
        foreach (bool fp in new[] { false, true })
        {
            var p = new Asm("peak", 256);
            string o = p.Ptr(), it = p.Int(), at = p.At(o, p.Tid(), 128);
            var q = p.Regs("b32", 32); for (int i = 0; i < 32; i += 4) p.Op($"ld.global.v4.b32 {Asm.Set(q[i..(i + 4)])}, [{at}+{i * 4}]");
            if (fp) foreach (var r in q) p.Op($"and.b32 {r}, {r}, 0xbfffbfff");
            string t = fp ? "f32" : "s32"; var c = Enumerable.Range(0, 8).Select(_ => p.Regs(t, 4)).ToArray();
            foreach (var r in c.SelectMany(v => v)) p.Op($"mov.b32 {r}, 0");
            p.Loop("0", it, 1, n1 => { foreach (var r in q.Take(ops)) p.Op($"xor.b32 {r}, {r}, {n1}"); for (int u = 0; u < 32; u++) { var d = c[u % 8]; int i = u % 5 * 4, j = 20 + u % 6 * 2; p.Op(fp ? $"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {Asm.Set(d)}, {Asm.Set(q[i..(i + 4)])}, {Asm.Set(q[j..(j + 2)])}, {Asm.Set(d)}" : $"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {Asm.Set(d)}, {Asm.Set(q[i..(i + 4)])}, {Asm.Set(q[j..(j + 2)])}, {Asm.Set(d)}"); } });
            int o4 = 0; foreach (var r in c.SelectMany(v => v)) p.Op($"st.global.b32 [{at}+{4 * o4++}], {r}");
            var k = gpu.Load(p.Build());
            double ms = 0; int n = 0;
            for (int i = 0; i < 40; i++) { gpu.Record(a); for (int l = 0; l < 20; l++) gpu.Launch(k, 82 * 8, y, 2000); gpu.Record(b); gpu.Wait(); if (i >= 15) { ms += Gpu.Milliseconds(a, b); n += 20; } }
            Console.WriteLine($"{(fp ? "FP16" : "INT8")} soutenu (+{ops} opérations pour 32 mma) : {82.0 * 8 * 8 * 2000 * 32 * (fp ? 2048 : 4096) * n / ms / 1e9:F1} Tmac/s");
        }
    }
}

/// <summary>Coût d'un lancement : noyau répété (cache d'instructions chaud) ou alterné avec un autre (cache froid).</summary>
static class Latency
{
    public static void Run()
    {
        var gpu = new Gpu(0);
        nint big = gpu.Alloc(1L << 30); gpu.Fill(big, 0, 1L << 28);
        var norm = gpu.Load(StateKernels.Norm(6656, 3, 1e-5f)); var silu = gpu.Load(StateKernels.Swiglu(19968)); var vector = gpu.Load(ProductKernels.Vector(4096, 8)); var project = gpu.Load(AttentionKernels.Project(true));
        var matrix = gpu.Load(ProductKernels.Matrix(6656, 32, 16, 1));
        var attend = gpu.Load(AttentionKernels.Attend(true));
        nint p = big, o = big + (256 << 20); nint a = gpu.NewEvent(true), b = gpu.NewEvent(true);
        void Matrix() => gpu.Launch(matrix, 1, p, p, p, p, p, p, p, p + (512 << 20), 6656, 1, 256);
        var n0 = gpu.Load(StateKernels.Norm(6656, 0, 1e-5f)); var n1 = gpu.Load(StateKernels.Norm(6656, 1, 1e-5f));
        var nothing = new Asm("nothing", 256); var empty = gpu.Load(nothing.Build());
        foreach (var (name, k, launch) in new (string, Kernel, Action)[] { ("vide", empty, () => gpu.Launch(empty, 1)),
            ("norme", norm, () => gpu.Launch(norm, 1, o, p, p, p, o, o, o, o, p, 0)), ("norme 0", n0, () => gpu.Launch(n0, 1, o, p, p, p, o, o, o, o, p, 0)), ("norme 1", n1, () => gpu.Launch(n1, 1, o, p, p, p, o, o, o, o, p, 0)), ("swiglu", silu, () => gpu.Launch(silu, 3, p, o, o, o, o)),
            ("attention", attend, () => gpu.Launch(attend, 2, p, p, p, 1, p, p, o, o, o, o, 2048)),
            ("projection", project, () => gpu.Launch(project, 2, p, p, p, o, o, p, 1, p, p)), ("gemv 4096, 128 lignes", vector, () => gpu.Launch(vector, 1, p, p, p, p, p, p, p, p + (512 << 20))) })
        {
            double Time(int n, Action before)
            {
                double ms = 0;
                for (int i = 0; i < n; i++) { before(); gpu.Record(a); launch(); gpu.Record(b); gpu.Wait(); ms += Gpu.Milliseconds(a, b); }
                return ms / n * 1000;
            }
            double chain = 0;
            for (int i = 0; i < 4; i++) { launch(); gpu.Record(a); for (int j = 0; j < 500; j++) launch(); gpu.Record(b); gpu.Wait(); chain = Gpu.Milliseconds(a, b) / 500 * 1000; }
            nint graph = gpu.Capture(() => { for (int j = 0; j < 500; j++) launch(); }); double recorded = 0;
            for (int i = 0; i < 4; i++) { gpu.Record(a); gpu.LaunchGraph(graph); gpu.Record(b); gpu.Wait(); recorded = Gpu.Milliseconds(a, b) / 500 * 1000; }
            Console.WriteLine($"{name,-22} : en graphe {recorded:F1} µs, en chaîne {chain:F1} µs, chaud {Time(200, launch):F1} µs, froid {Time(200, Matrix):F1} µs, {k.Registers} registres");
        }
    }
}
