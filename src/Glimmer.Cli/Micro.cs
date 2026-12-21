using Glimmer;

/// <summary>Microbanc des produits matriciels, sans charger le modèle.</summary>
static class Micro
{
    public static void Run(int[] tokens, int[] widths, int[] warps, int[] parts)
    {
        var gpu = new Gpu(0);
        nint w = gpu.Alloc(6L << 30), s = gpu.Alloc(256 << 20), x = gpu.Alloc(512 * 19968), xs = gpu.Alloc(78 * 512 * 8), y = gpu.Alloc(512L * 39936 * 4);
        gpu.Fill(w, 0x5a3c71e2, (6L << 30) / 4); gpu.Fill(s, 0x10001000, (256 << 20) / 4); gpu.Fill(x, 0x7f13e02c, 512 * 19968 / 4); gpu.Fill(xs, 0x3a000000, 78 * 512 * 2);
        nint a = gpu.NewEvent(true), b = gpu.NewEvent(true);
        foreach (int width in widths)
        foreach (int n in tokens)
        foreach (int part in parts.Where(q => width / 256 % q == 0 && (q == 1 || width != 6656)))
        foreach (int tile in n == 1 ? [1] : new[] { 8, 16, 32, 64 }.Where(t => t >= Math.Min(n, 32) && t <= n))
        foreach (int warp in warps)
        {
            Kernel k;
            try { k = gpu.Load(n == 1 ? ProductKernels.Vector(width, warp, part) : ProductKernels.Matrix(width, tile, warp, part)); } catch (ArgumentException) { continue; }
            int rows = width == 6656 ? 39936 : 6656, blocks = rows / (warp * 16) * part, tiles = (n + tile - 1) / tile;
            var best = double.MaxValue;
            for (int r = 0; r < 12; r++)
            {
                gpu.Record(a);
                for (int i = 0; i < 4; i++) // matrices différentes, comme dans le modèle
                {
                    nint wi = w + (nint)((long)i * rows * width / 2);
                    if (n == 1) gpu.Launch(k, blocks, wi, s, x, xs, y, rows); else gpu.Launch(k, blocks * tiles, wi, s, x, xs, y, rows * part, width, tiles, rows);
                }
                gpu.Record(b); gpu.Wait();
                best = Math.Min(best, Gpu.Milliseconds(a, b) / 4);
            }
            double bytes = (double)rows * width / 256 * 132, macs = (double)rows * width * n;
            Console.WriteLine($"{width,6} × {rows,6}, {n,4} jetons (tuile {tile,2}), {warp,2} warps, {part} tranches : {best * 1000,8:F1} µs, {bytes / best / 1e6,6:F0} Go/s de poids, {macs / best / 1e9,6:F1} Tmac/s, {k.Registers} registres");
        }
        // Débit maximal des Tensor Cores : mma enchaînés, sans mémoire.
        var p = new Asm("peak", 256);
        string o = p.Ptr(), it = p.Int();
        var c = Enumerable.Range(0, 8).Select(_ => p.Regs("s32", 4)).ToArray(); var q = p.Regs("b32", 6);
        foreach (var r in c.SelectMany(v => v).Concat(q)) p.Op($"mov.b32 {r}, %tid.x");
        p.Loop("0", it, 1, _ => { for (int u = 0; u < 4; u++) foreach (var d in c) p.Op($"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {Asm.Set(d)}, {Asm.Set(q[..4])}, {Asm.Set(q[4..])}, {Asm.Set(d)}"); });
        string sum = p.Reg("s32"); p.Op($"mov.b32 {sum}, 0"); foreach (var r in c.SelectMany(v => v)) p.Op($"add.s32 {sum}, {sum}, {r}");
        p.Op($"st.global.s32 [{p.At(o, p.Tid(), 4)}], {sum}");
        var peak = gpu.Load(p.Build());
        gpu.Launch(peak, 82 * 8, y, 10); gpu.Record(a); gpu.Launch(peak, 82 * 8, y, 2000); gpu.Record(b); gpu.Wait();
        Console.WriteLine($"plafond des Tensor Cores INT8 : {82.0 * 8 * 8 * 2000 * 32 * 4096 / Gpu.Milliseconds(a, b) / 1e9:F1} Tmac/s");
    }
}
