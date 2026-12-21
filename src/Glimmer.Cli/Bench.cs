using System.Diagnostics;
using Glimmer;

/// <summary>Débits réels du moteur : préremplissage, puis décodage pour un nombre croissant de conversations.</summary>
static class Bench
{
    static Step[] Prompt(Sequence s, int count, int seed) { var r = new Random(seed); return Enumerable.Range(0, count).Select(i => new Step(s, r.Next(1000, 150000), i == count - 1)).ToArray(); }

    static void Fill(Engine e, Sequence s, int count, int seed)
    {
        var p = Prompt(s, count, seed);
        for (int o = 0; o < p.Length; o += Engine.MaxBatch) e.Forward(p.AsSpan(o, Math.Min(Engine.MaxBatch, p.Length - o)));
    }

    public static void Run(Engine e, int[] batches, int context, int steps, bool profile)
    {
        foreach (int length in new[] { 512, 2048, 8192 })
        {
            var s = e.Create(); var clock = Stopwatch.StartNew();
            Fill(e, s, length, 1);
            Console.WriteLine($"préremplissage {length,5} : {length / clock.Elapsed.TotalSeconds,7:F0} jetons/s ({clock.Elapsed.TotalMilliseconds:F0} ms)");
            e.Release(s);
        }
        if (profile) Profile(e, "préremplissage 512", () => { var s = e.Create(); Fill(e, s, 512, 1); e.Release(s); }, 4, 512);
        foreach (int n in batches)
        {
            var all = Enumerable.Range(0, n).Select(i => { var s = e.Create(); Fill(e, s, context, i); return s; }).ToArray();
            var tokens = Enumerable.Repeat(1000, n).ToArray();
            void Decode() { var r = e.Forward(all.Select((s, i) => new Step(s, tokens[i], true)).ToArray()); for (int i = 0; i < n; i++) tokens[i] = r[i].Tokens[0]; }
            for (int i = 0; i < 4; i++) Decode();
            var times = new double[steps]; var clock = Stopwatch.StartNew(); double before = Process.GetCurrentProcess().TotalProcessorTime.TotalMilliseconds;
            for (int i = 0; i < steps; i++) { double t = clock.Elapsed.TotalMilliseconds; Decode(); times[i] = clock.Elapsed.TotalMilliseconds - t; }
            double total = clock.Elapsed.TotalMilliseconds, cpu = Process.GetCurrentProcess().TotalProcessorTime.TotalMilliseconds - before;
            Array.Sort(times);
            Console.WriteLine($"décodage {n,4} requêtes : {n * steps * 1000 / total,7:F1} jetons/s au total, {steps * 1000 / total,5:F1} par requête, p50 {times[steps / 2]:F2} ms, p95 {times[steps * 95 / 100]:F2} ms, CPU {cpu / total:F2} cœur");
            if (profile) Profile(e, $"décodage {n}", Decode, 8, n);
            foreach (var s in all) e.Release(s);
        }
    }

    /// <summary>Compare les découpages dans le modèle, en alternance, carte chaude : temps par matrice et total.</summary>
    public static void Tune(Engine e, int[] batches, double seconds)
    {
        var options = new[] { (8, 8, 2), (8, 8, 1), (16, 8, 1), (16, 16, 1), (16, 8, 2), (32, 8, 1), (32, 16, 1), (32, 8, 2), (32, 16, 2), (64, 8, 1), (64, 16, 1), (64, 8, 2) };
        foreach (int n in batches)
        {
            var all = Enumerable.Range(0, n > 128 ? 1 : n).Select(i => { var s = e.Create(); Fill(e, s, 64, i); return s; }).ToArray();
            Step[] Batch() => n > 128 ? Prompt(all[0], n, 7) : all.Select(s => new Step(s, 1000, true)).ToArray();
            var usable = options.Where(o => o.Item1 <= Math.Max(8, 2 * n) && o.Item1 * 8 >= Math.Min(n, 64)).ToArray();
            var times = usable.ToDictionary(o => o, _ => new Dictionary<string, List<double>>());
            for (int round = 0; round < 4; round++)
                foreach (var o in usable)
                {
                    e.Override = o; e.Forward(Batch());
                    var p = e.Gpu.Profile = new(); var clock = Stopwatch.StartNew(); int passes = 0;
                    while (clock.Elapsed.TotalSeconds < seconds) { e.Forward(Batch()); passes++; p.Collect(e.Gpu); }
                    e.Gpu.Profile = null;
                    if (round == 0) continue; // chauffe
                    void Add(string key, double ms) { if (!times[o].TryGetValue(key, out var l)) times[o][key] = l = []; l.Add(ms / passes); }
                    foreach (var g in p.Totals.Where(k => k.Key.StartsWith("gemm")).GroupBy(k => k.Key.Split('_')[1])) Add(g.Key, g.Sum(v => v.Value.Ms));
                    Add("total", p.Totals.Values.Sum(v => v.Ms));
                }
            e.Override = null;
            foreach (var (o, t) in times.OrderBy(v => v.Value["total"].Average()))
                Console.WriteLine($"{n,4} jetons, tuile {o.Item1,2}, {o.Item2,2} warps × {o.Item3} : " + string.Join(", ", t.OrderBy(v => v.Key).Select(v => $"{v.Key} {v.Value.Average():F2}")) + " ms");
            foreach (var s in all) e.Release(s);
        }
    }

    static void Profile(Engine e, string title, Action run, int times, int tokens)
    {
        var p = e.Gpu.Profile = new();
        for (int i = 0; i < times; i++) { run(); p.Collect(e.Gpu); }
        e.Gpu.Profile = null;
        double all = p.Totals.Values.Sum(v => v.Ms) / times;
        Console.WriteLine($"  profil {title} : {all:F2} ms de noyaux par passe");
        foreach (var (k, (c, ms)) in p.Totals.OrderByDescending(v => v.Value.Ms)) Console.WriteLine($"    {k,-20} {ms / times,8:F3} ms  {100 * ms / times / all,5:F1} %  {c / times,4} lancements  {1000 * ms / c,7:F1} µs");
    }
}
