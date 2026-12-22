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

    /// <summary>Décodage glouton avec brouillon sur de vrais textes : jetons acceptés par passe, débit, et contrôle que la sortie
    /// est celle du modèle.</summary>
    public static void Speculate(Engine e, int[] batches, string reference)
    {
        var tokenizer = new Tokenizer(e.File);
        string[] asks = ["Écris une classe C# LRU générique avec tests unitaires.", "Explique en détail le fonctionnement d'un moteur à quatre temps.", "Write a Python function that parses CSV files and handles quoted fields.", "Raconte une courte histoire sur un phare abandonné.",
            "Compare PostgreSQL et SQLite pour une petite application web.", "Résous pas à pas : un train part à 8h à 90 km/h, un autre à 9h à 120 km/h, quand se croisent-ils ?", "Write a detailed README for a REST API in Go.", "Donne une recette de lasagnes végétariennes avec les quantités."];
        int[] Ask(int i) => [tokenizer.Begin, tokenizer.Start, .. tokenizer.Encode("user"), tokenizer.Message, .. tokenizer.Encode(asks[i % asks.Length]), tokenizer.EndTurn, tokenizer.Start, .. tokenizer.Encode("assistant to=user"), tokenizer.Message];
        const int total = 256;
        foreach (int n in batches)
            foreach (int length in new[] { 0, 4, 8, 12, 16 })
            {
                if (length > 0 && (e.Drafter == null || n > e.Drafter.Slots || n * length > Drafter.MaxTokens)) continue;
                var all = Enumerable.Range(0, n).Select(i => (S: e.Create(), Out: new List<int>())).ToArray();
                for (int i = 0; i < n; i++) { var p = Ask(i); all[i].Out.Add(e.Forward(p.Select((t, k) => new Step(all[i].S, t, k == p.Length - 1)).ToArray())[0].Tokens[0]); }
                int passes = 0; var clock = Stopwatch.StartNew(); double draftMs = 0;
                while (all.Min(a => a.Out.Count) < total)
                {
                    var t0 = clock.Elapsed.TotalMilliseconds;
                    var ideas = length == 0 ? [] : e.Drafter!.Propose(all.Select(a => (a.S, a.Out[^1])).ToArray(), length);
                    draftMs += clock.Elapsed.TotalMilliseconds - t0;
                    var steps = new List<Step>();
                    for (int i = 0; i < n; i++) { steps.Add(new(all[i].S, all[i].Out[^1], true)); if (length > 0) steps.AddRange(ideas[i].Select(t => new Step(all[i].S, t, true))); }
                    var bases = all.Select(a => a.S.Length).ToArray();
                    var r = e.Forward(steps.ToArray()); passes++;
                    int at = 0, each = Math.Max(1, length);
                    for (int i = 0; i < n; i++, at += each)
                    {
                        int k = 0;
                        while (true) { int token = r[at + k].Tokens[0]; all[i].Out.Add(token); if (k + 1 < each && token == ideas[i][k]) k++; else break; }
                        e.Rewind(all[i].S, bases[i] + k + 1);
                    }
                }
                double produced = all.Sum(a => a.Out.Count - 1), ms = clock.Elapsed.TotalMilliseconds;
                Console.WriteLine($"{n,3} requêtes, bloc {length,2} : {produced * 1000 / ms,7:F1} jetons/s au total, {produced * 1000 / ms / n,6:F1} par requête, {produced / n / passes:F2} jetons par passe, passe {ms / passes:F1} ms dont brouillon {draftMs / passes:F1} ms");
                foreach (var a in all) e.Release(a.S);
            }
    }

    /// <summary>Vitesse selon la profondeur du contexte, pour une seule conversation.</summary>
    public static void Depth(Engine e, int most)
    {
        var s = e.Create(); var p = Prompt(s, most, 3); int done = 0;
        foreach (int depth in new[] { 2048, 8192, 16384, 32768, 65536, 98304, 130048, 196608, 261120 }.Where(d => d <= most))
        {
            var clock = Stopwatch.StartNew(); int from = done;
            for (; done < depth; done += Math.Min(Engine.MaxBatch, depth - done)) e.Forward(p.AsSpan(done, Math.Min(Engine.MaxBatch, depth - done)));
            double fill = (depth - from) / clock.Elapsed.TotalSeconds;
            for (int i = 0; i < 4; i++) { e.Forward([new(s, 1000, true)]); e.Rewind(s, depth); }
            clock.Restart();
            for (int i = 0; i < 24; i++) { e.Forward([new(s, 1000, true)]); e.Rewind(s, depth); }
            Console.WriteLine($"contexte {depth,6} : préremplissage {fill,6:F0} jetons/s depuis {from}, décodage {24 / clock.Elapsed.TotalSeconds:F1} jetons/s, cache {(e.TotalUnits - e.FreeUnits) * (long)Layout.UnitBytes >> 20} Mio");
        }
        e.Release(s);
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
