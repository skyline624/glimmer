using System.Collections.Concurrent;
using System.Diagnostics;

namespace Glimmer;

public sealed record Sampling(float Temperature = 1, float TopP = 0.95f, int TopK = 64, float MinP = 0, float Presence = 0, float Frequency = 0, int? Seed = null);

public readonly record struct Produced(int Token, float LogProbability, (int Token, float LogProbability)[] Top);

public enum Finish { None, Stop, Length, Cancelled, Error }

/// <summary>Demande de génération. OnToken est appelé sur le fil du moteur : il doit être bref et renvoie false pour arrêter.</summary>
public sealed class Request
{
    public required int[] Prompt { get; init; }
    /// <summary>Images de l'invite, par position : elles y occupent les jetons de Picture.Tokens.</summary>
    public IReadOnlyList<(int Start, Picture Picture)> Images { get; init; } = [];
    /// <summary>Longueurs du préfixe à garder en mémoire (fin des consignes système, etc.).</summary>
    public int[] Checkpoints { get; init; } = [];
    public int MaxTokens { get; init; } = int.MaxValue;
    public Sampling Sampling { get; init; } = new();
    public int TopLogprobs { get; init; }
    /// <summary>Demande sans suite prévue : son état final n'est gardé que si elle a été coupée par MaxTokens.</summary>
    public bool Transient { get; init; }
    public HashSet<int> StopTokens { get; init; } = [];
    public required Func<Produced, bool> OnToken { get; init; }
    public required Action<Finish, string?> OnEnd { get; init; }
    public CancellationToken Cancel { get; init; }

    public int CachedTokens { get; internal set; }
    public double WaitMs { get; internal set; }
    public double FirstTokenMs { get; internal set; }

    internal readonly long Arrival = Stopwatch.GetTimestamp();
    internal readonly List<int> Tokens = [];   // invite puis jetons produits
    internal ulong[] Hashes = [];              // empreinte de chaque préfixe
    internal int Produced;
    internal int Pending;                      // jetons de Tokens pas encore calculés
    internal Sequence? Sequence;
    internal Random Random = Random.Shared;
    internal Dictionary<int, int> Counts = [];

    /// <summary>Position de la première image pas encore encodée à partir de `from` ; tout ce qui précède peut être calculé.</summary>
    internal int Ready(int from)
    {
        foreach (var (start, picture) in Images) if (start + picture.Count > from && picture.Embeddings == null) return start;
        return int.MaxValue;
    }

    internal ReadOnlyMemory<float> Embedding(int position)
    {
        if (Tokens[position] >= 0) return default;
        foreach (var (start, picture) in Images)
            if (position >= start && position < start + picture.Count) return picture.Embeddings.AsMemory((position - start) * Engine.Width, Engine.Width);
        throw new InvalidOperationException("Jeton d'image sans image.");
    }
}

public sealed record SchedulerStats(int Active, int Waiting, int FreeUnits, int TotalUnits, int Snapshots, long PromptTokens, long CachedTokens, long GeneratedTokens, long Passes, long Preemptions, long Drafted, long Accepted, long Images, double BusySeconds);

/// <summary>Regroupement continu : à chaque passe, un jeton par conversation en génération, complété par des morceaux
/// d'invites. Les préfixes calculés sont gardés tant que la mémoire le permet.</summary>
public sealed class Scheduler : IDisposable
{
    sealed class Entry { public required Snapshot Snapshot; public required int[] Tokens; public required ulong Hash; public long Used; }

    readonly Engine engine;
    readonly int mixedBatch;
    readonly BlockingCollection<Request> incoming = [];
    readonly LinkedList<Request> waiting = new();
    readonly List<Request> active = [];
    readonly Queue<Picture> pictures = new();
    readonly Dictionary<(int, ulong), Entry> entries = [];
    readonly Thread thread;
    volatile bool stopping;
    long tick, prompts, cached, generated, passes, preemptions, busy, drafted, accepted, images;

    /// <param name="engine">Moteur, utilisé ensuite par le seul fil de l'ordonnanceur.</param>
    /// <param name="mixedBatch">Jetons par passe quand des conversations génèrent déjà : plus grand = invites plus
    /// rapides, plus petit = génération plus régulière.</param>
    public Scheduler(Engine engine, int mixedBatch = 192)
    {
        this.engine = engine;
        this.mixedBatch = Math.Clamp(mixedBatch, 1, Engine.MaxBatch);
        thread = new(Loop) { IsBackground = true, Name = "glimmer" };
        thread.Start();
    }

    public SchedulerStats Stats => new(active.Count, waiting.Count + incoming.Count, engine.FreeUnits, engine.TotalUnits, entries.Count, Volatile.Read(ref prompts), Volatile.Read(ref cached),
        Volatile.Read(ref generated), Volatile.Read(ref passes), Volatile.Read(ref preemptions), Volatile.Read(ref drafted), Volatile.Read(ref accepted), Volatile.Read(ref images), Stopwatch.GetElapsedTime(0, Volatile.Read(ref busy)).TotalSeconds);
    public Exception? Failure { get; private set; }

    public void Submit(Request r)
    {
        if (r.Prompt.Length == 0) throw new ArgumentException("Invite vide.");
        if (r.Prompt.Length >= engine.Options.MaxContext) throw new ArgumentException($"Invite de {r.Prompt.Length} jetons, au-delà du contexte maximal ({engine.Options.MaxContext}).");
        foreach (var (start, picture) in r.Images)
        {
            if (engine.Vision == null) throw new ArgumentException("Ce serveur est lancé sans encodeur d'image.");
            if (picture.Count > engine.Vision.MaxTokens || start < 0 || start + picture.Count >= r.Prompt.Length) throw new ArgumentException("Image hors limites.");
        }
        if (Failure != null || stopping) throw new InvalidOperationException("Moteur arrêté.");
        r.Tokens.AddRange(r.Prompt);
        if (r.Sampling.Seed is int seed) r.Random = new(seed);
        incoming.Add(r);
    }

    void Loop()
    {
        try
        {
            engine.Gpu.Use();
            while (!stopping)
            {
                if (active.Count == 0 && waiting.Count == 0) { if (!incoming.TryTake(out var first, 200)) continue; waiting.AddLast(first); }
                while (incoming.TryTake(out var r)) waiting.AddLast(r);
                foreach (var r in active.Where(r => r.Cancel.IsCancellationRequested).ToArray()) End(r, Finish.Cancelled);
                Admit();
                if (active.Count > 0) Pass(); else Thread.Sleep(1);
            }
        }
        catch (Exception e) { Failure = e; Console.Error.WriteLine(e); }
        string reason = Failure?.Message ?? "arrêt du moteur";
        foreach (var r in active.Concat(waiting).ToArray()) r.OnEnd(Finish.Error, reason);
        while (incoming.TryTake(out var r)) r.OnEnd(Finish.Error, reason);
    }

    // ---- Admission et préfixes ---------------------------------------------------------------------------------

    static ulong[] Hash(List<int> tokens)
    {
        var h = new ulong[tokens.Count + 1]; ulong v = 14695981039346656037;
        for (int i = 0; i < tokens.Count; i++) { v = (v ^ (uint)tokens[i]) * 1099511628211; v ^= v >> 29; h[i + 1] = v; }
        return h;
    }

    void Admit()
    {
        for (var node = waiting.First; node != null;)
        {
            var r = node.Value; var next = node.Next;
            if (r.Cancel.IsCancellationRequested) { waiting.Remove(node); r.OnEnd(Finish.Cancelled, null); node = next; continue; }
            if (active.Count >= engine.Options.Slots || engine.FreeSlots == 0) return;
            if (r.Hashes.Length != r.Tokens.Count + 1) r.Hashes = Hash(r.Tokens);
            var best = Longest(r);
            // Un préfixe plus long est en cours de calcul par une autre conversation : l'attendre évite de le refaire.
            int have = best?.Snapshot.Length ?? 0;
            if (active.Any(o => o.Sequence!.Length < Shared(o, r) && Shared(o, r) > have + 64)) { node = next; continue; }
            int missing = r.Tokens.Count - have, need = 4 * (missing / 64 + 2);
            // Mémoire pour l'invite et un peu de génération ; au-delà, on évince des préfixes puis des conversations.
            if (best != null) best.Used = ++tick;
            while (engine.FreeUnits < need && Evict(best)) { }
            if (engine.FreeUnits < Math.Min(need, engine.TotalUnits / 2) && active.Count > 0) return;
            waiting.Remove(node);
            r.Sequence = best != null ? engine.Restore(best.Snapshot) : engine.Create();
            r.Pending = missing;
            if (r.Produced == 0) { r.CachedTokens = have; r.WaitMs = Stopwatch.GetElapsedTime(r.Arrival).TotalMilliseconds; Interlocked.Add(ref cached, have); Interlocked.Add(ref prompts, r.Prompt.Length); }
            active.Add(r);
            // Une image déjà couverte par le préfixe réutilisé n'a pas besoin d'être encodée.
            foreach (var (start, picture) in r.Images) if (start + picture.Count > have && picture.Embeddings == null && !pictures.Contains(picture)) pictures.Enqueue(picture);
            node = next;
        }
    }

    /// <summary>Plus long point de reprise prévu par o qui est aussi un préfixe de r.</summary>
    static int Shared(Request o, Request r)
    {
        int best = 0;
        foreach (int c in o.Checkpoints) if (c > best && c < r.Tokens.Count && c < o.Hashes.Length && o.Hashes[c] == r.Hashes[c]) best = c;
        return best;
    }

    Entry? Longest(Request r)
    {
        Entry? best = null;
        foreach (var e in entries.Values)
        {
            int n = e.Tokens.Length;
            if (n < r.Tokens.Count && n > (best?.Tokens.Length ?? 0) && r.Hashes[n] == e.Hash && r.Tokens.Take(n).SequenceEqual(e.Tokens)) best = e;
        }
        return best;
    }

    void Keep(Request r)
    {
        int n = r.Sequence!.Length;
        if (n < 32) return;
        var tokens = r.Tokens.Take(n).ToArray();
        ulong hash = n < r.Hashes.Length ? r.Hashes[n] : Hash([.. tokens])[n];
        if (entries.TryGetValue((n, hash), out var known)) { known.Used = ++tick; return; }
        entries[(n, hash)] = new() { Snapshot = engine.Capture(r.Sequence), Tokens = tokens, Hash = hash, Used = ++tick };
    }

    bool Evict(Entry? except = null)
    {
        var oldest = entries.Where(e => e.Value != except).OrderBy(e => e.Value.Used).Select(e => ((int, ulong)?)e.Key).FirstOrDefault();
        if (oldest is not { } key) return false;
        engine.Drop(entries[key].Snapshot);
        entries.Remove(key);
        return true;
    }

    // ---- Passe ---------------------------------------------------------------------------------------------------

    readonly List<Step> steps = [];
    readonly List<(Request Request, int First, int[] Ideas)> outputs = [];

    void Pass()
    {
        long start = Stopwatch.GetTimestamp();
        // Mémoire : chaque conversation peut ouvrir une page par classe.
        while (engine.FreeUnits < 4 * active.Count + 4 * (Engine.MaxBatch / 64 + 1))
        {
            if (Evict()) continue;
            if (active.Count == 1) break;
            var victim = active[^1]; // la plus récente repasse en attente, ses jetons produits deviennent son invite
            active.RemoveAt(active.Count - 1);
            engine.Release(victim.Sequence!); victim.Sequence = null; victim.Hashes = [];
            waiting.AddFirst(victim); Interlocked.Increment(ref preemptions);
        }
        steps.Clear(); outputs.Clear();
        See();
        var ideas = Speculate();
        int generating = 0, results0 = 0;
        foreach (var r in active)
        {
            if (r.Pending != 1) continue;
            int[] next = ideas.GetValueOrDefault(r) ?? [];
            outputs.Add((r, results0, next)); results0 += 1 + next.Length; generating++;
            steps.Add(new(r.Sequence!, r.Tokens[^1], true));
            foreach (int t in next) steps.Add(new(r.Sequence!, t, true));
        }
        // Les tuiles de calcul font 64 jetons : on complète jusqu'à un multiple.
        int budget = generating == 0 ? Engine.MaxBatch : Math.Min(Engine.MaxBatch, Math.Max(mixedBatch, (steps.Count + 127) / 64 * 64));
        var ready = new List<Request>();
        foreach (var r in active)
        {
            if (r.Pending <= 1) continue;
            int from = r.Tokens.Count - r.Pending, count = Math.Min(budget - steps.Count, r.Pending);
            if (count <= 0) break;
            count = Math.Min(count, r.Ready(from) - from);
            if (count <= 0) continue; // son image n'est pas encore encodée
            foreach (int c in r.Checkpoints) if (c > from && c < from + count) { count = c - from; break; }
            bool last = count == r.Pending;
            for (int i = 0; i < count; i++) steps.Add(new(r.Sequence!, r.Tokens[from + i], last && i == count - 1, r.Embedding(from + i)));
            if (last) outputs.Add((r, results0++, [])); else r.Pending -= count;
            if (Array.IndexOf(r.Checkpoints, from + count) >= 0) ready.Add(r);
        }
        if (steps.Count == 0) return;
        var results = engine.Forward(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(steps));
        foreach (var r in ready) Keep(r);
        foreach (var (r, first, next) in outputs)
        {
            // Le modèle a calculé tout le bloc : on garde ses propres choix tant qu'ils suivent la proposition.
            var s = r.Sequence!; int begin = s.Length - next.Length;
            for (int i = 0; i <= next.Length; i++)
            {
                engine.Rewind(s, begin + i);
                bool going = Accept(r, results[first + i]);
                if (next.Length > 0 && i > 0) Interlocked.Increment(ref accepted);
                if (!going || i == next.Length || r.Tokens[^1] != next[i]) break;
                engine.Advance(s, 1);
            }
        }
        Interlocked.Increment(ref passes);
        Interlocked.Add(ref busy, Stopwatch.GetTimestamp() - start);
    }

    /// <summary>Avance l'encodage des images. Si des conversations génèrent, quelques couches par passe (environ 50 ms) ;
    /// sinon, d'une traite. Les images en attente sont encodées ensemble tant qu'elles tiennent dans un lot.</summary>
    void See()
    {
        if (engine.Vision is not { } vision) return;
        if (!vision.Busy)
        {
            // Les demandes interrompues n'ont plus besoin de leurs images.
            var wanted = active.SelectMany(r => r.Images).Select(i => i.Picture).ToHashSet();
            var batch = new List<Picture>(); int patches = 0;
            while (pictures.TryPeek(out var p))
            {
                if (wanted.Contains(p)) { if (patches + p.Patches > vision.Capacity) break; batch.Add(p); patches += p.Patches; }
                pictures.Dequeue();
            }
            if (batch.Count == 0) return;
            vision.Begin([.. batch]); Interlocked.Add(ref images, batch.Count);
        }
        vision.Advance(active.Any(r => r.Pending == 1) ? Math.Max(1, (int)Math.Round(24000.0 / vision.Patches)) : vision.Layers);
    }

    /// <summary>Propose des jetons pour les conversations en génération. La taille du bloc suit la charge (mesures :
    /// glimmer speculate) : au-delà de 16 conversations, le calcul est mieux employé à les servir directement.</summary>
    Dictionary<Request, int[]> Speculate()
    {
        var all = active.Where(r => r.Pending == 1).ToArray();
        if (engine.Drafter is not { } drafter || all.Length is 0 or > 16) return [];
        int length = active.Count > all.Length || all.Length > 4 ? 4 : all.Length == 1 ? 12 : 8;
        var usable = all.Where(r => engine.CanDraft(r.Sequence!) && r.MaxTokens - r.Produced > 1 && r.Sequence!.Length + length <= engine.Options.MaxContext).ToArray();
        if (usable.Length == 0) return [];
        var blocks = drafter.Propose(usable.Select(r => (r.Sequence!, r.Tokens[^1])).ToArray(), length);
        Interlocked.Add(ref drafted, usable.Length * (length - 1));
        return usable.Zip(blocks).ToDictionary(p => p.First, p => p.Second);
    }

    /// <summary>Choisit et transmet un jeton ; faux si la conversation est terminée.</summary>
    bool Accept(Request r, Candidates c)
    {
        int token = Sample(r, c, out float log);
        if (r.Produced++ == 0) r.FirstTokenMs = Stopwatch.GetElapsedTime(r.Arrival).TotalMilliseconds;
        Interlocked.Increment(ref generated);
        r.Tokens.Add(token); r.Pending = 1;
        if (r.Sampling.Presence != 0 || r.Sampling.Frequency != 0) r.Counts[token] = r.Counts.GetValueOrDefault(token) + 1;
        var top = r.TopLogprobs == 0 ? [] : c.Tokens.Take(r.TopLogprobs).Select((t, i) => (t, c.Logits[i] - c.LogSum)).ToArray();
        bool more;
        try { more = r.OnToken(new(token, log, top)); }
        catch (Exception e) { Console.Error.WriteLine(e); End(r, Finish.Error, e.Message); return false; }
        if (r.StopTokens.Contains(token) || !more) { End(r, Finish.Stop); return false; }
        if (r.Produced >= r.MaxTokens || r.Tokens.Count >= engine.Options.MaxContext) { End(r, Finish.Length); return false; }
        return true;
    }

    void End(Request r, Finish finish, string? error = null)
    {
        active.Remove(r);
        if (!r.Transient || finish == Finish.Length) Keep(r); // la suite de la conversation repartira d'ici
        engine.Release(r.Sequence!);
        r.Sequence = null;
        r.OnEnd(finish, error);
    }

    static int Sample(Request r, Candidates c, out float log)
    {
        var s = r.Sampling;
        int n = c.Tokens.Length, chosen = 0;
        float[] logits = c.Logits;
        int[] order = [];
        if (r.Counts.Count > 0)
        {
            logits = logits.Select((v, i) => r.Counts.TryGetValue(c.Tokens[i], out int k) ? v - s.Presence - s.Frequency * k : v).ToArray();
            order = Enumerable.Range(0, n).OrderByDescending(i => logits[i]).ToArray();
            logits = order.Select(i => logits[i]).ToArray();
        }
        if (s.Temperature > 0)
        {
            if (s.TopK > 0) n = Math.Min(n, s.TopK);
            Span<double> p = stackalloc double[n];
            double sum = 0;
            for (int i = 0; i < n; i++) sum += p[i] = Math.Exp((logits[i] - logits[0]) / s.Temperature);
            double kept = 0; int m = 0;
            while (m < n && (m == 0 || kept < s.TopP * sum && p[m] >= s.MinP * p[0])) kept += p[m++];
            double target = r.Random.NextDouble() * kept;
            while (chosen < m - 1 && (target -= p[chosen]) >= 0) chosen++;
        }
        int at = order.Length > 0 ? order[chosen] : chosen;
        log = c.Logits[at] - c.LogSum;
        return c.Tokens[at];
    }

    public void Dispose() { stopping = true; thread.Join(); }
}
