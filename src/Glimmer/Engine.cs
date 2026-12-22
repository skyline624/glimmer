namespace Glimmer;

/// <summary>Conversation présente dans le cache d'attention. Units[classe][page] : unité mémoire, ou -1 si hors fenêtre.</summary>
public sealed class Sequence
{
    internal Sequence(int slot) => Slot = slot;
    public int Slot { get; }
    public int Length { get; internal set; }
    internal int DraftSlot { get; set; } = -1;
    /// <summary>Première position connue du brouillon.</summary>
    internal int DraftFrom { get; set; }
    internal List<int>[] Units { get; } = [[], [], [], []];
}

/// <summary>État figé du cache après un préfixe, réutilisable par d'autres conversations.</summary>
public sealed class Snapshot
{
    public required int Length { get; init; }
    internal int[][] Units { get; init; } = [];
}

/// <summary>Entrée quantifiée des produits matriciels (voir Layout).</summary>
public readonly record struct Activations(nint X, nint Scales, nint Ratios, nint Sums);

/// <summary>Embedding : vecteur d'entrée d'un jeton d'image, qui remplace celui de Token.</summary>
public readonly record struct Step(Sequence Sequence, int Token, bool Logits, ReadOnlyMemory<float> Embedding = default);

/// <summary>Meilleurs candidats d'une position, triés par logit décroissant ; LogSum normalise en log-probabilités.</summary>
public sealed record Candidates(int[] Tokens, float[] Logits, float LogSum);

public sealed record EngineOptions
{
    /// <summary>Conversations simultanées et positions maximum par conversation.</summary>
    public int Slots { get; init; } = 128;
    public int MaxContext { get; init; } = 131072;
    /// <summary>Mémoire laissée libre sur la carte (Mio).</summary>
    public int MarginMb { get; init; } = 400;
    /// <summary>Limite le cache d'attention (Mio) ; 0 = toute la mémoire restante.</summary>
    public int CacheMb { get; init; }
    /// <summary>Fichier du brouillon spéculatif, et conversations qui peuvent l'utiliser en même temps.</summary>
    public string? DraftPath { get; init; }
    public int DraftSlots { get; init; } = 16;
    /// <summary>Fichier de l'encodeur d'image, et jetons au plus par image.</summary>
    public string? VisionPath { get; init; }
    public int ImageTokens { get; init; } = 4096;
}

/// <summary>Modèle Muse-Glimmer complet sur une carte. Forward calcule un lot de jetons appartenant à des conversations
/// quelconques, en préremplissage comme en décodage.</summary>
public sealed unsafe class Engine : IDisposable
{
    public const int Width = 6656, Ffn = 19968, Layers = 52, Window = 2048, MaxBatch = Layout.MaxBatch, LogitRows = 64, SplitBlocks = 82;
    readonly record struct Layer(Matrix Qkv, Matrix O, Matrix Up, Matrix Down, nint AttnNorm, nint AttnPost, nint FfnNorm, nint FfnPost, nint QNorm, nint KNorm, bool Local, int Class, int Inner);

    readonly Gguf file;
    readonly GgufTensor embedding;
    readonly Layer[] layers = new Layer[Layers];
    readonly Matrix output;
    readonly nint outputNorm;
    readonly nint h, y, x, xs, ratios, sums, q, rows, identity, select, table, angles, top, pool, partial;
    readonly nint hostH, hostRows, hostSelect, hostTop, hostTable;
    readonly Dictionary<(int Width, int Tile), (Kernel Kernel, int Rows)> products = [];
    readonly Dictionary<(int, int, int, int), Kernel> compiled = [];
    readonly Kernel[] norms;
    readonly Kernel swiglu, projectLocal, projectGlobal, attendLocal, attendGlobal, attendSplit, attendJoin, topKernel;
    readonly int tableStride, vocab, headPitch;
    readonly Stack<int> freeUnits = new();
    readonly int[] references;
    readonly Stack<int> freeSlots = new();
    readonly HashSet<int> dirty = [];

    public Gpu Gpu { get; }
    public Gguf File => file;
    public EngineOptions Options { get; }
    public int TotalUnits => references.Length;
    public int FreeUnits => freeUnits.Count;
    public int Vocabulary => vocab;
    public Drafter? Drafter { get; }
    public Vision? Vision { get; }
    internal int HeadPitch => headPitch;
    internal Activations Inputs => new(x, xs, ratios, sums);
    internal nint Outputs => y;
    internal nint Queries => q;
    internal nint Identity => identity;
    internal nint Angles => angles;

    public Engine(string path, int device, EngineOptions options)
    {
        Options = options;
        Gpu = new(device);
        file = new(path);
        if ((string)file.Metadata["general.architecture"] != "muse-glimmer") throw new InvalidDataException("Architecture muse-glimmer attendue.");
        embedding = file["token_embd.weight"];
        vocab = embedding.Rows;
        var loader = new WeightLoader(Gpu, file);
        int global = 0, local = 0;
        for (int i = 0; i < Layers; i++)
        {
            string b = $"blk.{i}.";
            bool isLocal = i % 4 != 3;
            int index = isLocal ? local++ : global++;
            layers[i] = new(
                loader.Load(b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight", b + "attn_gate.weight"), loader.Load(b + "attn_output.weight"),
                loader.Load(b + "ffn_gate.weight", b + "ffn_up.weight"), loader.Load(b + "ffn_down.weight"),
                loader.Vector(b + "attn_norm.weight"), loader.Vector(b + "post_attention_norm.weight"), loader.Vector(b + "ffn_norm.weight"), loader.Vector(b + "post_ffw_norm.weight"),
                loader.Vector(b + "attn_q_norm.weight"), loader.Vector(b + "attn_k_norm.weight"),
                isLocal, isLocal ? 1 + index / Layout.UnitLayers : 0, index % Layout.UnitLayers);
        }
        output = loader.Load("output.weight"); // lignes complétées à un multiple de 256
        outputNorm = loader.Vector("output_norm.weight");
        headPitch = (vocab + 255) / 256 * 256;

        float eps = file.Number("muse-glimmer.attention.layer_norm_rms_epsilon");
        norms = Enumerable.Range(0, 4).Select(parts => Gpu.Load(StateKernels.Norm(Width, parts, eps))).ToArray();
        swiglu = Gpu.Load(StateKernels.Swiglu(Ffn));
        projectLocal = Gpu.Load(AttentionKernels.Project(true));
        projectGlobal = Gpu.Load(AttentionKernels.Project(false));
        attendLocal = Gpu.Load(AttentionKernels.Attend(true));
        attendGlobal = Gpu.Load(AttentionKernels.Attend(false));
        attendSplit = Gpu.Load(AttentionKernels.Attend(false, split: true));
        attendJoin = Gpu.Load(AttentionKernels.Join());
        partial = Gpu.Alloc((long)SplitBlocks * AttentionKernels.PartBytes);
        topKernel = Gpu.Load(StateKernels.Top(vocab, headPitch, file.Number("muse-glimmer.logit_scale"), file.Number("muse-glimmer.final_logit_softcapping"), 64));
        foreach (int width in options.DraftPath == null ? new[] { Width, 4096, Ffn } : [Width, 4096, Ffn, 5 * Width])
        {
            products[(width, 1)] = (Gpu.Load(ProductKernels.Vector(width, 8)), 128);
            foreach (int n in new[] { 8, 16, 32, 64 }) products[(width, n)] = Compiled(width, n, n >= 32 ? 16 : 8, n == 8 ? 2 : 1);
        }

        h = Gpu.Alloc((long)MaxBatch * Width * 4); hostH = Gpu.AllocHost((long)MaxBatch * Width * 4);
        y = Gpu.Alloc((long)MaxBatch * Ffn * 4); // sorties FP16 : au plus deux fois Ffn lignes, ou LogitRows × vocabulaire
        x = Gpu.Alloc((long)MaxBatch * Ffn);
        xs = Gpu.Alloc(3 * Layout.ScaleBytes);
        ratios = Gpu.Alloc(Ffn / 256 * Layout.RatioBytes);
        sums = Gpu.Alloc(3 * Layout.SumBytes); Gpu.Fill(sums, 0, 3 * Layout.SumBytes / 4); // groupes absents : toujours nuls
        q = Gpu.Alloc((long)MaxBatch * 2 * AttentionKernels.QueryBytes);
        rows = Gpu.Alloc(MaxBatch * 8); hostRows = Gpu.AllocHost(MaxBatch * 8);
        identity = Gpu.Alloc(MaxBatch * 4); Gpu.Upload<int>(identity, Enumerable.Range(0, MaxBatch).ToArray());
        select = Gpu.Alloc(MaxBatch * 4); hostSelect = Gpu.AllocHost(MaxBatch * 4);
        top = Gpu.Alloc((long)MaxBatch * StateKernels.CandidateStride); hostTop = Gpu.AllocHost((long)MaxBatch * StateKernels.CandidateStride);
        tableStride = (options.MaxContext + Layout.LocalPage - 1) / Layout.LocalPage;
        table = Gpu.Alloc(4L * options.Slots * tableStride * 4); hostTable = Gpu.AllocHost(4L * options.Slots * tableStride * 4);
        angles = Gpu.Alloc((long)options.MaxContext * 128 * 4);
        Gpu.Upload<float>(angles, Rotations(options.MaxContext, file.Number("muse-glimmer.rope.freq_base_swa")));

        if (options.DraftPath != null) Drafter = new(this, options.DraftPath, options.DraftSlots);
        if (options.VisionPath != null) Vision = new(Gpu, options.VisionPath, options.ImageTokens);
        long cache = Gpu.FreeBytes - ((long)options.MarginMb << 20);
        if (options.CacheMb > 0) cache = Math.Min(cache, (long)options.CacheMb << 20);
        int units = (int)(cache / Layout.UnitBytes);
        if (units < 4) throw new InvalidOperationException("Mémoire insuffisante pour le cache d'attention.");
        pool = Gpu.Alloc((long)units * Layout.UnitBytes);
        references = new int[units];
        for (int i = units - 1; i >= 0; i--) freeUnits.Push(i);
        for (int i = options.Slots - 1; i >= 0; i--) freeSlots.Push(i);
    }

    static float[] Rotations(int positions, double theta)
    {
        var a = new float[positions * 128];
        Parallel.For(0, positions, p =>
        {
            for (int i = 0; i < 64; i++)
            {
                var (s, c) = Math.SinCos(p * Math.Pow(theta, -2.0 * i / 128));
                a[p * 128 + 2 * i] = (float)c; a[p * 128 + 2 * i + 1] = (float)s;
            }
        });
        return a;
    }

    // ---- Cache d'attention -------------------------------------------------------------------------------------

    public Sequence Create() { var s = Blank(); Drafter?.Attach(s); return s; }
    Sequence Blank() => freeSlots.Count > 0 ? new(freeSlots.Pop()) : throw new InvalidOperationException("Plus d'emplacement libre.");
    public int FreeSlots => freeSlots.Count;

    public void Release(Sequence s)
    {
        foreach (var list in s.Units) { foreach (int u in list) Drop(u); list.Clear(); }
        s.Length = 0;
        Drafter?.Detach(s);
        freeSlots.Push(s.Slot);
    }

    /// <summary>Fige l'état courant sans copie : la conversation d'origine n'écrit qu'au-delà de cette longueur.</summary>
    public Snapshot Capture(Sequence s)
    {
        var units = s.Units.Select((u, c) => u.Take((s.Length + Positions(c) - 1) / Positions(c)).ToArray()).ToArray(); // sans les pages réservées d'avance
        foreach (var list in units) foreach (int u in list) if (u >= 0) references[u]++;
        return new() { Length = s.Length, Units = units };
    }

    public void Drop(Snapshot s) { foreach (var list in s.Units) foreach (int u in list) Drop(u); }

    /// <summary>Unités à copier pour repartir d'un instantané (dernières pages incomplètes).</summary>
    public static int RestoreCost(Snapshot s) => Enumerable.Range(0, 4).Count(c => s.Length % Positions(c) != 0);

    /// <summary>Nouvelle conversation reprenant un instantané. Les pages pleines sont partagées, les incomplètes copiées.</summary>
    public Sequence Restore(Snapshot from)
    {
        if (freeUnits.Count < RestoreCost(from)) throw new InvalidOperationException("Cache d'attention plein.");
        var s = Blank();
        for (int c = 0; c < 4; c++)
        {
            for (int p = 0; p < from.Units[c].Length; p++)
            {
                int unit = from.Units[c][p];
                if (unit >= 0 && p == from.Units[c].Length - 1 && from.Length % Positions(c) != 0)
                {
                    int copy = freeUnits.Pop();
                    references[copy] = 1;
                    Gpu.Copy(pool + (nint)((long)copy * Layout.UnitBytes), pool + (nint)((long)unit * Layout.UnitBytes), Layout.UnitBytes);
                    unit = copy;
                }
                else if (unit >= 0) references[unit]++;
                s.Units[c].Add(unit);
                ((int*)hostTable)[(c * Options.Slots + s.Slot) * tableStride + p] = Math.Max(unit, 0);
            }
            dirty.Add(c * Options.Slots + s.Slot);
        }
        s.Length = from.Length;
        Drafter?.Attach(s);
        return s;
    }

    void Drop(int unit) { if (unit >= 0 && --references[unit] == 0) freeUnits.Push(unit); }

    /// <summary>Unités à réserver pour ajouter `count` jetons.</summary>
    public int UnitsNeeded(Sequence s, int count) => Enumerable.Range(0, 4).Sum(c => (s.Length + count + Positions(c) - 1) / Positions(c) - s.Units[c].Count);
    static int Positions(int unitClass) => unitClass == 0 ? Layout.GlobalPage : Layout.LocalPage;

    void Reserve(Sequence s, int length)
    {
        if (length > Options.MaxContext) throw new InvalidOperationException("Contexte maximal dépassé.");
        for (int c = 0; c < 4; c++)
            while (s.Units[c].Count * Positions(c) < length)
            {
                if (!freeUnits.TryPop(out int unit)) throw new InvalidOperationException("Cache d'attention plein.");
                references[unit] = 1;
                ((int*)hostTable)[(c * Options.Slots + s.Slot) * tableStride + s.Units[c].Count] = unit;
                s.Units[c].Add(unit);
                dirty.Add(c * Options.Slots + s.Slot);
            }
    }

    /// <summary>Oublie les derniers jetons calculés (propositions refusées), dans la limite d'un bloc de brouillon.</summary>
    public void Rewind(Sequence s, int length)
    {
        if (length > s.Length || length < s.Length - 16) throw new ArgumentOutOfRangeException(nameof(length));
        s.Length = length;
    }

    /// <summary>Confirme des jetons déjà calculés après un Rewind.</summary>
    internal void Advance(Sequence s, int count) => s.Length += count;
    public bool CanDraft(Sequence s) => s.DraftSlot >= 0;

    /// <summary>Rend les pages locales sorties de la fenêtre.</summary>
    void Trim(Sequence s)
    {
        int gone = Math.Max(0, s.Length + 1 - Window - 16) / Layout.LocalPage;
        for (int c = 1; c < 4; c++)
            for (int p = gone - 1; p >= 0 && s.Units[c][p] >= 0; p--) { Drop(s.Units[c][p]); s.Units[c][p] = -1; }
    }

    // ---- Calcul ------------------------------------------------------------------------------------------------

    /// <summary>Réglage : impose un découpage des produits (jetons, warps, tuiles de lignes par warp).</summary>
    public (int Tokens, int Warps, int Stack)? Override { get; set; }

    (Kernel, int) Compiled(int width, int tokens, int warps, int stack)
    {
        if (!compiled.TryGetValue((width, tokens, warps, stack), out var k))
            k = compiled[(width, tokens, warps, stack)] = Gpu.Load(ProductKernels.Matrix(width, tokens, warps, stack));
        return (k, warps * stack * 16);
    }

    /// <summary>Tuile de jetons la mieux remplie (réglages du microbanc : glimmer micro).</summary>
    static int Tile(int n) => n == 1 ? 1 : n <= 8 ? 8 : n <= 16 ? 16 : n <= 32 ? 32 : 64;

    /// <summary>y = matrice × activations, sous la forme [jeton][tranche][lignes] : les tranches restent à additionner.</summary>
    void Multiply(Matrix m, int tokens, int rows) => Multiply(m, tokens, rows, Inputs, y);

    internal void Multiply(Matrix m, int tokens, int rows, Activations a, nint into)
    {
        int size = Tile(tokens);
        var (k, per) = products[(m.Columns, size)];
        if (Override is { } o && tokens > 1) { size = o.Tokens; (k, per) = Compiled(m.Columns, o.Tokens, o.Warps, o.Stack); }
        int columns = (tokens + size - 1) / size;
        int blocks = (m.Rows + per - 1) / per;
        if (size == 1) Gpu.Launch(k, blocks, m.Weights, m.Scales, m.Zeros, a.X, a.Scales, a.Ratios, a.Sums, into);
        else Gpu.Launch(k, blocks * columns * Layout.Slabs(m.Columns), m.Weights, m.Scales, m.Zeros, a.X, a.Scales, a.Ratios, a.Sums, into, m.Columns, columns, rows);
    }

    /// <summary>Ajoute la sortie y (somme de `slabs` tranches) au résidu, puis normalise et quantifie l'entrée suivante.</summary>
    void Next(int count, int slabs, nint post, nint pre, nint which) => Gpu.Launch(norms[slabs], count, h, y, post, pre, x, xs, ratios, sums, which, slabs * Width);

    /// <summary>Embedding brut d'un jeton, lu en mémoire centrale.</summary>
    internal void Embedding(int token, Span<float> row) => Q4K.Row(file.Pointer(embedding) + (long)token * (Width / 256) * Q4K.Bytes, row);

    void Embed(ReadOnlySpan<Step> steps)
    {
        var tokens = new int[steps.Length]; var images = new ReadOnlyMemory<float>[steps.Length];
        for (int i = 0; i < tokens.Length; i++) tokens[i] = !(images[i] = steps[i].Embedding).IsEmpty || (uint)steps[i].Token < (uint)vocab ? steps[i].Token : throw new ArgumentOutOfRangeException(nameof(steps), "Jeton hors vocabulaire.");
        float eps = file.Number("muse-glimmer.attention.layer_norm_rms_epsilon");
        void One(int i)
        {
            var row = new Span<float>((float*)hostH + (long)i * Width, Width);
            if (images[i].IsEmpty) Embedding(tokens[i], row); else images[i].Span.CopyTo(row);
            double sum = 0;
            foreach (float v in row) sum += v * v;
            float scale = (float)(1 / Math.Sqrt(sum / Width + eps));
            foreach (ref float v in row) v *= scale;
        }
        if (tokens.Length < 8) for (int i = 0; i < tokens.Length; i++) One(i); else Parallel.For(0, tokens.Length, One);
    }

    const int MaxGraphs = 24;
    readonly Dictionary<(int Tokens, bool Draft, int Parts), (nint Graph, int Uses, long Last)> graphs = [];
    long turn;

    /// <summary>Les couches ne dépendent que du nombre de jetons : une taille répétée est enregistrée comme graphe, ce qui
    /// supprime l'attente entre noyaux et le coût CPU des lancements. Chaque graphe occupe de la mémoire sur la carte,
    /// leur nombre est donc limité.</summary>
    void Run(int n, int logits, bool draft, int parts)
    {
        if (Gpu.Profile != null || Override != null) { Body(n, draft, parts); Head(n, logits, draft); return; }
        var (graph, uses, _) = graphs.GetValueOrDefault((n, draft, parts));
        if (graph == 0 && ++uses >= 4)
        {
            if (graphs.Count(g => g.Value.Graph != 0) >= MaxGraphs)
            {
                var oldest = graphs.Where(g => g.Value.Graph != 0).MinBy(g => g.Value.Last).Key;
                Gpu.FreeGraph(graphs[oldest].Graph);
                graphs.Remove(oldest);
            }
            graph = Gpu.Capture(() => Body(n, draft, parts));
        }
        graphs[(n, draft, parts)] = (graph, uses, ++turn);
        if (graph != 0) Gpu.LaunchGraph(graph); else Body(n, draft, parts);
        Head(n, logits, draft);
    }

    void Body(int n, bool draft, int parts)
    {
        Next(n, 0, 0, layers[0].AttnNorm, identity);
        for (int i = 0; i < Layers; i++)
        {
            var l = layers[i];
            if (draft && Array.IndexOf(Drafter!.Taps, i) is >= 0 and var tap) Drafter.Capture(tap, n, h);
            nint pages = pool + l.Inner * Layout.LayerBytes(l.Local), map = table + (nint)((long)l.Class * Options.Slots * tableStride * 4);
            Multiply(l.Qkv, n, AttentionKernels.Rows);
            Gpu.Launch(l.Local ? projectLocal : projectGlobal, n * 2, y, l.QNorm, l.KNorm, q, pages, map, tableStride, rows, angles);
            if (!l.Local && parts > 1)
            {
                Gpu.Launch(attendSplit, n * 2 * parts, q, pages, map, tableStride, rows, int.MaxValue, parts, partial);
                Gpu.Launch(attendJoin, n * 2, partial, parts, y, x, xs, ratios, sums);
            }
            else Gpu.Launch(l.Local ? attendLocal : attendGlobal, n * 2, q, pages, map, tableStride, rows, y, x, xs, ratios, sums, l.Local ? Window : int.MaxValue);
            Multiply(l.O, n, Width);
            Next(n, n == 1 ? 1 : 2, l.AttnPost, l.FfnNorm, identity);
            Multiply(l.Up, n, 2 * Ffn);
            Swiglu(n);
            Multiply(l.Down, n, Width);
            if (i + 1 < Layers) Next(n, n == 1 ? 1 : 3, l.FfnPost, layers[i + 1].AttnNorm, identity);
        }
    }

    void Head(int n, int logits, bool draft)
    {
        if (logits == 0) { if (draft) Drafter!.Inject(n); return; }
        Next(logits, n == 1 ? 1 : 3, layers[^1].FfnPost, outputNorm, select);
        Score(logits, topKernel, top);
        if (draft) Drafter!.Inject(n);
    }

    internal void Swiglu(int n) => Gpu.Launch(swiglu, n * 3, y, x, xs, ratios, sums);

    /// <summary>Logits et meilleurs candidats des `count` états normalisés présents dans x.</summary>
    internal void Score(int count, Kernel kernel, nint into)
    {
        for (int first = 0; first < count; first += LogitRows)
        {
            int part = Math.Min(LogitRows, count - first);
            if (first > 0) // les noyaux lisent toujours le début des activations
            {
                Gpu.Copy(x, x + first * Width, (long)part * Width);
                Gpu.Copy(xs, xs + first * 4, part * 4);
                for (int g = 0; g < Width / 256; g++) Gpu.Copy(ratios + g * Layout.RatioBytes, ratios + g * Layout.RatioBytes + first * 4, part * 4);
                Gpu.Copy(sums, sums + first * 64, (part + 7) / 8 * 512);
            }
            Multiply(output, part, headPitch);
            Gpu.Launch(kernel, part, y, into + first * StateKernels.CandidateStride);
        }
    }

    /// <summary>Calcule un lot (au plus MaxBatch jetons, dans l'ordre pour chaque conversation) et renvoie les candidats
    /// des jetons marqués Logits, dans l'ordre du lot.</summary>
    public Candidates[] Forward(ReadOnlySpan<Step> steps)
    {
        int n = steps.Length;
        if (n is 0 or > MaxBatch) throw new ArgumentOutOfRangeException(nameof(steps));
        Embed(steps);
        int logits = 0;
        for (int i = 0; i < n; i++)
        {
            var s = steps[i].Sequence;
            Reserve(s, s.Length + 1);
            ((int*)hostRows)[2 * i] = s.Slot; ((int*)hostRows)[2 * i + 1] = s.Length++;
            if (steps[i].Logits) ((int*)hostSelect)[logits++] = i;
        }
        foreach (int slot in dirty) { nint o = (nint)((long)slot * tableStride * 4); Gpu.Upload(table + o, hostTable + o, tableStride * 4); }
        dirty.Clear();
        Gpu.Upload(h, hostH, (long)n * Width * 4); Gpu.Upload(rows, hostRows, n * 8); Gpu.Upload(select, hostSelect, logits * 4);

        // Peu de jetons mais un long contexte : l'attention globale est répartie sur toute la carte.
        int depth = 0;
        for (int i = 0; i < n; i++) depth = Math.Max(depth, ((int*)hostRows)[2 * i + 1]);
        int parts = Math.Clamp(Math.Min(SplitBlocks / (2 * n), depth / 2048), 1, 32);
        Run(n, logits, Drafter?.Prepare(steps, (int*)hostRows) ?? false, parts);
        Gpu.Download(hostTop, top, (long)logits * StateKernels.CandidateStride);
        Gpu.Wait();
        for (int i = 0; i < n; i++) if (i + 1 == n || steps[i + 1].Sequence != steps[i].Sequence) Trim(steps[i].Sequence);

        var result = new Candidates[logits];
        for (int i = 0; i < logits; i++)
        {
            byte* p = (byte*)hostTop + i * StateKernels.CandidateStride;
            int count = *(int*)p;
            var tokens = new int[count]; var values = new float[count];
            for (int k = 0; k < count; k++) { tokens[k] = *(int*)(p + 8 + k * 8); values[k] = -*(float*)(p + 12 + k * 8); }
            Array.Sort(values, tokens);
            for (int k = 0; k < count; k++) values[k] = -values[k];
            result[i] = new(tokens, values, *(float*)(p + 4));
        }
        return result;
    }

    public void Dispose() => file.Dispose();
}
