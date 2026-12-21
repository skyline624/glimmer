namespace Glimmer;

/// <summary>Brouillon DFlash-2 : propose un bloc de jetons en une passe de cinq couches, à partir des états internes du
/// modèle principal. Il ne change jamais la sortie : chaque jeton proposé est vérifié par le modèle.</summary>
public sealed unsafe class Drafter
{
    public const int MaxTokens = 256, TopK = 16, Rank = 256;
    const int Width = Engine.Width, Rows = 6144, FeatureWidth = 5 * Width;
    readonly record struct Layer(Matrix Qkv, Matrix O, Matrix Up, Matrix Down, Matrix AttnConv, Matrix FfnConv, nint AttnBase, nint FfnBase, nint AttnNorm, nint FfnNorm, nint QNorm);

    readonly Engine engine;
    readonly Gguf file;
    readonly Layer[] layers = new Layer[AttentionKernels.DraftLayers];
    readonly Matrix fuse, context, selector;
    readonly nint fuseNorm, finalNorm, keyNorms;
    readonly nint cache, h, n, dynamic, attention, rows, blockRows, ranges, gates, top;
    readonly nint hostH, hostRows, hostBlockRows, hostRanges, hostGates, hostTop;
    readonly Activations features;
    readonly Kernel capture, rawAttention, fuseMany, fuseOne, store, query, attend, enter, leaveFirst, leaveAttention, leaveFfn, topKernel;
    readonly Stack<int> free = new();
    readonly int maskToken;
    readonly float logitScale;
    readonly Dictionary<(int, int), (nint Graph, int Uses)> graphs = [];

    public int Slots { get; }
    /// <summary>Couches du modèle principal dont l'entrée alimente le brouillon.</summary>
    public int[] Taps { get; }

    internal Drafter(Engine engine, string path, int slots)
    {
        this.engine = engine; Slots = slots;
        var gpu = engine.Gpu;
        file = new(path);
        if ((string)file.Metadata["general.architecture"] != "dflash" || (int)file.Number("dflash.selector_top_k") != TopK || (int)file.Number("dflash.conv_kernel_size") != 2 || (int)file.Number("dflash.block_count") != layers.Length)
            throw new InvalidDataException("Brouillon DFlash-2 de Muse attendu.");
        Taps = ((object[])file.Metadata["dflash.target_layers"]).Select(Convert.ToInt32).ToArray();
        maskToken = (int)file.Number("tokenizer.ggml.mask_token_id");
        var loader = new WeightLoader(gpu, file);
        // RoPE en demi-têtes (rotate_half) : les lignes sont réordonnées en paires voisines, comme dans le modèle principal.
        int[] pairs = Enumerable.Range(0, 128).Select(i => i / 2 + i % 2 * 64).ToArray();
        nint Table(string name) { var v = file.Floats(name); nint p = gpu.Alloc(v.Length * 4L); gpu.Upload<float>(p, v); return p; }
        for (int i = 0; i < layers.Length; i++)
        {
            string b = $"blk.{i}.";
            layers[i] = new(loader.Load([b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight"], pairs, b + "attn_q.weight", b + "attn_k.weight"), loader.Load(b + "attn_output.weight"),
                loader.Load(b + "ffn_gate.weight", b + "ffn_up.weight"), loader.Load(b + "ffn_down.weight"), loader.LoadSplit(b + "attn_conv_proj.weight"), loader.LoadSplit(b + "ffn_conv_proj.weight"),
                Table(b + "attn_conv_base"), Table(b + "ffn_conv_base"), loader.Vector(b + "attn_norm.weight"), loader.Vector(b + "ffn_norm.weight"), loader.Vector(b + "attn_q_norm.weight", pairs));
        }
        var kv = Enumerable.Range(0, layers.Length).SelectMany(i => new[] { $"blk.{i}.attn_k.weight", $"blk.{i}.attn_v.weight" }).ToArray();
        context = loader.Load(kv, pairs, kv.Where(s => s.Contains("attn_k")).ToArray());
        fuse = loader.Load("fc.weight");
        selector = loader.LoadSplit("selector_hidden.weight");
        fuseNorm = loader.Vector("enc.output_norm.weight"); finalNorm = loader.Vector("output_norm.weight");
        var norms = Enumerable.Range(0, layers.Length).SelectMany(i => { var v = file.Floats($"blk.{i}.attn_k_norm.weight"); return pairs.Select(p => v[p]); }).ToArray();
        keyNorms = gpu.Alloc(norms.Length * 4); gpu.Upload<float>(keyNorms, norms);

        capture = gpu.Load(DraftKernels.Raw(Width / 256, false)); rawAttention = gpu.Load(DraftKernels.Raw(8, true));
        fuseMany = gpu.Load(StateKernels.Norm(Width, 5, 1e-5f, true)); fuseOne = gpu.Load(StateKernels.Norm(Width, 1, 1e-5f, true));
        store = gpu.Load(AttentionKernels.DraftStore()); query = gpu.Load(AttentionKernels.DraftQuery()); attend = gpu.Load(AttentionKernels.Attend(true, true));
        enter = gpu.Load(DraftKernels.Enter()); leaveFirst = gpu.Load(DraftKernels.Leave(0)); leaveAttention = gpu.Load(DraftKernels.Leave(2)); leaveFfn = gpu.Load(DraftKernels.Leave(3));
        // Logits bruts, sans plafonnement ; l'échelle du modèle ne sert ici qu'à garder l'histogramme dans sa plage.
        logitScale = engine.File.Number("muse-glimmer.logit_scale");
        topKernel = gpu.Load(StateKernels.Top(engine.Vocabulary, engine.HeadPitch, logitScale, 0, TopK));

        features = new(gpu.Alloc((long)Engine.MaxBatch * FeatureWidth), gpu.Alloc(5 * Layout.ScaleBytes), gpu.Alloc(FeatureWidth / 256 * Layout.RatioBytes), gpu.Alloc(5 * Layout.SumBytes));
        gpu.Fill(features.Sums, 0, 5 * Layout.SumBytes / 4);
        cache = gpu.Alloc((long)slots * AttentionKernels.DraftSlotBytes);
        h = gpu.Alloc((long)MaxTokens * Width * 4); hostH = gpu.AllocHost((long)MaxTokens * Width * 4); n = gpu.Alloc((long)MaxTokens * Width * 4);
        dynamic = gpu.Alloc((long)MaxTokens * 2 * DraftKernels.Coefficients * 2); attention = gpu.Alloc((long)MaxTokens * 4096 * 2);
        rows = gpu.Alloc(Engine.MaxBatch * 8); hostRows = gpu.AllocHost(Engine.MaxBatch * 8);
        blockRows = gpu.Alloc(MaxTokens * 8); hostBlockRows = gpu.AllocHost(MaxTokens * 8);
        ranges = gpu.Alloc(MaxTokens * 4); hostRanges = gpu.AllocHost(MaxTokens * 4);
        gates = gpu.Alloc(MaxTokens * 2 * Rank * 2); hostGates = gpu.AllocHost(MaxTokens * 2 * Rank * 2);
        top = gpu.Alloc((long)MaxTokens * StateKernels.CandidateStride); hostTop = gpu.AllocHost((long)MaxTokens * StateKernels.CandidateStride);
        for (int i = slots - 1; i >= 0; i--) free.Push(i);
    }

    // ---- Suivi des conversations -------------------------------------------------------------------------------

    internal void Attach(Sequence s) { if (free.TryPop(out int slot)) { s.DraftSlot = slot; s.DraftFrom = s.Length; } }
    internal void Detach(Sequence s) { if (s.DraftSlot >= 0) free.Push(s.DraftSlot); s.DraftSlot = -1; }

    /// <summary>Prépare l'alimentation du cache pour un lot du modèle principal ; faux si aucun jeton n'est concerné.</summary>
    internal bool Prepare(ReadOnlySpan<Step> steps, int* positions)
    {
        bool any = false; int* r = (int*)hostRows;
        for (int i = 0; i < steps.Length; i++) { r[2 * i] = steps[i].Sequence.DraftSlot; r[2 * i + 1] = positions[2 * i + 1]; any |= r[2 * i] >= 0; }
        if (any) engine.Gpu.Upload(rows, hostRows, steps.Length * 8);
        return any;
    }

    /// <summary>Retient l'état d'entrée d'une couche du modèle principal.</summary>
    internal void Capture(int tap, int tokens, nint state) => engine.Gpu.Launch(capture, tokens, state, Width * 4, features.X + tap * Width, FeatureWidth,
        features.Scales + tap * Layout.ScaleBytes, features.Ratios + tap * (Width / 256) * Layout.RatioBytes, features.Sums + tap * Layout.SumBytes);

    /// <summary>Fusionne les états retenus et écrit les K et V des cinq couches du brouillon.</summary>
    internal void Inject(int tokens)
    {
        var a = engine.Inputs; var gpu = engine.Gpu;
        engine.Multiply(fuse, tokens, Width, features, engine.Outputs);
        gpu.Launch(tokens == 1 ? fuseOne : fuseMany, tokens, 0, engine.Outputs, 0, fuseNorm, a.X, a.Scales, a.Ratios, a.Sums, engine.Identity, (tokens == 1 ? 1 : 5) * Width);
        engine.Multiply(context, tokens, context.Rows, a, engine.Outputs);
        gpu.Launch(store, tokens * layers.Length * 8, engine.Outputs, keyNorms, cache, rows, engine.Angles, context.Rows, 0, layers.Length * 8);
    }

    // ---- Proposition -------------------------------------------------------------------------------------------

    /// <summary>Propose length − 1 jetons pour chaque conversation, après son dernier jeton (pas encore calculé).</summary>
    public int[][] Propose(IReadOnlyList<(Sequence Sequence, int Last)> items, int length)
    {
        int tokens = items.Count * length; var gpu = engine.Gpu;
        if (length % 4 != 0 || length > 16 || tokens > MaxTokens || items.Count == 0) throw new ArgumentException("Taille de bloc non prise en charge.");
        for (int i = 0; i < items.Count; i++)
        {
            var (s, last) = items[i];
            for (int k = 0; k < length; k++)
            {
                ((int*)hostBlockRows)[2 * (i * length + k)] = s.DraftSlot; ((int*)hostBlockRows)[2 * (i * length + k) + 1] = s.Length + k;
                engine.Embedding(k == 0 ? last : maskToken, new((float*)hostH + (long)(i * length + k) * Width, Width));
            }
            for (int q = 0; q < length / 4; q++)
            {
                int* r = (int*)hostRanges + 4 * (i * length / 4 + q);
                r[0] = s.DraftSlot; r[1] = Math.Max(s.DraftFrom, s.Length + length - Engine.Window); r[2] = s.Length + length; r[3] = 0;
            }
        }
        gpu.Upload(h, hostH, (long)tokens * Width * 4); gpu.Upload(blockRows, hostBlockRows, tokens * 8); gpu.Upload(ranges, hostRanges, tokens * 4);
        var (graph, uses) = graphs.GetValueOrDefault((items.Count, length));
        if (gpu.Profile != null) Enqueue(tokens, length);
        else
        {
            if (graph == 0 && ++uses >= 4 && graphs.Values.Count(g => g.Graph != 0) < 40) graph = gpu.Capture(() => Enqueue(tokens, length));
            graphs[(items.Count, length)] = (graph, uses);
            if (graph != 0) gpu.LaunchGraph(graph); else Enqueue(tokens, length);
        }
        gpu.Download(hostGates, gates, tokens * 2 * Rank * 2); gpu.Download(hostTop, top, (long)tokens * StateKernels.CandidateStride);
        gpu.Wait();
        var result = new int[items.Count][];
        for (int i = 0; i < items.Count; i++) result[i] = Walk(i * length, length, items[i].Last);
        return result;
    }

    void Enqueue(int tokens, int length)
    {
        var a = engine.Inputs; nint y = engine.Outputs, q = engine.Queries; var gpu = engine.Gpu;
        gpu.Launch(leaveFirst, tokens, h, y, dynamic, layers[0].AttnBase, layers[0].AttnNorm, n, a.X, a.Scales, a.Ratios, a.Sums, length);
        for (int i = 0; i < layers.Length; i++)
        {
            var l = layers[i]; nint store0 = cache + i * AttentionKernels.DraftLayerBytes;
            engine.Multiply(l.AttnConv, tokens, l.AttnConv.Rows, a, dynamic);
            gpu.Launch(enter, tokens, n, dynamic, l.AttnBase, a.X, a.Scales, a.Ratios, a.Sums, length);
            engine.Multiply(l.Qkv, tokens, Rows, a, y);
            gpu.Launch(query, tokens * 8, y, l.QNorm, q, blockRows, engine.Angles, Rows);
            gpu.Launch(store, tokens * 8, y, keyNorms + i * 512, store0, blockRows, engine.Angles, Rows, 4096, 8);
            gpu.Launch(attend, tokens / 4 * 8, q, store0, ranges, attention);
            for (int k = 0; k < 2; k++) gpu.Launch(rawAttention, tokens, attention + k * 4096, 8192, a.X + k * 2048, 4096, a.Scales + k * Layout.ScaleBytes, a.Ratios + k * 8 * Layout.RatioBytes, a.Sums + k * Layout.SumBytes);
            engine.Multiply(l.O, tokens, Width, a, y);
            gpu.Launch(leaveAttention, tokens, h, y, dynamic, l.AttnBase, l.FfnNorm, n, a.X, a.Scales, a.Ratios, a.Sums, length);
            engine.Multiply(l.FfnConv, tokens, l.FfnConv.Rows, a, dynamic);
            gpu.Launch(enter, tokens, n, dynamic, l.FfnBase, a.X, a.Scales, a.Ratios, a.Sums, length);
            engine.Multiply(l.Up, tokens, 2 * Engine.Ffn, a, y);
            engine.Swiglu(tokens);
            engine.Multiply(l.Down, tokens, Width, a, y);
            gpu.Launch(leaveFfn, tokens, h, y, dynamic, l.FfnBase, i + 1 < layers.Length ? layers[i + 1].AttnNorm : finalNorm, n, a.X, a.Scales, a.Ratios, a.Sums, length);
        }
        engine.Multiply(selector, tokens, 2 * Rank, a, gates);
        engine.Score(tokens, topKernel, top);
    }

    /// <summary>Parcourt le treillis : à chaque position, meilleur candidat selon son logit et son affinité avec le précédent.</summary>
    int[] Walk(int first, int length, int last)
    {
        ushort* before = (ushort*)file.Pointer(file["selector_predecessor.weight"]), after = (ushort*)file.Pointer(file["selector_successor.weight"]);
        var result = new int[length - 1];
        Span<float> gate = stackalloc float[Rank];
        for (int p = 1; p < length; p++)
        {
            Half* g = (Half*)hostGates + (long)(first + p) * 2 * Rank;
            ushort* b = before + (long)last * Rank;
            for (int r = 0; r < Rank; r++) gate[r] = ((float)g[r] + (float)g[r + Rank]) * BitConverter.Int32BitsToSingle(b[r] << 16);
            byte* c = (byte*)hostTop + (long)(first + p) * StateKernels.CandidateStride;
            int count = *(int*)c; var list = new (float Logit, int Token)[count];
            for (int k = 0; k < count; k++) list[k] = (*(float*)(c + 12 + k * 8) / logitScale, *(int*)(c + 8 + k * 8));
            Array.Sort(list, (u, v) => v.Logit.CompareTo(u.Logit));
            float best = float.NegativeInfinity; int chosen = last;
            for (int k = 0; k < Math.Min(count, TopK); k++)
            {
                ushort* s = after + (long)list[k].Token * Rank; float score = list[k].Logit;
                for (int r = 0; r < Rank; r++) score += gate[r] * BitConverter.Int32BitsToSingle(s[r] << 16);
                if (score > best) { best = score; chosen = list[k].Token; }
            }
            result[p - 1] = last = chosen;
        }
        return result;
    }
}
