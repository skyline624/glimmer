using System.Security.Cryptography;

namespace Glimmer;

/// <summary>Image prête pour l'encodeur : redimensionnée à une grille de patchs de 14 pixels, regroupés par 2×2 en jetons.</summary>
public sealed class Picture
{
    public const int Patch = 14, Merge = 2, Cell = Patch * Merge;
    /// <summary>Grille de patchs.</summary>
    public int Columns { get; }
    public int Rows { get; }
    public int Patches => Columns * Rows;
    public int Count => Patches / (Merge * Merge);
    public byte[] Pixels { get; }
    /// <summary>Vecteurs d'entrée du modèle de langue, [jeton][largeur] ; null tant que l'image n'est pas encodée.</summary>
    public float[]? Embeddings { get; internal set; }

    /// <param name="pixels">RVB, 8 bits par composante, lignes contiguës.</param>
    public Picture(byte[] pixels, int width, int height, int maxTokens)
    {
        if (width < 1 || height < 1 || pixels.Length != (long)width * height * 3) throw new ArgumentException("Dimensions d'image invalides.");
        var (columns, rows) = Grid(width, height, maxTokens);
        Columns = columns * Merge; Rows = rows * Merge;
        Pixels = Resize(pixels, width, height, columns * Cell, rows * Cell);
    }

    /// <summary>Jetons remplaçant l'image dans l'invite : négatifs, tirés de son contenu. Deux images identiques partagent
    /// ainsi leur préfixe, deux images différentes jamais.</summary>
    public int[] Tokens()
    {
        ulong seed = BitConverter.ToUInt64(SHA256.HashData(Pixels)) ^ (ulong)Columns;
        return Enumerable.Range(0, Count).Select(i =>
        {
            ulong z = seed + (ulong)(i + 1) * 0x9E3779B97F4A7C15; // SplitMix64
            z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9; z = (z ^ z >> 27) * 0x94D049BB133111EB;
            return int.MinValue | (int)(z >> 33);
        }).ToArray();
    }

    /// <summary>Grille de jetons la plus proche des proportions d'origine (get_aspect_ratio_preserving_size de Muse).</summary>
    internal static (int Columns, int Rows) Grid(int width, int height, int max)
    {
        double h = (double)height / Cell, w = (double)width / Cell, ratio = w / h, wanted = (double)height / width;
        if (h * w > max) { h = Math.Sqrt(max / ratio); w = h * ratio; }
        int bestH = 0, bestW = 0; double best = double.MaxValue;
        foreach (int r in new[] { (int)Math.Floor(h), (int)Math.Ceiling(h) })
            foreach (int c in new[] { (int)Math.Floor(w), (int)Math.Ceiling(w) })
            {
                if (r < 1 || c < 1 || r * c > max) continue;
                double d = Math.Abs((double)r / c - wanted);
                if (d < best || d == best && r * c > bestH * bestW) (best, bestH, bestW) = (d, r, c);
            }
        return bestH > 0 ? (bestW, bestH) : (Math.Clamp((int)Math.Round(w), 1, max), Math.Clamp((int)Math.Round(h), 1, max));
    }

    /// <summary>Lanczos séparable identique à Pillow : arrondi à 8 bits après chaque sens.</summary>
    internal static byte[] Resize(byte[] source, int width, int height, int toWidth, int toHeight)
    {
        if (toWidth != width) { source = Pass(source, height, 3, width, toWidth, width * 3); width = toWidth; }
        return toHeight == height ? source : Pass(source, width * 3, width * 3, height, toHeight, 0);

        // Rééchantillonne l'axe de pas `step` ; `lines` lignes indépendantes, écartées de `next` (0 : sens vertical, lignes entrelacées).
        static byte[] Pass(byte[] input, int lines, int step, int from, int to, int next)
        {
            const int bits = 22;
            double scale = (double)from / to, wide = Math.Max(scale, 1), support = 3 * wide;
            bool horizontal = next > 0;
            var output = new byte[horizontal ? lines * to * 3 : lines * to];
            static double Sinc(double v) => v == 0 ? 1 : Math.Sin(Math.PI * v) / (Math.PI * v);
            var filters = Enumerable.Range(0, to).Select(i =>
            {
                double center = (i + 0.5) * scale;
                int first = Math.Max(0, (int)(center - support + 0.5)), last = Math.Min(from, (int)(center + support + 0.5));
                var w = Enumerable.Range(first, last - first).Select(k => { double x = (k - center + 0.5) / wide; return x is >= -3 and < 3 ? Sinc(x) * Sinc(x / 3) : 0; }).ToArray();
                double sum = w.Sum();
                return (First: first, Weights: w.Select(v => { double f = v / sum * (1 << bits); return (int)(f < 0 ? f - 0.5 : f + 0.5); }).ToArray());
            }).ToArray();
            static byte Clip(int v) => (byte)Math.Clamp(v >> bits, 0, 255);
            if (horizontal)
                Parallel.For(0, lines, y =>
                {
                    for (int i = 0; i < to; i++)
                        for (int c = 0; c < 3; c++)
                        {
                            var (first, w) = filters[i]; int sum = 1 << bits - 1, at = y * next + first * 3 + c;
                            for (int k = 0; k < w.Length; k++) sum += input[at + 3 * k] * w[k];
                            output[(y * to + i) * 3 + c] = Clip(sum);
                        }
                });
            else
                Parallel.For(0, to, () => new int[lines], (i, _, sums) =>
                {
                    var (first, w) = filters[i];
                    Array.Fill(sums, 1 << bits - 1);
                    for (int k = 0; k < w.Length; k++)
                    {
                        var row = input.AsSpan((first + k) * step, lines); int f = w[k];
                        for (int x = 0; x < row.Length; x++) sums[x] += row[x] * f;
                    }
                    for (int x = 0; x < lines; x++) output[i * step + x] = Clip(sums[x]);
                    return sums;
                }, _ => { });
            return output;
        }
    }
}

/// <summary>Encodeur d'image de Muse (ViT de 50 couches) : par fenêtres de 32×32 patchs, sauf une couche sur quatre et la
/// dernière, globales. Un lot de plusieurs images se calcule en une fois, par tranches de couches (Begin puis Advance)
/// pour ne pas suspendre les conversations en cours.</summary>
public sealed unsafe class Vision
{
    const int Width = VisionKernels.Width, Ffn = 8960, Side = 32, Projected = 4096, Slice = 4096, PixelColumns = 640;
    readonly record struct Weights(nint Data, nint Bias, GgufType Type, int Columns, int Rows);
    readonly record struct Layer(Weights Q, Weights K, Weights V, Weights O, Weights Up, Weights Down, (nint, nint) First, (nint, nint) Second);

    readonly Gpu gpu; readonly Gguf file;
    readonly Layer[] layers;
    readonly Weights patch, one, two, three;
    readonly (nint Gain, nint Bias) before, after;
    readonly nint table, none, h, x, q, k, v, middle, pixels, near, angles, windows, whole, places;
    readonly nint hostPixels;
    readonly Kernel attention, position, normState, normInput, normShuffle;
    readonly Dictionary<(GgufType, int, int, VisionKernels.Epilogue), Kernel> products = [];
    int count, next, windowTiles, wholeTiles;
    Picture[] batch = [];

    /// <summary>Patchs au plus dans un lot, et jetons au plus par image.</summary>
    public int Capacity { get; }
    public int MaxTokens => Capacity / 4;
    public int Layers => layers.Length;
    /// <summary>Patchs du lot en cours.</summary>
    public int Patches => count;
    public IEnumerable<Kernel> Kernels => [attention, .. products.Values];
    public bool Busy => batch.Length > 0;

    public Vision(Gpu gpu, string path, int maxTokens)
    {
        this.gpu = gpu; file = new(path);
        if ((string)file.Metadata["clip.vision.projector_type"] != "muse-glimmer-1.5" || file.Number("clip.vision.embedding_length") != Width || file.Number("clip.vision.feed_forward_length") != Ffn)
            throw new InvalidDataException("Encodeur d'image muse-glimmer-1.5 attendu.");
        Capacity = maxTokens * 4;
        int room = Capacity + VisionKernels.Tile; // les noyaux lisent des tuiles entières
        none = gpu.Alloc(Ffn * 4); gpu.Fill(none, 0, Ffn);
        (nint, nint) Pair(string name) => (Floats(name + ".weight"), Floats(name + ".bias"));
        layers = Enumerable.Range(0, (int)file.Number("clip.vision.block_count")).Select(i =>
        {
            string b = $"v.blk.{i}.";
            return new Layer(Load(b + "attn_q"), Load(b + "attn_k"), Load(b + "attn_v"), Load(b + "attn_out"), Load(b + "ffn_up"), Load(b + "ffn_down"), Pair(b + "ln1"), Pair(b + "ln2"));
        }).ToArray();
        before = Pair("v.pre_ln"); after = Pair("v.post_ln");
        table = Floats("v.position_embd.weight");
        one = Load("mm.0"); two = Load("mm.1"); three = Load("mm.2");
        patch = LoadPatch();
        float eps = file.Number("clip.vision.attention.layer_norm_epsilon");
        attention = gpu.Load(VisionKernels.Attention()); position = gpu.Load(VisionKernels.Position());
        normState = gpu.Load(VisionKernels.Norm(eps, VisionKernels.Target.State)); normInput = gpu.Load(VisionKernels.Norm(eps, VisionKernels.Target.Input)); normShuffle = gpu.Load(VisionKernels.Norm(eps, VisionKernels.Target.Shuffle));
        h = gpu.Alloc(Math.Max((long)room * Width * 4, (long)room / 4 * Engine.Width * 4));
        x = gpu.Alloc((long)room * Width * 2); q = gpu.Alloc((long)room * Width * 2); k = gpu.Alloc((long)room * Width * 2); v = gpu.Alloc((long)room * Width * 2);
        middle = gpu.Alloc((long)(Math.Min(Slice, Capacity) + VisionKernels.Tile) * Ffn * 2);
        pixels = x; // l'entrée des patchs (640 colonnes) tient dans les activations
        hostPixels = gpu.AllocHost((long)Capacity * PixelColumns * 2);
        near = gpu.Alloc(Capacity * 32L); angles = gpu.Alloc((long)Capacity * VisionKernels.HeadWidth * 4); places = gpu.Alloc(Capacity * 4L);
        windows = gpu.Alloc(Capacity * 16L); whole = gpu.Alloc(Capacity * 16L);
    }

    nint Floats(string name) { var f = file.Floats(name); nint p = gpu.Alloc(f.Length * 4L); gpu.Upload<float>(p, f); return p; }

    Weights Load(string name)
    {
        var t = file[name + ".weight"]; byte* source = file.Pointer(t);
        var type = t.Type is GgufType.Q4_1 or GgufType.Q8_0 ? t.Type : GgufType.F16;
        var packed = t.Type switch
        {
            GgufType.Q4_1 or GgufType.Q8_0 => Pack(type, t.Columns, t.Rows, (r, c) => source + ((long)r * t.Columns + c) / 32 * (type == GgufType.Q4_1 ? 20 : 34)),
            GgufType.BF16 => PackHalves(t.Columns, t.Rows, (r, c) => BitConverter.Int32BitsToSingle(((ushort*)source)[(long)r * t.Columns + c] << 16)),
            _ => throw new NotSupportedException($"{name} : type {t.Type}"),
        };
        nint data = gpu.Alloc(packed.Length); gpu.Upload<byte>(data, packed);
        return new(data, file.Tensors.ContainsKey(name + ".bias") ? Floats(name + ".bias") : none, type, t.Columns, t.Rows);
    }

    /// <summary>Image fixe : les deux convolutions temporelles voient la même image, leurs poids s'additionnent.</summary>
    Weights LoadPatch()
    {
        float[] a = file.Floats("v.patch_embd.weight"), b = file.Floats("v.patch_embd.weight.1");
        int inputs = a.Length / Width;
        var packed = PackHalves(PixelColumns, Width, (r, c) => c < inputs ? a[r * inputs + c] + b[r * inputs + c] : 0);
        nint data = gpu.Alloc(packed.Length); gpu.Upload<byte>(data, packed);
        return new(data, none, GgufType.F16, PixelColumns, Width);
    }

    internal delegate byte* BlockAt(int row, int column);

    /// <summary>Range des blocs ggml Q4_1 ou Q8_0 (32 colonnes) dans l'ordre lu par VisionKernels.Product.</summary>
    internal static byte[] Pack(GgufType type, int columns, int rows, BlockAt block)
    {
        int chunk = VisionKernels.ChunkBytes(type), data = VisionKernels.DataBytes(type), chunks = columns / VisionKernels.Chunk;
        var result = new byte[(long)rows / VisionKernels.Tile * chunks * chunk];
        Parallel.For(0, rows, r =>
        {
            for (int c = 0; c < columns / 32; c++)
            {
                byte* b = block(r, c * 32);
                int thread = r % VisionKernels.Tile * 2 + c % 2, start = (r / VisionKernels.Tile * chunks + c / 2) * chunk;
                var to = result.AsSpan(start + thread * data, data); var header = result.AsSpan(start + 256 * data + thread * 4, 4);
                if (type == GgufType.Q4_1)
                {
                    new Span<byte>(b, 4).CopyTo(header);
                    for (int i = 0; i < 32; i++) to[i / 2] |= (byte)((b[4 + i % 16] >> i / 16 * 4 & 15) << i % 2 * 4);
                }
                else { new Span<byte>(b, 2).CopyTo(header); new Span<byte>(b + 2, 32).CopyTo(to); }
            }
        });
        return result;
    }

    internal static byte[] PackHalves(int columns, int rows, Func<int, int, float> value)
    {
        int chunk = VisionKernels.ChunkBytes(GgufType.F16), chunks = columns / VisionKernels.Chunk;
        var result = new byte[(long)rows / VisionKernels.Tile * chunks * chunk];
        Parallel.For(0, rows, r =>
        {
            for (int c = 0; c < columns; c++)
                BitConverter.TryWriteBytes(result.AsSpan((r / VisionKernels.Tile * chunks + c / 64) * chunk + r % VisionKernels.Tile * 128 + c % 64 * 2), (Half)value(r, c));
        });
        return result;
    }

    void Multiply(Weights w, nint from, nint to, int patches, VisionKernels.Epilogue end)
    {
        var key = (w.Type, w.Columns, w.Rows, end);
        if (!products.TryGetValue(key, out var kernel)) kernel = products[key] = gpu.Load(VisionKernels.Product(w.Type, w.Columns, w.Rows, end));
        gpu.Launch(kernel, (patches + VisionKernels.Tile - 1) / VisionKernels.Tile * (w.Rows / VisionKernels.Tile), w.Data, from, to, w.Bias, angles, patches);
    }

    static readonly Half[] Levels = Enumerable.Range(0, 256).Select(i => (Half)(i / 255f * 2 - 1)).ToArray();

    /// <summary>Prépare un lot d'images (au plus Capacity patchs au total).</summary>
    public void Begin(Picture[] pictures)
    {
        if (Busy) throw new InvalidOperationException("Encodage en cours.");
        if (pictures.Length == 0 || pictures.Sum(p => p.Patches) > Capacity) throw new ArgumentException("Lot d'images invalide.");
        int total = pictures.Sum(p => p.Patches), start = 0, output = 0;
        var neighbours = new uint[total * 8]; var turns = new float[total * VisionKernels.HeadWidth]; var place = new int[total];
        var local = new List<int>(); var global = new List<int>();
        void Tiles(List<int> list, int first, int length, int keys, int range)
        {
            for (int i = 0; i < length; i += VisionKernels.Tile) list.AddRange([first + i, Math.Min(VisionKernels.Tile, length - i), keys, range]);
        }
        foreach (var p in pictures)
        {
            // Patchs regroupés par fenêtre : une fenêtre est une plage continue.
            var order = new List<(int X, int Y)>(p.Patches);
            for (int wy = 0; wy < p.Rows; wy += Side)
                for (int wx = 0; wx < p.Columns; wx += Side)
                {
                    int first = order.Count;
                    for (int yy = wy; yy < Math.Min(wy + Side, p.Rows); yy++) for (int xx = wx; xx < Math.Min(wx + Side, p.Columns); xx++) order.Add((xx, yy));
                    Tiles(local, start + first, order.Count - first, start + first, order.Count - first);
                }
            Tiles(global, start, p.Patches, start, p.Patches);
            int offset = start, tokens = output;
            Parallel.For(0, p.Patches, i =>
            {
                var (px, py) = order[i]; int at = offset + i;
                Half* row = (Half*)hostPixels + (long)at * PixelColumns;
                new Span<Half>(row, PixelColumns).Clear();
                for (int c = 0; c < 3; c++)
                    for (int yy = 0; yy < Picture.Patch; yy++)
                        for (int xx = 0; xx < Picture.Patch; xx++)
                            row[(c * Picture.Patch + yy) * Picture.Patch + xx] = Levels[p.Pixels[((py * Picture.Patch + yy) * p.Columns * Picture.Patch + px * Picture.Patch + xx) * 3 + c]];
                // Plongement de position 32×32 interpolé à la taille de la grille.
                static (int, int, float) Axis(int i, int size) { float f = Math.Max(0, (i + 0.5f) * Side / size - 0.5f); int a = (int)f; return (Math.Min(a, Side - 1), Math.Min(a + 1, Side - 1), f - a); }
                var (x0, x1, fx) = Axis(px, p.Columns); var (y0, y1, fy) = Axis(py, p.Rows);
                uint[] n = [(uint)(y0 * Side + x0), (uint)(y0 * Side + x1), (uint)(y1 * Side + x0), (uint)(y1 * Side + x1), .. new[] { (1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy }.Select(BitConverter.SingleToUInt32Bits)];
                n.CopyTo(neighbours, at * 8);
                // Rotation : première moitié de chaque tête selon la colonne, seconde selon la ligne, comptées depuis 1.
                const int pairs = VisionKernels.HeadWidth / 4;
                for (int j = 0; j < 2 * pairs; j++)
                {
                    var (sin, cos) = Math.SinCos((j < pairs ? px + 1 : py + 1) * Math.Pow(10000, -(j % pairs) / (double)pairs));
                    turns[(at * 2 * pairs + j) * 2] = (float)cos; turns[(at * 2 * pairs + j) * 2 + 1] = (float)sin;
                }
                place[at] = (tokens + py / 2 * (p.Columns / 2) + px / 2) * 4 + py % 2 * 2 + px % 2;
            });
            start += p.Patches; output += p.Count;
        }
        gpu.Upload(pixels, hostPixels, (long)total * PixelColumns * 2);
        gpu.Upload<uint>(near, neighbours); gpu.Upload<float>(angles, turns); gpu.Upload<int>(places, place);
        gpu.Upload<int>(windows, local.ToArray()); gpu.Upload<int>(whole, global.ToArray());
        batch = pictures; count = total; next = 0; windowTiles = local.Count / 4; wholeTiles = global.Count / 4;
        gpu.Launch(position, count, table, near, h);
        Multiply(patch, pixels, h, count, VisionKernels.Epilogue.Add);
        gpu.Launch(normState, count, h, before.Gain, before.Bias, 0, 0);
    }

    /// <summary>Lance au plus `number` couches, sans attendre ; à la dernière, projette et rapporte les vecteurs des images.</summary>
    public void Advance(int number)
    {
        if (!Busy) throw new InvalidOperationException("Aucune image à encoder.");
        for (int end = Math.Min(layers.Length, next + number); next < end; next++)
        {
            var l = layers[next];
            bool global = next % 4 == 3 || next == layers.Length - 1;
            gpu.Launch(normInput, count, h, l.First.Item1, l.First.Item2, x, 0);
            Multiply(l.Q, x, q, count, VisionKernels.Epilogue.Rotate);
            Multiply(l.K, x, k, count, VisionKernels.Epilogue.Rotate);
            Multiply(l.V, x, v, count, VisionKernels.Epilogue.Write);
            gpu.Launch(attention, (global ? wholeTiles : windowTiles) * VisionKernels.Heads, q, k, v, x, global ? whole : windows);
            Multiply(l.O, x, h, count, VisionKernels.Epilogue.Add);
            gpu.Launch(normInput, count, h, l.Second.Item1, l.Second.Item2, x, 0);
            for (int first = 0; first < count; first += Slice)
            {
                int part = Math.Min(Slice, count - first);
                Multiply(l.Up, x + (nint)((long)first * Width * 2), middle, part, VisionKernels.Epilogue.Gelu);
                Multiply(l.Down, middle, h + (nint)((long)first * Width * 4), part, VisionKernels.Epilogue.Add);
            }
        }
        if (next < layers.Length) return;
        int tokens = count / 4;
        gpu.Launch(normShuffle, count, h, after.Gain, after.Bias, x, places);
        Multiply(one, x, q, tokens, VisionKernels.Epilogue.Gelu);
        Multiply(two, q, k, tokens, VisionKernels.Epilogue.Gelu);
        gpu.Fill(h, 0, (long)tokens * Engine.Width);
        Multiply(three, k, h, tokens, VisionKernels.Epilogue.Add);
        int start = 0;
        foreach (var p in batch)
        {
            p.Embeddings = gpu.Read<float>(h + (nint)((long)start * Engine.Width * 4), p.Count * Engine.Width);
            start += p.Count;
        }
        batch = [];
    }
}
