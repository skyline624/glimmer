namespace Glimmer;

/// <summary>Matrice 4 bits sur la carte, rangée par tuiles (voir Layout).</summary>
public readonly record struct Matrix(nint Weights, nint Scales, int Rows, int Columns)
{
    public int Groups => Columns / Layout.Group;
}

/// <summary>Conversion GGUF → tuiles et envoi sur la carte. Plusieurs tenseurs de même largeur peuvent être empilés :
/// leurs lignes sont alors calculées par un seul lancement.</summary>
public sealed unsafe class WeightLoader(Gpu gpu, Gguf file)
{
    const int StagingBytes = 128 << 20;
    readonly nint staging = gpu.AllocHost(StagingBytes);
    static readonly int[] Source = Enumerable.Range(0, 256).Select(k => 16 + k / 64 * 32 + k % 32).ToArray();
    static readonly byte[] Target = Enumerable.Range(0, 256).Select(k => (byte)Layout.Column(k)).ToArray();

    /// <summary>Range la tuile de 16 lignes `tile` d'un tenseur : poids (groupes×2048 octets) et échelles (groupes×64 octets).</summary>
    public static void Pack(byte* tensor, int rows, int columns, int tile, byte* weights, byte* scales)
    {
        int groups = columns / 256;
        new Span<byte>(weights, groups * Layout.TileBytes).Clear();
        new Span<byte>(scales, groups * Layout.TileScaleBytes).Clear();
        for (int r = 0; r < 16 && tile * 16 + r < rows; r++)
        {
            byte* row = tensor + (long)(tile * 16 + r) * groups * Q4K.Bytes;
            for (int g = 0; g < groups; g++)
            {
                byte* block = row + g * Q4K.Bytes, w = weights + g * Layout.TileBytes + r % 8 * 256;
                var (s, m) = Q4K.Scales(block);
                Half* scale = (Half*)(scales + g * Layout.TileScaleBytes + r * 4);
                scale[0] = (Half)s; scale[1] = (Half)m;
                int shift = r / 8 * 4;
                for (int k = 0; k < 256; k++) w[Target[k]] |= (byte)((block[Source[k]] >> (k % 64 / 32 * 4) & 15) << shift);
            }
        }
    }

    public Matrix Load(params string[] names)
    {
        var parts = names.Select(n => file[n]).ToArray();
        int columns = parts[0].Columns, groups = columns / 256, rows = parts.Sum(p => p.Rows);
        if (parts.Any(p => p.Type != GgufType.Q4K || p.Columns != columns || p.Columns % 256 != 0)) throw new InvalidDataException($"Matrices incompatibles : {string.Join(", ", names)}");
        if (parts.SkipLast(1).Any(p => p.Rows % 16 != 0)) throw new InvalidDataException("Empilement non aligné sur 16 lignes.");
        int tiles = (rows + 255) / 256 * 16, weightBytes = groups * Layout.TileBytes, scaleBytes = groups * Layout.TileScaleBytes;
        nint weights = gpu.Alloc((long)tiles * weightBytes), scales = gpu.Alloc((long)tiles * scaleBytes);
        var owner = new (int Part, int Tile)[tiles];
        int next = 0;
        for (int p = 0; p < parts.Length; p++) for (int t = 0; t < (parts[p].Rows + 15) / 16; t++) owner[next++] = (p, t);
        for (; next < tiles; next++) owner[next] = (-1, 0);
        int batch = StagingBytes / (weightBytes + scaleBytes);
        for (int first = 0; first < tiles; first += batch)
        {
            int n = Math.Min(batch, tiles - first);
            byte* w = (byte*)staging, s = w + (long)n * weightBytes;
            Parallel.For(0, n, i =>
            {
                var (p, t) = owner[first + i];
                if (p < 0) { new Span<byte>(w + (long)i * weightBytes, weightBytes).Clear(); new Span<byte>(s + (long)i * scaleBytes, scaleBytes).Clear(); }
                else Pack(file.Pointer(parts[p]), parts[p].Rows, columns, t, w + (long)i * weightBytes, s + (long)i * scaleBytes);
            });
            gpu.Upload(weights + (nint)((long)first * weightBytes), (nint)w, (long)n * weightBytes);
            gpu.Upload(scales + (nint)((long)first * scaleBytes), (nint)s, (long)n * scaleBytes);
            gpu.Wait();
        }
        return new(weights, scales, rows, columns);
    }

    public nint Vector(string name) { var v = file.Floats(name); nint p = gpu.Alloc(v.Length * 4L); gpu.Upload<float>(p, v); return p; }
}
