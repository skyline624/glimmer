using Xunit;

namespace Glimmer.Tests;

/// <summary>Noyaux GPU comparés à un calcul CPU direct sur des poids Q4_K aléatoires. Carte : CUDA_VISIBLE_DEVICES.</summary>
public sealed unsafe class ProductTests
{
    static readonly Lazy<Gpu> Card = new(() => new Gpu(0));

    [Fact]
    public void LayoutsAreBijective()
    {
        Assert.Equal(256, Enumerable.Range(0, 256).Select(Layout.Column).Distinct().Count());
        Assert.Equal(512, Enumerable.Range(0, 512).Select(i => Layout.Zero(i / 32, i % 32)).Distinct().Count());
        Assert.Equal(Layout.MaxBatch * 32, Enumerable.Range(0, Layout.MaxBatch * 32).Select(i => Layout.Sum(i / 32, i % 32)).Distinct().Count());
        Assert.All(Enumerable.Range(0, 512), i => Assert.InRange(Layout.Zero(i / 32, i % 32), 0, Layout.TileZeroBytes - 2));
    }

    [Theory]
    [InlineData(6656, 1)]
    [InlineData(6656, 5)]
    [InlineData(4096, 16)]
    [InlineData(19968, 1)]
    [InlineData(19968, 33)]
    [InlineData(6656, 70)]
    public void ProductMatchesCpu(int width, int tokens)
    {
        const int rows = 256;
        var gpu = Card.Value; gpu.Use();
        var random = new Random(width + tokens);
        int groups = width / 256, slabs = Layout.Slabs(width), tiles = rows / 16;
        // Blocs Q4_K à groupes de 256 : sous-échelles identiques, comme dans le GGUF officiel.
        var blocks = new byte[rows * groups * Q4K.Bytes];
        random.NextBytes(blocks);
        var weights = new float[rows, width]; var row = new float[width];
        byte[] W = new byte[tiles * groups * Layout.TileBytes], S = new byte[tiles * groups * Layout.TileScaleBytes], Z = new byte[tiles * slabs * Layout.TileZeroBytes];
        fixed (byte* b = blocks, w = W, s = S, z = Z)
        {
            for (int i = 0; i < rows * groups; i++)
            {
                byte* p = b + i * Q4K.Bytes; int scale = 1 + random.Next(63), min = random.Next(64);
                *(Half*)p = (Half)(0.0005f + random.NextSingle() * 0.001f); *(Half*)(p + 2) = (Half)(random.NextSingle() * 0.01f);
                for (int j = 0; j < 4; j++) { p[4 + j] = (byte)(scale | scale >> 4 << 6); p[8 + j] = (byte)(min | min >> 4 << 6); p[12 + j] = (byte)(scale & 15 | min << 4); }
            }
            for (int r = 0; r < rows; r++) { Q4K.Row(b + r * groups * Q4K.Bytes, row); for (int k = 0; k < width; k++) weights[r, k] = row[k]; }
            for (int t = 0; t < tiles; t++) WeightLoader.Pack(b, rows, width, t, null, w + t * groups * Layout.TileBytes, s + t * groups * Layout.TileScaleBytes, z + t * slabs * Layout.TileZeroBytes);
        }
        var x = new float[tokens * width];
        for (int i = 0; i < x.Length; i++) x[i] = (random.NextSingle() - 0.4f) * (i / 256 % 3 + 1);

        nint gw = gpu.Alloc(W.Length), gs = gpu.Alloc(S.Length), gz = gpu.Alloc(Z.Length), source = gpu.Alloc(x.Length * 4L), gx = gpu.Alloc(512L * width), scales = gpu.Alloc(slabs * Layout.ScaleBytes),
            ratios = gpu.Alloc(groups * Layout.RatioBytes), sums = gpu.Alloc(slabs * Layout.SumBytes), y = gpu.Alloc(512L * slabs * rows * 2);
        gpu.Upload<byte>(gw, W); gpu.Upload<byte>(gs, S); gpu.Upload<byte>(gz, Z); gpu.Upload<float>(source, x); gpu.Fill(sums, 0, slabs * Layout.SumBytes / 4);
        int each = groups / slabs;
        var quantize = gpu.Load(DraftKernels.Raw(each, false));
        for (int k = 0; k < slabs; k++) gpu.Launch(quantize, tokens, source + k * each * 1024, width * 4, gx + k * each * 256, width, scales + k * Layout.ScaleBytes, ratios + k * each * Layout.RatioBytes, sums + k * Layout.SumBytes);
        int output = tokens == 1 ? 1 : slabs;
        if (tokens == 1) gpu.Launch(gpu.Load(ProductKernels.Vector(width, 8)), rows / 128, gw, gs, gz, gx, scales, ratios, sums, y);
        else
        {
            int tile = tokens <= 8 ? 8 : tokens <= 16 ? 16 : 32, columns = (tokens + tile - 1) / tile;
            gpu.Launch(gpu.Load(ProductKernels.Matrix(width, tile, tile == 32 ? 16 : 8, tile == 32 ? 1 : 2)), columns * slabs, gw, gs, gz, gx, scales, ratios, sums, y, width, columns, rows);
        }
        var got = gpu.Read<Half>(y, tokens * output * rows);
        double error = 0, norm = 0;
        for (int t = 0; t < tokens; t++)
            for (int r = 0; r < rows; r++)
            {
                double wanted = 0, value = 0;
                for (int k = 0; k < width; k++) wanted += (double)weights[r, k] * x[t * width + k];
                for (int k = 0; k < output; k++) value += (float)got[(t * output + k) * rows + r];
                error += (wanted - value) * (wanted - value); norm += wanted * wanted;
            }
        Assert.InRange(Math.Sqrt(error / norm), 0, 0.01); // quantification INT8 des activations comprise
    }
}
