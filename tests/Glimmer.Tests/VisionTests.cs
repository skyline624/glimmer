using Xunit;

namespace Glimmer.Tests;

/// <summary>Noyaux de l'encodeur d'image comparés à un calcul CPU direct.</summary>
public sealed unsafe class VisionTests
{
    static readonly Lazy<Gpu> Card = new(() => new Gpu(0));
    const int Width = VisionKernels.Width;

    static nint Send<T>(Gpu gpu, T[] data) where T : unmanaged { nint p = gpu.Alloc((long)data.Length * sizeof(T)); gpu.Upload<T>(p, data); return p; }
    static float[] Noise(Random r, int n, float scale = 1) => Enumerable.Range(0, n).Select(_ => (r.NextSingle() * 2 - 1) * scale).ToArray();
    static Half[] Halves(float[] v) => v.Select(f => (Half)f).ToArray();
    static double Error(IEnumerable<double> wanted, IEnumerable<double> got) { double e = 0, n = 0; foreach (var (a, b) in wanted.Zip(got)) { e += (a - b) * (a - b); n += a * a; } return Math.Sqrt(e / n); }

    [Theory]
    [InlineData(GgufType.Q4_1, VisionKernels.Epilogue.Write)]
    [InlineData(GgufType.Q4_1, VisionKernels.Epilogue.Rotate)]
    [InlineData(GgufType.Q8_0, VisionKernels.Epilogue.Add)]
    [InlineData(GgufType.F16, VisionKernels.Epilogue.Gelu)]
    public void ProductMatchesCpu(GgufType type, VisionKernels.Epilogue end)
    {
        const int columns = 640, rows = 1536, patches = 150;
        var gpu = Card.Value; gpu.Use(); var random = new Random(3);
        var weights = new float[rows * columns]; byte[] packed;
        if (type == GgufType.F16)
        {
            weights = Halves(Noise(random, weights.Length, 0.05f)).Select(h => (float)h).ToArray();
            packed = Vision.PackHalves(columns, rows, (r, c) => weights[r * columns + c]);
        }
        else
        {
            int size = type == GgufType.Q4_1 ? 20 : 34; var blocks = new byte[rows * columns / 32 * size];
            random.NextBytes(blocks);
            fixed (byte* b = blocks)
            {
                byte* start = b;
                for (int i = 0; i < rows * columns / 32; i++)
                {
                    byte* p = b + i * size; float scale = random.NextSingle() * 0.01f, min = -8 * scale;
                    *(Half*)p = (Half)scale; if (type == GgufType.Q4_1) *(Half*)(p + 2) = (Half)min;
                    for (int k = 0; k < 32; k++)
                        weights[i * 32 + k] = type == GgufType.Q4_1 ? (float)*(Half*)p * (p[4 + k % 16] >> k / 16 * 4 & 15) + (float)*(Half*)(p + 2) : (float)*(Half*)p * (sbyte)p[2 + k];
                }
                packed = Vision.Pack(type, columns, rows, (r, c) => start + (r * columns + c) / 32 * size);
            }
        }
        var x = Halves(Noise(random, 256 * columns)); float[] bias = Noise(random, rows), angles = Noise(random, patches * 96), before = Noise(random, (patches + 1) * rows);
        nint y = Send(gpu, before);
        gpu.Launch(gpu.Load(VisionKernels.Product(type, columns, rows, end)), 2 * rows / 128, Send(gpu, packed), Send(gpu, x), y, Send(gpu, bias), Send(gpu, angles), patches);
        var got = end == VisionKernels.Epilogue.Add ? gpu.Read<float>(y, patches * rows).Select(v => (double)v).ToArray() : gpu.Read<Half>(y, patches * rows).Select(v => (double)v).ToArray();
        var wanted = new double[patches * rows];
        Parallel.For(0, patches, p =>
        {
            for (int r = 0; r < rows; r++)
            {
                double s = bias[r];
                for (int c = 0; c < columns; c++) s += (double)weights[r * columns + c] * (double)x[p * columns + c];
                wanted[p * rows + r] = end switch { VisionKernels.Epilogue.Add => s + before[p * rows + r], VisionKernels.Epilogue.Gelu => Gelu(s), _ => s };
            }
            if (end == VisionKernels.Epilogue.Rotate)
                for (int r = 0; r < rows; r += 2)
                {
                    double u = wanted[p * rows + r], v = wanted[p * rows + r + 1], c = angles[p * 96 + r % 96], s = angles[p * 96 + r % 96 + 1];
                    wanted[p * rows + r] = u * c - v * s; wanted[p * rows + r + 1] = u * s + v * c;
                }
        });
        Assert.InRange(Error(wanted, got), 0, 1e-3);
        if (end == VisionKernels.Epilogue.Add) Assert.Equal(before[(patches * rows)..], gpu.Read<float>(y + patches * rows * 4, rows)); // rien au-delà des patchs demandés
    }

    /// <summary>x·Φ(x), par intégration de la densité normale.</summary>
    static double Gelu(double x)
    {
        const int n = 400; double h = x / n, sum = 0;
        for (int i = 0; i <= n; i++) sum += Math.Exp(-0.5 * i * h * i * h) * (i is 0 or n ? 1 : i % 2 == 1 ? 4 : 2);
        return x * (0.5 + sum * h / 3 / Math.Sqrt(2 * Math.PI));
    }

    [Fact]
    public void AttentionMatchesCpu()
    {
        const int patches = 330; // deux plages : 0..99 et 100..329
        var gpu = Card.Value; gpu.Use(); var random = new Random(4);
        Half[] q = Halves(Noise(random, (patches + 128) * Width, 2)), k = Halves(Noise(random, (patches + 128) * Width, 2)), v = Halves(Noise(random, (patches + 128) * Width));
        int[] tiles = [0, 100, 0, 100, 100, 128, 100, 230, 228, 102, 100, 230];
        nint output = gpu.Alloc((long)patches * Width * 2);
        gpu.Launch(gpu.Load(VisionKernels.Attention()), 3 * 16, Send(gpu, q), Send(gpu, k), Send(gpu, v), output, Send(gpu, tiles));
        var got = gpu.Read<Half>(output, patches * Width).Select(f => (double)f).ToArray(); var wanted = new double[patches * Width];
        Parallel.For(0, patches, p =>
        {
            int from = p < 100 ? 0 : 100, n = p < 100 ? 100 : 230;
            for (int h = 0; h < 16; h++)
            {
                var s = new double[n];
                for (int j = 0; j < n; j++) { for (int d = 0; d < 96; d++) s[j] += (double)q[p * Width + h * 96 + d] * (double)k[(from + j) * Width + h * 96 + d]; s[j] = Math.Exp(s[j] / Math.Sqrt(96)); }
                double sum = s.Sum();
                for (int d = 0; d < 96; d++) for (int j = 0; j < n; j++) wanted[p * Width + h * 96 + d] += s[j] / sum * (double)v[(from + j) * Width + h * 96 + d];
            }
        });
        Assert.InRange(Error(wanted, got), 0, 2e-3);
    }

    [Fact]
    public void NormMatchesCpu()
    {
        const int patches = 8;
        var gpu = Card.Value; gpu.Use(); var random = new Random(5);
        float[] h = Noise(random, patches * Width, 7).Select(f => f + 1).ToArray(), gain = Noise(random, Width), bias = Noise(random, Width);
        nint gh = Send(gpu, h), gg = Send(gpu, gain), gb = Send(gpu, bias), output = gpu.Alloc(patches * Width * 2);
        int[] places = [5, 1, 0, 3, 7, 2, 4, 6];
        double Wanted(int p, int c) { var row = h[(p * Width)..((p + 1) * Width)]; double m = row.Average(), s = row.Sum(x => (x - m) * (x - m)) / Width; return (row[c] - m) / Math.Sqrt(s + 1e-5) * gain[c] + bias[c]; }
        gpu.Launch(gpu.Load(VisionKernels.Norm(1e-5f, VisionKernels.Target.Shuffle)), patches, gh, gg, gb, output, Send(gpu, places));
        var got = gpu.Read<Half>(output, patches * Width);
        for (int p = 0; p < patches; p++)
            foreach (int c in new[] { 0, 255, 256, 1000, 1535 }) Assert.Equal(Wanted(p, c), (double)got[places[p] / 4 * 4 * Width + c * 4 + places[p] % 4], 2);
    }

    [Fact]
    public void PictureGridAndTokens()
    {
        Assert.Equal((22, 17), Picture.Grid(640, 488, 1024));
        Assert.True(Picture.Grid(8000, 10, 4096) is var (c, r) && c * r <= 4096 && r == 1);
        var flat = Enumerable.Repeat((byte)77, 100 * 60 * 3).ToArray();
        var a = new Picture(flat, 100, 60, 4096); flat[4000] = 200; var b = new Picture(flat, 100, 60, 4096);
        Assert.All(a.Pixels, p => Assert.Equal(77, p)); // un aplat reste un aplat
        Assert.Equal(a.Count, a.Tokens().Distinct().Count());
        Assert.All(a.Tokens(), t => Assert.True(t < 0));
        Assert.Empty(a.Tokens().Intersect(b.Tokens()));
    }
}
