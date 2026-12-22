using System.Numerics;
using System.Runtime.InteropServices;
using Glimmer;

/// <summary>Encodeur d'image recalculé en FP32 sur le processeur, sans aucun code commun avec les noyaux : arbitre du
/// contrôle d'exactitude. Lent, réservé aux petites images.</summary>
static unsafe class Exact
{
    const int Width = 1536, Head = 96;

    static float[] Read(Gguf file, string name)
    {
        var t = file[name]; byte* p = file.Pointer(t); var r = new float[t.Shape.Aggregate(1L, (a, b) => a * b)];
        Parallel.For(0, r.Length / 32, i =>
        {
            for (int k = 0; k < 32; k++)
                r[i * 32 + k] = t.Type switch
                {
                    GgufType.F32 => ((float*)p)[i * 32 + k],
                    GgufType.BF16 => BitConverter.Int32BitsToSingle(((ushort*)p)[i * 32 + k] << 16),
                    GgufType.Q4_1 => (float)*(Half*)(p + i * 20) * (p[i * 20 + 4 + k % 16] >> k / 16 * 4 & 15) + (float)*(Half*)(p + i * 20 + 2),
                    GgufType.Q8_0 => (float)*(Half*)(p + i * 34) * (sbyte)p[i * 34 + 2 + k],
                    _ => throw new NotSupportedException(),
                };
        });
        return r;
    }

    static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var u = MemoryMarshal.Cast<float, Vector<float>>(a); var v = MemoryMarshal.Cast<float, Vector<float>>(b); var s = Vector<float>.Zero;
        for (int i = 0; i < u.Length; i++) s += u[i] * v[i];
        float sum = Vector.Sum(s);
        for (int i = u.Length * Vector<float>.Count; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }

    static float[] Multiply(float[] w, float[] x, int columns, float[]? bias = null)
    {
        int rows = w.Length / columns, n = x.Length / columns; var y = new float[n * rows];
        Parallel.For(0, n, i => { for (int r = 0; r < rows; r++) y[i * rows + r] = Dot(w.AsSpan(r * columns, columns), x.AsSpan(i * columns, columns)) + (bias?[r] ?? 0); });
        return y;
    }

    static float[] Norm(float[] x, float[] gain, float[] bias)
    {
        var y = new float[x.Length];
        Parallel.For(0, x.Length / Width, i =>
        {
            var v = x.AsSpan(i * Width, Width); double mean = 0, s = 0;
            foreach (float f in v) mean += f; mean /= Width;
            foreach (float f in v) s += (f - mean) * (f - mean);
            double k = 1 / Math.Sqrt(s / Width + 1e-5);
            for (int c = 0; c < Width; c++) y[i * Width + c] = (float)((v[c] - mean) * k) * gain[c] + bias[c];
        });
        return y;
    }

    static float[] Gelu(float[] x)
    {
        Parallel.For(0, x.Length, i =>
        {
            double z = Math.Abs(x[i]) / Math.Sqrt(2), t = 1 / (1 + 0.3275911 * z);
            double half = 0.5 * t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.Exp(-z * z);
            x[i] = (float)(x[i] * (x[i] < 0 ? half : 1 - half));
        });
        return x;
    }

    /// <summary>Patchs en ordre de lecture ordinaire ; les fenêtres sont un masque sur l'attention.</summary>
    public static float[] Encode(Gguf file, Picture p)
    {
        int n = p.Patches, across = p.Columns;
        var pixels = new float[n * 588];
        for (int i = 0; i < n; i++)
            for (int k = 0; k < 588; k++)
                pixels[i * 588 + k] = p.Pixels[((i / across * 14 + k / 14 % 14) * across * 14 + i % across * 14 + k % 14) * 3 + k / 196] / 127.5f - 1;
        float[] w0 = file.Floats("v.patch_embd.weight"), w1 = file.Floats("v.patch_embd.weight.1"), table = file.Floats("v.position_embd.weight");
        var x = Multiply(w0.Zip(w1, (a, b) => a + b).ToArray(), pixels, 588);
        for (int i = 0; i < n; i++)
        {
            double u = (i % across + 0.5) * 32 / across - 0.5, v = (i / across + 0.5) * 32 / p.Rows - 0.5;
            int u0 = (int)Math.Floor(u), v0 = (int)Math.Floor(v);
            for (int c = 0; c < Width; c++)
            {
                float At(int yy, int xx) => table[(Math.Clamp(yy, 0, 31) * 32 + Math.Clamp(xx, 0, 31)) * Width + c];
                x[i * Width + c] += (float)((1 - v + v0) * ((1 - u + u0) * At(v0, u0) + (u - u0) * At(v0, u0 + 1)) + (v - v0) * ((1 - u + u0) * At(v0 + 1, u0) + (u - u0) * At(v0 + 1, u0 + 1)));
            }
        }
        x = Norm(x, file.Floats("v.pre_ln.weight"), file.Floats("v.pre_ln.bias"));
        void Turn(float[] q) => Parallel.For(0, n, i =>
        {
            for (int c = 0; c < Width; c += 2)
            {
                int j = c % Head / 2; int at = j < 24 ? i % across + 1 : i / across + 1;
                var (sin, cos) = Math.SinCos(at * Math.Pow(10000, -(j % 24) / 24.0));
                double a = q[i * Width + c], b = q[i * Width + c + 1];
                q[i * Width + c] = (float)(a * cos - b * sin); q[i * Width + c + 1] = (float)(a * sin + b * cos);
            }
        });
        for (int l = 0; l < 50; l++)
        {
            string b = $"v.blk.{l}."; bool global = l % 4 == 3 || l == 49;
            float[] M(string name, float[] input, int columns) => Multiply(Read(file, b + name + ".weight"), input, columns, file.Floats(b + name + ".bias"));
            var z = Norm(x, file.Floats(b + "ln1.weight"), file.Floats(b + "ln1.bias"));
            float[] q = M("attn_q", z, Width), k = M("attn_k", z, Width), v = M("attn_v", z, Width), o = new float[z.Length];
            Turn(q); Turn(k);
            Parallel.For(0, n, i =>
            {
                var s = new double[n];
                for (int h = 0; h < Width; h += Head)
                {
                    double top = double.NegativeInfinity, sum = 0;
                    for (int j = 0; j < n; j++)
                    {
                        bool seen = global || i % across / 32 == j % across / 32 && i / across / 32 == j / across / 32;
                        s[j] = seen ? Dot(q.AsSpan(i * Width + h, Head), k.AsSpan(j * Width + h, Head)) / Math.Sqrt(Head) : double.NegativeInfinity;
                        top = Math.Max(top, s[j]);
                    }
                    for (int j = 0; j < n; j++) sum += s[j] = Math.Exp(s[j] - top);
                    for (int j = 0; j < n; j++) { float f = (float)(s[j] / sum); if (f != 0) for (int c = h; c < h + Head; c++) o[i * Width + c] += f * v[j * Width + c]; }
                }
            });
            o = M("attn_out", o, Width);
            for (int i = 0; i < x.Length; i++) x[i] += o[i];
            o = M("ffn_down", Gelu(M("ffn_up", Norm(x, file.Floats(b + "ln2.weight"), file.Floats(b + "ln2.bias")), Width)), 8960);
            for (int i = 0; i < x.Length; i++) x[i] += o[i];
        }
        x = Norm(x, file.Floats("v.post_ln.weight"), file.Floats("v.post_ln.bias"));
        var merged = new float[x.Length];
        for (int i = 0; i < n; i++)
        {
            int px = i % across, py = i / across, token = py / 2 * (across / 2) + px / 2;
            for (int c = 0; c < Width; c++) merged[token * 4 * Width + c * 4 + py % 2 * 2 + px % 2] = x[i * Width + c];
        }
        return Multiply(Read(file, "mm.2.weight"), Gelu(Multiply(Read(file, "mm.1.weight"), Gelu(Multiply(Read(file, "mm.0.weight"), merged, 4 * Width)), 4096)), 4096);
    }
}
