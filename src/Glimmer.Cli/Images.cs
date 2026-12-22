using System.Diagnostics;
using System.Runtime.InteropServices;
using Glimmer;
using SkiaSharp;

/// <summary>Lecture des images reçues (JPEG, PNG, WebP, GIF, BMP) et contrôle de l'encodeur.</summary>
static class Images
{
    const long MaxPixels = 100_000_000;

    public static Picture Decode(byte[] file, int maxTokens)
    {
        using var data = SKData.CreateCopy(file);
        using var codec = SKCodec.Create(data) ?? throw new BadRequest("Image illisible : JPEG, PNG, WebP, GIF ou BMP attendu.");
        int width = codec.Info.Width, height = codec.Info.Height;
        if ((long)width * height > MaxPixels) throw new BadRequest($"Image de {width}×{height} pixels : {MaxPixels / 1_000_000} millions au plus.");
        using var bitmap = new SKBitmap(new SKImageInfo(width, height, SKColorType.Rgba8888, SKAlphaType.Unpremul, SKColorSpace.CreateSrgb()));
        if (codec.GetPixels(bitmap.Info, bitmap.GetPixels()) != SKCodecResult.Success) throw new BadRequest("Image incomplète ou corrompue.");
        // Orientation EXIF : 1 à 8, les quatre dernières échangent largeur et hauteur.
        int o = (int)codec.EncodedOrigin - 1; bool swap = o >= 4;
        int w = swap ? height : width, h = swap ? width : height;
        var source = MemoryMarshal.Cast<byte, uint>(bitmap.GetPixelSpan()).ToArray();
        var pixels = new byte[w * h * 3];
        Parallel.For(0, h, y =>
        {
            for (int x = 0; x < w; x++)
            {
                int u = swap ? y : x, v = swap ? x : y;
                if (o is 1 or 2 or 6 or 7) u = width - 1 - u;
                if (o is 2 or 3 or 5 or 6) v = height - 1 - v;
                uint p = source[v * width + u], alpha = p >> 24;
                // Transparence : posée sur du blanc, sinon un texte noir sur fond transparent serait invisible.
                for (int c = 0; c < 3; c++) pixels[(y * w + x) * 3 + c] = (byte)(((p >> 8 * c & 255) * alpha + 255 * (255 - alpha) + 127) / 255);
            }
        });
        return new(pixels, w, h, maxTokens);
    }

    /// <summary>Compare aux vecteurs écrits par llama.cpp (MTMD_DEBUG_EMBEDDINGS=fichier) : image.png à côté de image.bin.</summary>
    public static int Check(string encoder, string folder, bool thorough)
    {
        var gpu = new Gpu(0); var clock = Stopwatch.StartNew();
        var vision = new Vision(gpu, encoder, 4096); gpu.Wait();
        Console.WriteLine($"chargement {clock.Elapsed.TotalSeconds:F1} s, {gpu.Allocated >> 20} Mio");
        double worst = 0; var all = new List<Picture>(); var wanted = new List<float[]>();
        foreach (var path in Directory.GetFiles(folder, "*.bin").Order(StringComparer.Ordinal))
        {
            string image = Path.ChangeExtension(path, ".png");
            if (!File.Exists(image)) continue;
            var bytes = File.ReadAllBytes(path); int tokens = BitConverter.ToInt32(bytes);
            var picture = Decode(File.ReadAllBytes(image), 1024); // plafond par défaut de llama.cpp
            if (picture.Count != tokens) { Console.WriteLine($"{Path.GetFileName(image)} : {picture.Count} jetons, {tokens} attendus"); worst = 1; continue; }
            all.Add(picture); wanted.Add(MemoryMarshal.Cast<byte, float>(bytes.AsSpan(8)).ToArray());
        }
        double Report(string name, Picture p, float[] got, float[] w)
        {
            double error = 0, norm = 0; var cosines = new double[p.Count];
            for (int t = 0; t < p.Count; t++)
            {
                double ab = 0, aa = 0, bb = 0;
                for (int i = t * Engine.Width; i < (t + 1) * Engine.Width; i++) { double a = got[i], b = w[i]; ab += a * b; aa += a * a; bb += b * b; error += (a - b) * (a - b); }
                norm += bb; cosines[t] = double.IsNaN(ab) ? -1 : ab / Math.Sqrt(aa * bb);
            }
            Array.Sort(cosines);
            Console.WriteLine($"  {name,-22} erreur relative {Math.Sqrt(error / norm):F4}, cosinus minimal {cosines[0]:F4}, 5 % {cosines[p.Count / 20]:F4}, médian {cosines[p.Count / 2]:F5}");
            return 1 - cosines[p.Count / 20];
        }
        void Encode(params Picture[] p) { vision.Begin(p); vision.Advance(vision.Layers); }
        using var file = new Gguf(encoder);
        foreach (var (p, llama) in all.Zip(wanted))
        {
            Console.WriteLine($"{p.Columns}×{p.Rows} patchs, {p.Count} jetons");
            Encode(p); var got = p.Embeddings!;
            Report("Glimmer / llama.cpp", p, got, llama);
            if (p.Patches > (thorough ? 2000 : 500)) continue; // plusieurs minutes de calcul au-delà
            var exact = Exact.Encode(file, p);
            worst = Math.Max(worst, Report("Glimmer / FP32", p, got, exact));
            Report("llama.cpp / FP32", p, llama, exact);
        }
        // Un lot de plusieurs images donne exactement les mêmes vecteurs que chaque image seule.
        var alone = all.Select(p => p.Embeddings!).ToArray(); Encode([.. all]);
        bool same = all.Zip(alone).All(t => t.First.Embeddings!.AsSpan().SequenceEqual(t.Second));
        Console.WriteLine($"lot identique aux images seules : {(same ? "oui" : "non")}");
        if (!same) worst = 1;
        var random = new Random(1);
        foreach (var (w, h) in new[] { (448, 448), (896, 896), (1920, 1080), (2560, 1600), (4000, 3000) })
        {
            var noise = new byte[w * h * 3]; random.NextBytes(noise);
            clock.Restart(); var p = new Picture(noise, w, h, vision.MaxTokens); double prepare = clock.Elapsed.TotalMilliseconds;
            Encode(p);
            const int turns = 5;
            clock.Restart(); for (int i = 0; i < turns; i++) Encode(p); double ms = clock.Elapsed.TotalMilliseconds / turns;
            Console.WriteLine($"{w}×{h} : {p.Count} jetons, préparation {prepare:F0} ms, encodage {ms:F1} ms ({p.Count / ms * 1000:F0} jetons/s)");
        }
        gpu.Profile = new(); Encode(all.Count > 0 ? all[^1] : throw new FileNotFoundException("Aucune référence.")); gpu.Profile.Collect(gpu);
        foreach (var (name, (n, ms)) in gpu.Profile.Totals.OrderByDescending(t => t.Value.Ms)) Console.WriteLine($"  {name,-40} {n,4} {ms,8:F2} ms");
        Console.WriteLine("  registres : " + string.Join(", ", vision.Kernels.Select(k => $"{k.Name} {k.Registers}")));
        return worst < 0.01 ? 0 : 1;
    }
}
