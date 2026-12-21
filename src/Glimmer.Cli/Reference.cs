using System.Diagnostics;
using System.Net.Http.Json;
using System.Text.Json;
using Glimmer;

/// <summary>Référence d'exactitude produite par llama-server (même GGUF, sans brouillon) puis comparaison en forçage :
/// on rejoue les jetons de la référence et on compare la distribution à chaque position.</summary>
static class Reference
{
    internal record Case(string Name, int[] Prompt, int[] Tokens, int[][] TopTokens, double[][] TopLogprobs);

    static readonly string[] Texts =
    [
        "La photosynthèse est le processus par lequel les plantes", "def fibonacci(n):\n    \"\"\"Retourne le n-ième nombre de Fibonacci.\"\"\"\n",
        "The history of the printing press begins in", "Pour compiler un projet .NET en ligne de commande, il faut",
        "public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)\n{\n", "Les trois lois de Newton décrivent",
        "Once upon a time, in a small village by the sea,", "Explique la différence entre la mémoire vive et le stockage :",
    ];

    public static async Task Create(string url, string sources, string path)
    {
        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(20) };
        async Task<JsonElement> Post(string route, object body) { var r = await http.PostAsJsonAsync(url + route, body); r.EnsureSuccessStatusCode(); return await r.Content.ReadFromJsonAsync<JsonElement>(); }
        async Task<int[]> Tokens(string text) => (await Post("/tokenize", new { content = text, add_special = true })).GetProperty("tokens").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        string code = string.Join("\n", Directory.GetFiles(sources, "*.md", SearchOption.AllDirectories).Order(StringComparer.Ordinal).Select(File.ReadAllText));
        int[] all = await Tokens(code[..Math.Min(code.Length, 200_000)]);
        var prompts = new List<(string, int[])>();
        for (int i = 0; i < Texts.Length; i++) prompts.Add(($"court-{i}", await Tokens(Texts[i])));
        foreach (int n in new[] { 500, 2040, 6000, 20000 }) prompts.Add(($"long-{n}", all[..n]));
        var cases = new List<Case>();
        foreach (var (name, prompt) in prompts)
        {
            var r = await Post("/completion", new { prompt, n_predict = 128, temperature = 0, top_k = 1, n_probs = 10, cache_prompt = false, return_tokens = true, ignore_eos = true });
            var probs = r.GetProperty("completion_probabilities").EnumerateArray().Select(p => p.GetProperty("top_logprobs").EnumerateArray().ToArray()).ToArray();
            cases.Add(new(name, prompt, r.GetProperty("tokens").EnumerateArray().Select(e => e.GetInt32()).ToArray(),
                probs.Select(p => p.Select(e => e.GetProperty("id").GetInt32()).ToArray()).ToArray(), probs.Select(p => p.Select(e => e.GetProperty("logprob").GetDouble()).ToArray()).ToArray()));
            Console.WriteLine($"{name} : {prompt.Length} jetons");
        }
        await File.WriteAllTextAsync(path, JsonSerializer.Serialize(cases));
    }

    public static async Task<int> CompareTokens(string model, string url, string sources)
    {
        using var file = new Gguf(model); var tokenizer = new Tokenizer(file); using var http = new HttpClient();
        var texts = Directory.EnumerateFiles(sources, "*.*", SearchOption.AllDirectories).Where(f => Path.GetExtension(f) is ".md" or ".cpp" or ".py" or ".txt" or ".jinja" or ".json" && new FileInfo(f).Length < 300_000)
            .Order(StringComparer.Ordinal).Where((_, i) => i % 7 == 0).Take(300).Select(File.ReadAllText).ToList();
        texts.Add("Où est l'été ? Ça coûte 12 345,67 €… 日本語のテキスト、中文字符。 Привет, мир! مرحبا بالعالم 🎉👨‍👩‍👧 e\u0301te\u0301 I'LL we've\r\n\r\n\t  fin   ");
        int bad = 0; long total = 0; double ms = 0;
        foreach (var t in texts)
        {
            var r = await http.PostAsJsonAsync(url + "/tokenize", new { content = t, add_special = false, parse_special = false });
            int[] wanted = (await r.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("tokens").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            var clock = Stopwatch.StartNew(); var got = tokenizer.Encode(t); ms += clock.Elapsed.TotalMilliseconds; total += got.Count;
            if (tokenizer.Decode(got) != t) { bad++; Console.WriteLine("aller-retour infidèle"); }
            if (!got.SequenceEqual(wanted)) { bad++; int i = got.Zip(wanted).TakeWhile(p => p.First == p.Second).Count(); Console.WriteLine($"écart au jeton {i} : « {tokenizer.Decode(got.Skip(i).Take(4))} » / « {tokenizer.Decode(wanted.Skip(i).Take(4))} »"); }
        }
        Console.WriteLine($"{texts.Count} textes, {total} jetons, {bad} écarts, {total / ms / 1000:F2} million de jetons/s");
        return bad == 0 ? 0 : 1;
    }

    public static bool Compare(Engine engine, string path, int chunk)
    {
        var cases = JsonSerializer.Deserialize<Case[]>(File.ReadAllText(path))!;
        int agree = 0, total = 0, near = 0; double deviation = 0, worst = 0, divergence = 0;
        foreach (var c in cases)
        {
            var s = engine.Create();
            var clock = Stopwatch.StartNew();
            Candidates[] last = [];
            for (int o = 0; o < c.Prompt.Length; o += chunk)
                last = engine.Forward(c.Prompt.Skip(o).Take(chunk).Select((t, i) => new Step(s, t, o + i == c.Prompt.Length - 1)).ToArray());
            double prefill = c.Prompt.Length / clock.Elapsed.TotalSeconds;
            int ok = 0, first = -1; double sum = 0, kl = 0;
            for (int i = 0; i < c.Tokens.Length; i++)
            {
                var n = last[0];
                double Log(int token) { int k = Array.IndexOf(n.Tokens, token); return k < 0 ? -30 : n.Logits[k] - n.LogSum; }
                double delta = Math.Abs(Log(c.TopTokens[i][0]) - c.TopLogprobs[i][0]);
                sum += delta; worst = Math.Max(worst, delta);
                for (int k = 0; k < 10; k++) kl += Math.Exp(c.TopLogprobs[i][k]) * (c.TopLogprobs[i][k] - Log(c.TopTokens[i][k]));
                if (n.Tokens[0] == c.TopTokens[i][0]) ok++;
                else { if (first < 0) first = i; if (c.TopLogprobs[i][0] - c.TopLogprobs[i][1] < 0.25) near++; }
                last = engine.Forward([new(s, c.Tokens[i], true)]);
            }
            Console.WriteLine($"{c.Name,-11} {c.Prompt.Length,6} jetons, préremplissage {prefill,6:F0} j/s : accord {ok}/{c.Tokens.Length}, première différence {first}, écart logprob {sum / c.Tokens.Length:F4}, KL {kl / c.Tokens.Length:F5}");
            agree += ok; total += c.Tokens.Length; deviation += sum; divergence += kl;
            engine.Release(s);
        }
        Console.WriteLine($"total : accord {agree}/{total} ({100.0 * agree / total:F2} %), dont {near} désaccords sur quasi-égalité ; écart logprob {deviation / total:F4} (max {worst:F2}), KL {divergence / total:F5}");
        return agree >= 0.97 * total && divergence / total < 0.01;
    }
}
