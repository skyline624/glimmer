using System.Collections.Concurrent;
using System.Diagnostics;
using System.Net.Http.Json;
using System.Text.Json;

/// <summary>Charge multi-agent contre n'importe quel serveur compatible OpenAI : consignes communes, historique propre à
/// chaque agent, plusieurs tours avec ajout d'un résultat à chaque tour.</summary>
static class Load
{
    static string Words(Random r, int tokens)
    {
        string[] words = ["module", "serveur", "requête", "memory", "function", "erreur", "fichier", "return", "valeur", "client", "données", "index", "update", "table", "réseau", "status", "cache", "value", "test", "build"];
        return string.Join(' ', Enumerable.Range(0, tokens * 4 / 5).Select(_ => words[r.Next(words.Length)] + (r.Next(9) == 0 ? r.Next(100).ToString() : "")));
    }

    public static async Task Run(string url, int agents, int turns, int shared, int history, int added, int output)
    {
        using var http = new HttpClient(new SocketsHttpHandler { MaxConnectionsPerServer = agents }) { Timeout = TimeSpan.FromHours(1) };
        string system = Words(new(1), shared);
        var first = new ConcurrentBag<double>(); var later = new ConcurrentBag<double>(); var gaps = new ConcurrentBag<double>(); var speeds = new ConcurrentBag<double>();
        long prompt = 0, cached = 0, produced = 0; int failures = 0;
        var clock = Stopwatch.StartNew();
        await Task.WhenAll(Enumerable.Range(0, agents).Select(async a =>
        {
            var r = new Random(1000 + a);
            var messages = new List<object> { new { role = "system", content = system }, new { role = "user", content = Words(r, history) + "\nRésume puis continue l'analyse en détail." } };
            for (int t = 0; t < turns; t++)
            {
                var sent = clock.Elapsed.TotalMilliseconds; double last = 0, begin = 0; int count = 0; var text = new System.Text.StringBuilder(); var thought = new System.Text.StringBuilder();
                try
                {
                    using var message = new HttpRequestMessage(HttpMethod.Post, url + "/v1/chat/completions")
                    {
                        Content = JsonContent.Create(new { model = "muse-glimmer", messages, max_tokens = output, stream = true, ignore_eos = true, temperature = 0.7, stream_options = new { include_usage = true }, reasoning_effort = "low", chat_template_kwargs = new { reasoning_effort = "low" } }),
                    };
                    using var response = await http.SendAsync(message, HttpCompletionOption.ResponseHeadersRead);
                    response.EnsureSuccessStatusCode();
                    using var reader = new StreamReader(await response.Content.ReadAsStreamAsync());
                    while (await reader.ReadLineAsync() is { } line)
                    {
                        if (!line.StartsWith("data: {")) continue;
                        using var d = JsonDocument.Parse(line.AsMemory(6));
                        if (d.RootElement.TryGetProperty("usage", out var u) && u.ValueKind == JsonValueKind.Object)
                        {
                            Interlocked.Add(ref prompt, u.GetProperty("prompt_tokens").GetInt32()); count = u.GetProperty("completion_tokens").GetInt32(); Interlocked.Add(ref produced, count);
                            if (u.TryGetProperty("prompt_tokens_details", out var p) && p.ValueKind == JsonValueKind.Object && p.TryGetProperty("cached_tokens", out var c)) Interlocked.Add(ref cached, c.GetInt32());
                        }
                        foreach (var choice in d.RootElement.GetProperty("choices").EnumerateArray())
                            if (choice.TryGetProperty("delta", out var delta))
                            {
                                bool some = false;
                                if (delta.TryGetProperty("content", out var v) && v.ValueKind == JsonValueKind.String && v.GetString()!.Length > 0) { text.Append(v.GetString()); some = true; }
                                if (delta.TryGetProperty("reasoning_content", out v) && v.ValueKind == JsonValueKind.String) { thought.Append(v.GetString()); some = true; }
                                if (!some) continue;
                                double now = clock.Elapsed.TotalMilliseconds;
                                if (last == 0) { (t == 0 ? first : later).Add(now - sent); begin = now; } else gaps.Add(now - last);
                                last = now;
                            }
                    }
                    if (last > begin) speeds.Add((count - 1) * 1000 / (last - begin));
                }
                catch (Exception e) { Interlocked.Increment(ref failures); Console.WriteLine($"agent {a} : {e.Message}"); return; }
                messages.Add(new { role = "assistant", content = text.Length > 0 ? text.ToString() : "…", reasoning_content = thought.ToString() });
                messages.Add(new { role = "user", content = "Résultat de l'outil : " + Words(r, added) + "\nContinue." });
            }
        }));
        double seconds = clock.Elapsed.TotalSeconds;
        static string P(IEnumerable<double> v, string unit = "ms") { var s = v.Order().ToArray(); return s.Length == 0 ? "-" : $"p50 {s[s.Length / 2]:F0} {unit}, p95 {s[Math.Min(s.Length - 1, s.Length * 95 / 100)]:F0} {unit}"; }
        Console.WriteLine($"{agents} agents × {turns} tours : {produced / seconds:F0} jetons/s produits, {(prompt - cached) / seconds:F0} jetons/s d'invite calculés, {100.0 * cached / Math.Max(1, prompt):F0} % d'invites reprises, {seconds:F1} s, {failures} échecs");
        Console.WriteLine($"  premier jeton : 1er tour {P(first)} ; suivants {P(later)} ; entre jetons {P(gaps)} ; par agent {P(speeds, "j/s")}");
    }
}
