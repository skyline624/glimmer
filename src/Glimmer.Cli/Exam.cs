using System.Diagnostics;
using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Nodes;

/// <summary>Mesure de l'équipe d'agents sur des problèmes à réponse unique ([{question, answer}]). Une même demande donne
/// l'agent seul (moyenne du tour aveugle), le vote majoritaire et l'équipe : la comparaison est appariée.
/// N'affiche que des comptes et des durées, jamais les énoncés ni les réponses.</summary>
static class Exam
{
    static bool Same(string? result, string answer) => result != null && Team.Normal(result) == Team.Normal(answer);

    public static async Task Run(string url, string path, int agents, int rounds, int budget, int skip, int count, bool solo, int parallel)
    {
        var gate = new Lock();
        using var http = new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
        var tasks = JsonNode.Parse(await File.ReadAllTextAsync(path))!.AsArray();
        int total = 0, vote = 0, any = 0, chosen = 0, final = 0, repaired = 0, broken = 0; int failures = 0, other = 0, otherRight = 0; double alone = 0, seconds = 0; long tokens = 0;
        await Parallel.ForEachAsync(tasks.Select((t, i) => (t!, i)).Skip(skip).Take(count), new ParallelOptions { MaxDegreeOfParallelism = solo ? parallel : 1 }, async (item, _) =>
        {
            var (task, index) = item; string answer = (string)task["answer"]!;
            var body = new JsonObject
            {
                ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = (string)task["question"]! + "\n\nEnd your answer with a line \"RESULT: \" followed by the bare result." }),
                ["seed"] = 1, ["max_tokens"] = solo ? Math.Min(131072, agents * budget) : budget,
            };
            if (!solo) body["swarm"] = new JsonObject { ["agents"] = agents, ["rounds"] = rounds, ["max_tokens"] = budget };
            var clock = Stopwatch.StartNew();
            using var response = await http.PostAsJsonAsync(url + "/v1/chat/completions", body);
            if (!response.IsSuccessStatusCode) { Interlocked.Increment(ref failures); Console.WriteLine($"{index + 1,3} : échec {(int)response.StatusCode}"); return; }
            var r = (await response.Content.ReadFromJsonAsync<JsonNode>())!;
            double took = clock.Elapsed.TotalSeconds; using var guard = gate.EnterScope(); seconds += took; total++;
            int used = (int)r["usage"]!["completion_tokens"]!; tokens += used;
            bool f = Same(Team.Last((string?)r["choices"]![0]!["message"]!["content"] ?? "", "RESULT"), answer); if (f) final++;
            if (solo) { Console.WriteLine($"{index + 1,3} : {(f ? "juste" : "faux ")}{((string?)r["choices"]![0]!["finish_reason"] == "length" ? " (budget épuisé)" : "")}, {used} jetons, {took:F0} s"); return; }
            var blind = r["swarm"]!["blind_results"]!.AsArray().Select(b => (string)b!).ToArray();
            if (blind.Length == 0) { other++; total--; Console.WriteLine($"{index + 1,3} : mode {(string?)r["swarm"]!["mode"]}, sans tour aveugle, réponse {(f ? "juste" : "faux ")}, {used} jetons, {took:F0} s"); if (f) { final--; otherRight++; } return; }
            var candidates = r["swarm"]!["candidates"]!.AsArray();
            int good = blind.Count(b => Same(b, answer)); alone += (double)good / Math.Max(1, blind.Length);
            var top = blind.Where(b => b.Length > 0).GroupBy(Team.Normal).OrderByDescending(g => g.Count()).FirstOrDefault();
            bool v = Same(top?.Key, answer), c = candidates.Count > 0 && Same((string?)candidates[0]!["result"], answer);
            if (v) vote++; if (good > 0) any++; if (c) chosen++; if (f && !v) repaired++; if (!f && v) broken++;
            Console.WriteLine($"{index + 1,3} : seuls {good}/{blind.Length}, vote {(v ? "juste" : "faux ")}, retenu {(c ? "juste" : "faux ")}, réponse {(f ? "juste" : "faux ")}, {candidates.Count} propositions, {(int)r["swarm"]!["agents"]!} agents, {used} jetons, {took:F0} s ({(string?)r["swarm"]!["mode"]})");
        });
        Console.WriteLine(solo ? $"total : {final}/{total} justes, {tokens / Math.Max(1, total)} jetons et {seconds / Math.Max(1, total):F0} s par problème"
            : $"total : seul {100 * alone / Math.Max(1, total):F1} %, vote {vote}/{total}, équipe {final}/{total} (retenu {chosen}, trouvé par au moins un {any}) ; corrigés {repaired}, abîmés {broken} ; {tokens / Math.Max(1, total)} jetons et {seconds / Math.Max(1, total):F0} s par problème ; {otherRight}/{other} justes sans tour aveugle, {failures} échecs");
    }
}
