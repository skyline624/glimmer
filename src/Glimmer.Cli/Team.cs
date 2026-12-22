using System.Diagnostics;
using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Glimmer;

/// <param name="Agents">Agents de l'équipe complète ; elle n'est déployée qu'en cas de doute des éclaireurs.</param>
/// <param name="Rounds">Interventions au plus par agent dans la discussion.</param>
/// <param name="Budget">Jetons au plus par agent pour trouver son résultat ; un quart de plus par intervention.</param>
/// <param name="Quorum">Part des agents dont l'accord suffit pour arrêter les autres.</param>
sealed record TeamOptions(int Agents = 8, int Rounds = 3, int Budget = 32768, double Quorum = 0.75)
{
    /// <summary>Lit le champ « swarm » : true, un nombre d'agents, ou {agents, rounds, max_tokens}. Null : pas d'équipe.</summary>
    public static TeamOptions? Parse(JsonNode? node, bool named)
    {
        var d = new TeamOptions();
        TeamOptions? o = node switch
        {
            null => named ? d : null,
            JsonObject j => new((int?)j["agents"] ?? d.Agents, (int?)j["rounds"] ?? d.Rounds, (int?)j["max_tokens"] ?? d.Budget, (double?)j["quorum"] ?? d.Quorum),
            JsonValue v when v.TryGetValue(out bool on) => on ? d : null,
            JsonValue v when v.TryGetValue(out int n) => d with { Agents = n },
            _ => throw new BadRequest("swarm : true, un nombre d'agents ou un objet {agents, rounds, max_tokens, quorum} attendu."),
        };
        if (o != null && (o.Agents is < 8 or > 64 || o.Rounds is < 0 or > 4 || o.Budget is < 256 or > 65536 || o.Quorum is not (> 0.5 and <= 1))) throw new BadRequest("swarm : agents de 8 à 64, rounds de 0 à 4, max_tokens de 256 à 65536, quorum de 0,5 (exclu) à 1.");
        return o;
    }
}

/// <summary>Équipe d'agents derrière une seule demande. Règles imposées par le moteur, et non demandées au modèle :
/// – trois éclaireurs répondent d'abord, sans se voir ; le reste de l'équipe n'est déployé que s'ils divergent ou peinent ;
/// – chaque agent cherche à l'aveugle jusqu'à son premier résultat, ou jusqu'à la moitié de son budget s'il est bloqué ;
/// – les messages arrivent ensuite d'eux-mêmes dans son contexte, et seul un désaccord le fait intervenir ;
/// – un agent ne change de résultat qu'en nommant l'étape fausse ; aucun décompte des partisans n'est montré.</summary>
sealed class Team(Scheduler scheduler, Tokenizer tokenizer, TeamOptions options, JsonArray? tools, Action<string> report, CancellationToken cancel)
{
    const int PostLength = 1600, Reserve = 24576, Scouts = 3, Shown = 10;
    static readonly string[] Angles =
    [
        "Work forward from the given facts, step by step.", "Work backward from what is asked.", "Reformulate the request in a different framework before solving it.",
        "Enumerate cases or possibilities explicitly and check each one.", "Start with a small or simplified version, then generalise carefully.",
        "Look for the most likely trap or misreading first, then solve while avoiding it.", "Use a structural argument: symmetry, invariants, constraints, or known principles.",
        "Do the most direct computation or construction possible and double-check every number and detail.",
    ];

    public sealed class Candidate
    {
        public required string Result { get; init; }
        /// <summary>Agents arrivés seuls à ce résultat.</summary>
        public int Support { get; set; }
        /// <summary>Agents qui le défendent à la fin.</summary>
        public int Final { get; set; }
        public double Score { get; set; }
    }
    /// <param name="Context">Conversation complète de l'agent, dont l'état reste en cache : il peut reprendre sans rien relire.</param>
    sealed record Reply(string Text, string Result, bool Complete, int[] Context);
    sealed record Post(int Author, string Text, string Result);
    sealed class Member(int number)
    {
        public int Number => number;
        public int[] Context = [];
        public string Position = "";
        public int Read, Turns;
        public bool Blind = true, Searching = true;
    }

    public List<string> Blind { get; } = [];
    public List<Candidate> Candidates { get; } = [];
    public string Mode { get; private set; } = "solve";
    int agents, tokens;
    public int Agents => agents;
    public int Tokens => tokens;

    // ---- Conversations -----------------------------------------------------------------------------------------

    int[] Note(string text) => [tokenizer.Start, .. tokenizer.Encode("system"), tokenizer.Message, .. tokenizer.Encode(text), tokenizer.EndTurn];
    int[] Begin(string header) => [tokenizer.Start, .. tokenizer.Encode("assistant" + header), .. header.Length > 0 ? new[] { tokenizer.Message } : []];

    async Task<(List<int> Tokens, Finish Finish)> Generate(int[] prompt, int[] checkpoints, int limit, int seed, CancellationToken stop, bool keep = false)
    {
        var produced = new List<int>(); var done = new TaskCompletionSource<(Finish, string?)>(TaskCreationOptions.RunContinuationsAsynchronously);
        scheduler.Submit(new()
        {
            Prompt = prompt, Images = images, Checkpoints = checkpoints, Transient = !keep, MaxTokens = limit, Cancel = stop,
            Sampling = sampling with { Temperature = Math.Max(sampling.Temperature, 0.7f), Seed = sampling.Seed is int s ? s + seed : null },
            StopTokens = [tokenizer.EndTurn, tokenizer.End], OnToken = p => { produced.Add(p.Token); return true; }, OnEnd = (f, e) => done.SetResult((f, e)),
        });
        var (finish, error) = await done.Task;
        Interlocked.Add(ref tokens, produced.Count);
        cancel.ThrowIfCancellationRequested();
        if (finish == Finish.Error) throw new InvalidOperationException(error);
        return (produced, finish);
    }

    const string Conclude = "Your time is up. Conclude now from the work above, in at most 150 words: state the decisive argument, what is unproven, then the required last lines.";

    const string Ending = "In your final message give the decisive argument in at most 200 words, flag anything you did not check, and end with a line \"RESULT: \" followed by the bare result only, on that same line. Write \"RESULT: UNDETERMINED\" if you did not reach one.";
    const string Partial = "Pause here and report to your teammates in at most 150 words: what you established, what you ruled out, and where you are stuck. End with \"RESULT: UNDETERMINED\", or with \"RESULT: \" and the bare result only if you have actually established it. You will be able to continue afterwards.";
    const string Debate = """
At least one teammate reached a different result. Find where the reasoning splits: test both results on a case where they differ, or name the exact step that is wrong, in theirs or in yours. Repeating steps already done does not count as a check, and neither do a confident tone or agreement between teammates. Keep your result unless you can name the specific error in it. Do not call tools.
In at most 200 words, give only new information. End with three lines:
"CHECKED: " followed by what you verified by a different method, or NONE
"ERROR: " followed by the specific wrong step in your own earlier result, or NONE
"RESULT: " followed by the bare result you now hold, on that same line
""";

    /// <summary>L'agent a-t-il rempli cette ligne autrement que par « rien » ?</summary>
    internal static bool Named(string text, string line) => Last(text, line) is { Length: > 0 } v && !Regex.IsMatch(v, @"^\W*(none|nothing|no|n/a|not checked|no error)\b.{0,20}$", RegexOptions.IgnoreCase);

    /// <summary>Messages à lire : les deux derniers par résultat, ceux qui contredisent l'agent d'abord.</summary>
    static string Board(Post[] unread, string position) => "Messages from teammates working on the same request. Any of them may be wrong.\n\n" + string.Join("\n\n",
        unread.GroupBy(p => Normal(p.Result)).SelectMany(g => g.TakeLast(2)).OrderBy(p => p.Result.Length == 0 || Normal(p.Result) == Normal(position)).Take(Shown).Select(p => $"[Agent {p.Author}]\n{Cut(p.Text, PostLength)}"));

    /// <summary>Fait travailler un agent depuis le tableau `shared`. S'il épuise son budget, il est arrêté et conclut avec
    /// ce qu'il a, à partir de son propre état.</summary>
    /// <returns>Null si le tour a été arrêté avant sa conclusion.</returns>
    async Task<Reply?> Work(int[] shared, string assignment, int budget, int seed, CancellationToken stop, string conclude = Conclude, int more = 700, bool keep = false)
    {
        int[] prompt = [.. shared, .. Note(assignment), .. Begin("")];
        var (produced, finish) = await Generate(prompt, [shared.Length], budget, seed, stop, keep);
        if (finish == Finish.Cancelled) return null;
        var output = new ChatOutput(tokenizer, tools, [], null); var text = new StringBuilder();
        foreach (int t in produced) text.Append(output.Feed(t).Content);
        text.Append(output.Close());
        foreach (var c in output.Calls) text.Append($"\nProposed tool call: {c.Name}({c.Arguments})");
        int[] context = [.. prompt, .. produced];
        bool complete = finish == Finish.Stop && text.Length > 0;
        if (!complete)
        {
            int[] closing = produced.Count > 0 && (produced[^1] == tokenizer.EndTurn || produced[^1] == tokenizer.EndMessage) ? [] : [tokenizer.EndMessage];
            int[] again = [.. prompt, .. produced, .. closing, .. Note(conclude), .. Begin(" to=user")];
            if (again.Length + more < maxContext)
            {
                var (rest, end) = await Generate(again, [], more, seed, stop, keep);
                if (end == Finish.Cancelled) return null;
                context = [.. again, .. rest];
                text.Append(text.Length > 0 ? "\n\n" : "").Append(tokenizer.Decode(rest.Where(t => t != tokenizer.EndTurn && t != tokenizer.End)));
            }
        }
        string all = text.ToString().Trim(), result = Last(all, "RESULT");
        if (Regex.IsMatch(result, @"^\W*(undetermined|unknown|unsure|undecided|not (?:found|determined|solved|proved|proven)|no result|n/a|)\W*$", RegexOptions.IgnoreCase)) result = "";
        if (context[^1] != tokenizer.EndTurn) context = [.. context, tokenizer.EndTurn];
        return new(all, result, complete, context);
    }

    /// <summary>Dernière ligne « NOM: valeur », sans mise en forme.</summary>
    internal static string Last(string text, string name)
    {
        var m = Regex.Matches(text, $@"^[\s*_#>`-]*{name}[\s*_`]*:[ \t*_]*(.+?)[ \t*_\r]*$", RegexOptions.Multiline | RegexOptions.IgnoreCase);
        string value = m.Count == 0 ? "" : m[^1].Groups[1].Value.Trim();
        return value.StartsWith("```") ? "" : value.Trim('`');
    }

    /// <summary>Forme comparable d'un résultat : habillage LaTeX, casse, ponctuation finale, « x = », zéros de tête ignorés.</summary>
    internal static string Normal(string result)
    {
        string s = Regex.Replace(result, @"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", "$1");
        s = Regex.Replace(s, @"\\(?:text|textbf|mathrm|mathbf)\{([^{}]*)\}|\\left|\\right|\\[(),;!\[\] ]|\$|\s+", "$1");
        s = Regex.Replace(s, @"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", "$1/$2").Replace("\\%", "%").Replace("\\cdot", "*").ToLowerInvariant().TrimEnd('.');
        s = Regex.Replace(s, @"^[a-z][a-z_0-9]{0,2}=(?=[^=]+$)|^\((?=[a-z]\)$)|(?<=^\([a-z])\)$", "");
        if (Regex.IsMatch(s, @"^-?\d{1,3}(,\d{3})+$")) s = s.Replace(",", "");
        return Regex.IsMatch(s, @"^-?\d+(\.\d+)?$") && decimal.TryParse(s, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var d) ? (d / 1.0000000000000000000000000000m).ToString(System.Globalization.CultureInfo.InvariantCulture) : s;
    }

    static string Head(string text, int length) => text.Length <= length ? text : text[..length] + "…";
    static string Cut(string text, int length) => text.Length <= length ? text : text[..(length * 2 / 5)] + "\n[...]\n" + text[^(length * 3 / 5)..];

    // ---- Déroulement -------------------------------------------------------------------------------------------

    IReadOnlyList<(int, Picture)> images = []; Sampling sampling = new(); int maxContext;

    /// <summary>Jetons de conversation au plus pour qu'une équipe puisse travailler.</summary>
    public static int Room(TeamOptions options, int context) => context - options.Budget - options.Rounds * (options.Budget / 4 + PostLength * Shown / 2 + 1000) - Reserve;

    /// <summary>Fait travailler l'équipe et renvoie le contexte de la réponse finale, sans l'ouverture du message de l'assistant.</summary>
    /// <param name="conversation">Conversation reçue, jusqu'au dernier message compris.</param>
    public async Task<int[]> Run(int[] conversation, IReadOnlyList<(int, Picture)> pictures, Sampling requested, int context)
    {
        images = pictures; sampling = requested; maxContext = context;
        var clock = Stopwatch.StartNew();
        void Say(string text) => report($"[{clock.Elapsed.TotalSeconds:F0} s] {text}\n");

        // Répartition : une seule génération courte, sans raisonnement.
        int[] plan = [.. conversation, .. Note($"""
A team of {options.Agents} agents will handle the user's latest message. Do not answer it. Plan the work. Reply with exactly one MODE line, then the list.
MODE: DIRECT if the message is trivial (greeting, simple fact, tiny edit). No list.
MODE: SOLVE if there is one definite result to find (a value, a choice, a cause, a yes or no), however long or multi-step the work. List {Math.Min(options.Agents, 8)} genuinely different approaches to reach it, one numbered line each, under 25 words, without giving any answer.
MODE: OPEN if several good answers exist (design, advice, writing, code). List {Math.Min(options.Agents, 8)} genuinely different directions, one numbered line each, under 25 words.
MODE: SPLIT if the deliverable itself is large with separable parts (long document, broad research, several components), never for a single result. List 2 to {Math.Min(options.Agents, 16)} complementary parts covering everything, one numbered line each, under 40 words.
"""), .. Begin(" to=user")];
        var planned = tokenizer.Decode((await Generate(plan, [conversation.Length], 900, 0, cancel)).Tokens.Where(t => t != tokenizer.EndTurn && t != tokenizer.End));
        var lines = Regex.Matches(planned, @"^\s*\d+[.)]\s+(.+)$", RegexOptions.Multiline).Select(m => m.Groups[1].Value.Trim()).ToArray();
        string chosen = Last(planned, "MODE").ToUpperInvariant();
        if (chosen.StartsWith("DIRECT")) { Mode = "direct"; Say("Demande simple : réponse directe."); return conversation; }
        Mode = chosen.StartsWith("SPLIT") && lines.Length >= 2 ? "split" : chosen.StartsWith("OPEN") ? "open" : "solve";
        if (lines.Length < 2) lines = Angles;
        const string rules = "Do not call tools; if one is needed, say which call you would make. Do not mention the team.";
        if (Mode == "split") return await Split();

        return Mode == "solve" ? await Solve() : await Open();

        // Un seul fil décide de tout : il réagit à chaque agent qui rend la main.
        async Task<int[]> Solve()
        {
            using var over = CancellationTokenSource.CreateLinkedTokenSource(cancel);
            var members = new List<Member>(); var posts = new List<Post>(); var running = new Dictionary<Task<Reply?>, Member>();
            int quorum = (int)Math.Ceiling(options.Quorum * options.Agents); int blindEnded = 0;
            void Hire(int until)
            {
                while (members.Count < until)
                {
                    var m = new Member(members.Count + 1); members.Add(m); agents++;
                    running[Work(conversation, $"Handle the user's latest message on your own. Suggested approach: {lines[(m.Number - 1) % lines.Length]} Drop it if it does not fit. {rules}\n{Ending}", options.Budget / 2, m.Number, over.Token, Partial, 600, true)] = m;
                }
            }
            try
            {
                Say($"{Scouts} éclaireurs travaillent séparément.");
                Hire(Scouts);
                while (running.Count > 0)
                {
                    var ended = await Task.WhenAny(running.Keys); running.Remove(ended, out var m);
                    if (await ended is not { } r) continue;
                    m!.Context = r.Context;
                    string before = m.Position; bool changed = r.Result.Length > 0 && Normal(r.Result) != Normal(before);
                    if (m.Searching)
                    {
                        m.Position = r.Result;
                        if (m.Blind && r.Result.Length > 0) Candidate(r.Result).Support++;
                        if (r.Result.Length > 0 || m.Turns < 0) { m.Searching = false; if (m.Blind) { Blind.Add(r.Result); blindEnded++; } m.Turns = 0; }
                        posts.Add(new(m.Number, r.Text, r.Result));
                        Say($"Agent {m.Number} : {(r.Result.Length > 0 ? Head(r.Result, 200) : "pas encore de résultat")}");
                    }
                    else
                    {
                        if (changed && Named(r.Text, before.Length > 0 ? "ERROR" : "CHECKED")) { m.Position = r.Result; Say($"Agent {m.Number} change d'avis : {(before.Length > 0 ? Head(before, 80) : "rien")} → {Head(r.Result, 80)}"); }
                        else Say($"Agent {m.Number} maintient : {(before.Length > 0 ? Head(before, 80) : "pas de résultat")}");
                        posts.Add(new(m.Number, r.Text, m.Position));
                    }

                    if (members.Count == Scouts && members.Count < options.Agents)
                    {
                        var known = members.Where(x => x.Position.Length > 0).Select(x => Normal(x.Position)).Distinct().Count();
                        if (known > 1 || r.Result.Length == 0) { Say($"Doute : équipe complète, {options.Agents} agents."); Hire(options.Agents); }
                        else if (blindEnded == Scouts) { Say("Les éclaireurs sont d'accord."); break; }
                    }
                    else if (members.Where(x => x.Position.Length > 0).GroupBy(x => Normal(x.Position)).Any(g => g.Count() >= quorum)) { Say("Accord suffisant."); break; }

                    foreach (var x in members.Where(x => x.Context.Length > 0 && !running.ContainsValue(x)))
                    {
                        var unread = posts.Skip(x.Read).Where(p => p.Author != x.Number).ToArray();
                        string note;
                        if (x.Searching) // bloqué à mi-budget : il reprend, avec ce que les autres ont trouvé
                        {
                            note = $"Continue your own work from where you stopped, without repeating it. {rules}\n{Ending}";
                            x.Turns = -1; if (unread.Length > 0) { if (x.Blind) Blind.Add(""); x.Blind = false; }
                        }
                        else
                        {
                            if (x.Turns >= options.Rounds || !unread.Any(p => p.Result.Length > 0 && Normal(p.Result) != Normal(x.Position))) continue;
                            x.Turns++; note = Debate;
                        }
                        x.Read = posts.Count;
                        if (unread.Length > 0) note = Board(unread, x.Position) + "\n\n" + note;
                        running[Work(x.Context, note, x.Searching ? options.Budget / 2 : options.Budget / 4, 100 * (posts.Count + 1) + x.Number, over.Token, Conclude, 700, true)] = x;
                    }
                }
            }
            finally { over.Cancel(); } // succès ou erreur : aucun agent ne continue seul
            await Task.WhenAll(running.Keys);

            foreach (var x in members.Where(x => x.Position.Length > 0)) Candidate(x.Position).Final++;
            if (Candidates.Count == 0) { Say("Aucun résultat exploitable."); return conversation; }
            // Les positions finales décident ; à égalité, les résultats trouvés sans voir les autres.
            foreach (var c in Candidates) c.Score = (c.Final + 0.25 * c.Support) / members.Count;
            var best = Candidates.MaxBy(c => c.Score)!;
            Say($"Résultat retenu : {Head(best.Result, 200)} ({best.Final} agents sur {members.Count}, dont {best.Support} seuls)");
            // Dernier message de chaque agent, dans la place disponible.
            var last = posts.GroupBy(p => p.Author).Select(g => g.Last()).ToArray();
            int length = Math.Min(2 * PostLength, Reserve / last.Length);
            return [.. conversation, .. Note($"Work of different agents on this request, in no particular order:\n\n{string.Join("\n\n", last.Select(p => $"[Agent {p.Author}]\n{Cut(p.Text, length)}"))}\n\nNow answer the user's latest message yourself, completely and in the form they asked for. The best supported result is: {Cut(best.Result, 1000)}\nBuild the answer on it and on the soundest arguments above. Depart from it only if you can name the specific step that is wrong. If real doubt remains, say so. Do not mention the team or the agents.")];
        }

        Candidate Candidate(string result)
        {
            var known = Candidates.FirstOrDefault(c => Normal(c.Result) == Normal(result));
            if (known == null) Candidates.Add(known = new() { Result = result });
            return known;
        }

        // Pas de bonne réponse unique : on ne vote pas, on rassemble les meilleures idées et les critiques.
        async Task<int[]> Open()
        {
            int[] board = conversation; int checkers = Math.Max(4, options.Agents / 2);
            Say($"{options.Agents} agents travaillent séparément, {Math.Min(options.Agents, lines.Length)} approches.");
            var first = await Task.WhenAll(Enumerable.Range(0, options.Agents).Select(async i =>
            {
                var r = await Work(board, $"Handle the user's latest message on your own. Suggested approach: {lines[i % lines.Length]} Drop it if it does not fit. {rules}\nIn your final message give your best answer in at most 300 words: the substance, not an introduction, and what you are unsure of. End with a line \"RESULT: \" followed by a one-sentence summary.", options.Budget, i + 1, cancel);
                Interlocked.Increment(ref agents); Say($"Agent {i + 1} : {Head(r!.Result.Length > 0 ? r.Result : "terminé", 200)}");
                return r;
            }));
            var shown = first.Where(r => r.Text.Length > 0).Take(checkers).ToArray();
            if (shown.Length == 0) return conversation;
            board = [.. board, .. Note("Independent answers by different agents who did not see each other:\n\n" + string.Join("\n\n", shown.Select((r, i) => $"[Answer {i + 1}]\n{Cut(r.Text, 2 * PostLength)}")))];
            if (options.Rounds > 0 && board.Length < Room(options, context))
            {
                var reviews = await Task.WhenAll(shown.Select(async (_, i) =>
                {
                    var r = await Work(board, $"Examine answer {i + 1} against the user's request and against the other answers. Name its specific errors or omissions, and the one idea worth keeping that the others lack, if any. {rules} At most 150 words, ending with a line \"RESULT: \" and a one-sentence summary.", options.Budget / 2, 100 + i, cancel);
                    Interlocked.Increment(ref agents); return r!;
                }));
                Say($"{reviews.Length} critiques croisées terminées.");
                board = [.. board, .. Note("Critiques of these answers by fresh agents:\n\n" + string.Join("\n\n", reviews.Select((r, i) => $"[Critique of answer {i + 1}]\n{Cut(r.Text, PostLength / 2)}")))];
            }
            return [.. board, .. Note("Now answer the user's latest message yourself, completely and in the form they asked for. Take the best of these answers, drop what the critiques rightly reject, and make one coherent answer rather than a compromise. Do not mention the team, the answers or the critiques.")];
        }

        // Travail découpé : chaque agent produit une partie, des relecteurs cherchent les incohérences, un seul rédige.
        async Task<int[]> Split()
        {
            int parts = Math.Min(options.Agents, lines.Length); int[] shared = conversation;
            Say($"Travail découpé en {parts} parties : {string.Join(" ; ", lines.Take(parts).Select(l => Head(l, 100)))}");
            var done = await Task.WhenAll(Enumerable.Range(0, parts).Select(async i =>
            {
                var r = await Work(shared, $"You are one member of a team. Do only this part of the user's request, completely and precisely: {lines[i]}\n{rules} End with a line \"RESULT: \" giving a one-sentence summary of your part.", options.Budget, i + 1, cancel,
                    "Your time is up. Finish your part now from where you stopped, without repeating what is already written, then give the required last line.", 2048);
                Interlocked.Increment(ref agents); Say($"Partie {i + 1} terminée{(r!.Complete ? "" : " (temps écoulé)")}.");
                return r;
            }));
            // Deux caractères par jeton au pire : le tableau tient toujours dans le contexte.
            int room = Math.Clamp((Room(options, context) - conversation.Length) * 2 / parts, 800, 16000);
            shared = [.. shared, .. Note("The parts of the work, each written by a different agent who did not see the others:\n\n" + string.Join("\n\n", done.Select((r, i) => $"[Part {i + 1}: {lines[i]}]\n{Cut(r.Text, room)}")))];
            if (options.Rounds > 0 && shared.Length < Room(options, context) + Reserve / 2)
            {
                string[] topics = ["contradictions between the parts", "errors of fact, logic or computation", "what the user asked for that no part covers", "claims stated without support"];
                var reviews = await Task.WhenAll(topics.Select((c, i) => Work(shared, $"Review the parts above against the user's request. Look only for {c}. Name the part and the exact passage, and give the correction. If you find nothing, say so. {rules} At most 250 words, ending with a line \"RESULT: \" and a one-sentence summary.", options.Budget / 2, 100 + i, cancel)));
                agents += reviews.Length; Say($"{reviews.Length} relectures croisées terminées.");
                shared = [.. shared, .. Note("Reviews of these parts by fresh agents:\n\n" + string.Join("\n\n", reviews.Select((r, i) => $"[Review: {topics[i]}]\n{Cut(r!.Text, PostLength)}")))];
            }
            return [.. shared, .. Note("Now write the complete answer to the user's latest message yourself. Merge the parts into one coherent whole, apply the corrections that are justified, and keep the detail that matters. Do not mention the team, the parts or the reviews.")];
        }
    }

    public JsonObject Summary() => new()
    {
        ["mode"] = Mode, ["agents"] = Agents, ["generated_tokens"] = Tokens, ["blind_results"] = new JsonArray(Blind.Select(b => (JsonNode)b).ToArray()),
        ["candidates"] = new JsonArray(Candidates.OrderByDescending(c => c.Score).Select(c => (JsonNode)new JsonObject { ["result"] = c.Result, ["support"] = c.Support, ["final"] = c.Final, ["score"] = Math.Round(c.Score, 3) }).ToArray()),
    };
}
