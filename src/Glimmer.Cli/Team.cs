using System.Diagnostics;
using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Glimmer;

/// <param name="Agents">Agents de la première phase.</param>
/// <param name="Rounds">Tours de vérification au plus.</param>
/// <param name="Budget">Jetons au plus par agent et par tour, avant la conclusion demandée.</param>
/// <param name="Quorum">Part des agents d'un tour dont l'accord suffit pour arrêter les retardataires ; 1 : les attendre tous.</param>
sealed record TeamOptions(int Agents = 16, int Rounds = 2, int Budget = 8192, double Quorum = 0.75)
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
        if (o != null && (o.Agents is < 2 or > 64 || o.Rounds is < 0 or > 4 || o.Budget is < 256 or > 65536 || o.Quorum is not (> 0.5 and <= 1))) throw new BadRequest("swarm : agents de 2 à 64, rounds de 0 à 4, max_tokens de 256 à 65536, quorum de 0,5 (exclu) à 1.");
        return o;
    }
}

/// <summary>Équipe d'agents derrière une seule demande. Toutes les conversations partent du même état du cache, et le
/// tableau commun ne fait que s'allonger : chaque message n'est lu qu'une fois par la carte, quel que soit le nombre
/// d'agents. Règles imposées, et non demandées au modèle :
/// – premier tour à l'aveugle : aucun agent ne voit les autres avant d'avoir répondu ;
/// – une approche différente par agent ;
/// – les résultats sont ensuite examinés par des agents neufs, qui voient les arguments mais pas le nombre de partisans ;
/// – un résultat apporté par un contradicteur doit à son tour être vérifié par d'autres avant de pouvoir être retenu.</summary>
sealed class Team(Scheduler scheduler, Tokenizer tokenizer, TeamOptions options, JsonArray? tools, Action<string> report, CancellationToken cancel)
{
    const int PostLength = 1600, Reserve = 24576;
    static readonly string[] Angles =
    [
        "Work forward from the given facts, step by step.", "Work backward from what is asked.", "Reformulate the request in a different framework before solving it.",
        "Enumerate cases or possibilities explicitly and check each one.", "Start with a small or simplified version, then generalise carefully.",
        "Look for the most likely trap or misreading first, then solve while avoiding it.", "Use a structural argument: symmetry, invariants, constraints, or known principles.",
        "Do the most direct computation or construction possible and double-check every number and detail.",
    ];

    public sealed class Candidate
    {
        public required int Number { get; init; }
        public required string Result { get; init; }
        /// <summary>Argument le plus complet parmi ceux qui mènent à ce résultat.</summary>
        public required string Evidence { get; set; }
        public bool Shown { get; set; }
        public int Support { get; set; }
        public int Confirmed { get; set; }
        public int Refuted { get; set; }
        public double Score { get; set; }
    }
    sealed record Check(Candidate Target, Reply Reply);
    sealed record Reply(string Text, string Result, string Verdict, bool Complete);

    public List<string> Blind { get; } = [];
    public List<Candidate> Candidates { get; } = [];
    public string Mode { get; private set; } = "solve";
    int agents, tokens;
    public int Agents => agents;
    public int Tokens => tokens;

    // ---- Conversations -----------------------------------------------------------------------------------------

    int[] Note(string text) => [tokenizer.Start, .. tokenizer.Encode("system"), tokenizer.Message, .. tokenizer.Encode(text), tokenizer.EndTurn];
    int[] Begin(string header) => [tokenizer.Start, .. tokenizer.Encode("assistant" + header), .. header.Length > 0 ? new[] { tokenizer.Message } : []];

    async Task<(List<int> Tokens, Finish Finish)> Generate(int[] prompt, int[] checkpoints, int limit, int seed, CancellationToken stop)
    {
        var produced = new List<int>(); var done = new TaskCompletionSource<(Finish, string?)>(TaskCreationOptions.RunContinuationsAsynchronously);
        scheduler.Submit(new()
        {
            Prompt = prompt, Images = images, Checkpoints = checkpoints, Transient = true, MaxTokens = limit, Cancel = stop,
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

    /// <summary>Fait travailler un agent depuis le tableau `shared`. S'il épuise son budget, il est arrêté et conclut avec
    /// ce qu'il a, à partir de son propre état.</summary>
    /// <returns>Null si le tour a été arrêté avant sa conclusion.</returns>
    async Task<Reply?> Work(int[] shared, string assignment, int budget, int seed, CancellationToken stop, string conclude = Conclude, int more = 700)
    {
        int[] prompt = [.. shared, .. Note(assignment), .. Begin("")];
        var (produced, finish) = await Generate(prompt, [shared.Length], budget, seed, stop);
        if (finish == Finish.Cancelled) return null;
        var output = new ChatOutput(tokenizer, tools, [], null); var text = new StringBuilder();
        foreach (int t in produced) text.Append(output.Feed(t).Content);
        text.Append(output.Close());
        foreach (var c in output.Calls) text.Append($"\nProposed tool call: {c.Name}({c.Arguments})");
        bool complete = finish == Finish.Stop && text.Length > 0;
        if (!complete)
        {
            int[] closing = produced.Count > 0 && (produced[^1] == tokenizer.EndTurn || produced[^1] == tokenizer.EndMessage) ? [] : [tokenizer.EndMessage];
            int[] again = [.. prompt, .. produced, .. closing, .. Note(conclude), .. Begin(" to=user")];
            if (again.Length + more < maxContext)
            {
                var (rest, end) = await Generate(again, [], more, seed, stop);
                if (end == Finish.Cancelled) return null;
                text.Append(text.Length > 0 ? "\n\n" : "").Append(tokenizer.Decode(rest.Where(t => t != tokenizer.EndTurn && t != tokenizer.End)));
            }
        }
        string all = text.ToString().Trim(), result = Last(all, "RESULT");
        if (Regex.IsMatch(result, @"^\W*(undetermined|unknown|unsure|undecided|not (?:found|determined|solved|proved|proven)|no result|n/a|)\W*$", RegexOptions.IgnoreCase)) result = "";
        return new(all, result, Last(all, "VERDICT").ToUpperInvariant(), complete);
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
    public static int Room(TeamOptions options, int context) => context - options.Budget - Reserve;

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
MODE: SOLVE if there is one definite result to find (a value, a choice, a cause, a yes or no). List {Math.Min(options.Agents, 8)} genuinely different approaches to reach it, one numbered line each, under 25 words, without giving any answer.
MODE: OPEN if several good answers exist (design, advice, writing, code). List {Math.Min(options.Agents, 8)} genuinely different directions, one numbered line each, under 25 words.
MODE: SPLIT if the work is large with separable parts (long document, broad research, several components). List 2 to {Math.Min(options.Agents, 16)} complementary parts covering everything, one numbered line each, under 40 words.
"""), .. Begin(" to=user")];
        var planned = tokenizer.Decode((await Generate(plan, [conversation.Length], 900, 0, cancel)).Tokens.Where(t => t != tokenizer.EndTurn && t != tokenizer.End));
        var lines = Regex.Matches(planned, @"^\s*\d+[.)]\s+(.+)$", RegexOptions.Multiline).Select(m => m.Groups[1].Value.Trim()).ToArray();
        string chosen = Last(planned, "MODE").ToUpperInvariant();
        if (chosen.StartsWith("DIRECT")) { Mode = "direct"; Say("Demande simple : réponse directe."); return conversation; }
        Mode = chosen.StartsWith("SPLIT") && lines.Length >= 2 ? "split" : chosen.StartsWith("OPEN") ? "open" : "solve";
        if (lines.Length < 2) lines = Angles;
        const string rules = "Do not call tools; if one is needed, say which call you would make. Do not mention the team.";
        if (Mode == "split") return await Split();

        // Premier tour, à l'aveugle.
        int count = options.Agents; bool solve = Mode == "solve"; int[] board = conversation;
        Say($"{count} agents travaillent séparément, {Math.Min(count, lines.Length)} approches.");
        using var blind = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        var votes = new Dictionary<string, int>();
        var answers = await Task.WhenAll(Enumerable.Range(0, count).Select(async i =>
        {
            var r = await Work(board, $"Handle the user's latest message on your own. Suggested approach: {lines[i % lines.Length]} Drop it if it does not fit. {rules}\n" + (solve
                ? "In your final message give the decisive argument in at most 200 words, flag anything you did not check, and end with a line \"RESULT: \" followed by the bare result only, on that same line. Write \"RESULT: UNDETERMINED\" if you did not reach one."
                : "In your final message give your best answer in at most 300 words: the substance, not an introduction, and what you are unsure of. End with a line \"RESULT: \" followed by a one-sentence summary."), options.Budget, i + 1, blind.Token);
            if (r == null) return null;
            Interlocked.Increment(ref agents);
            Say($"Agent {i + 1}{(r.Complete ? "" : " (temps écoulé)")} : {Head(r.Result.Length > 0 ? r.Result : "pas de résultat", 200)}");
            if (solve && r.Result.Length > 0)
                lock (votes)
                    if ((votes[Normal(r.Result)] = votes.GetValueOrDefault(Normal(r.Result)) + 1) == (int)Math.Ceiling(options.Quorum * count) && options.Quorum < 1) blind.Cancel();
            return r;
        }));
        var first = answers.OfType<Reply>().ToArray();
        if (first.Length < count) Say($"Accord suffisant : {count - first.Length} agents encore en cours arrêtés.");
        int checkers = Math.Max(4, options.Agents / 2);
        if (!solve) return await Open();

        Blind.AddRange(first.Select(r => r.Result));
        foreach (var r in first.Where(r => r.Result.Length > 0)) Add(r).Support++;
        if (Candidates.Count == 0) { Say("Aucun résultat exploitable."); return conversation; }
        for (int round = 0; round < options.Rounds && board.Length < Room(options, context); round++)
        {
            Rank();
            // Chaque proposition examinée l'est par au moins deux agents : l'un l'établit autrement, l'autre l'attaque.
            var open = Candidates.OrderByDescending(c => c.Score).Take(checkers / 2).ToArray();
            var fresh = open.Where(c => !c.Shown).OrderBy(c => c.Number).ToArray();
            if (fresh.Length > 0) board = [.. board, .. Note("Results proposed so far, in no particular order. Any of them, or all, may be wrong.\n\n" + string.Join("\n\n", fresh.Select(c => $"[Proposal {c.Number}]\nResult: {Cut(c.Result, 300)}\nArgument: {Cut(c.Evidence, PostLength)}")))];
            foreach (var c in fresh) c.Shown = true;
            using var checking = CancellationTokenSource.CreateLinkedTokenSource(cancel);
            int agreed = 0;
            var checks = await Task.WhenAll(Enumerable.Range(0, checkers).Select(async i =>
            {
                var c = open[i % open.Length]; bool hostile = i / open.Length % 2 == 1;
                var r = await Work(board, $"Examine proposal {c.Number}. " + (hostile
                    ? "Try to prove it wrong: look for a specific false step, a misread condition, or a counterexample. "
                    : "Establish the result independently by a method different from its argument, then compare. ") +
                    "Repeating its steps does not count as a check, and neither does its confident tone. Refute only for a specific error that you can name; confirm only what you verified yourself. " +
                    $"{rules}\nIn at most 200 words, state what you checked and what it showed. End with two lines: \"VERDICT: CONFIRMED\", \"VERDICT: REFUTED\" or \"VERDICT: UNSURE\", then \"RESULT: \" followed by the bare result you now believe correct, on that same line.", options.Budget, 1000 * (round + 1) + i, checking.Token);
                if (r == null) return null;
                Interlocked.Increment(ref agents);
                Say($"Vérification de « {Head(c.Result, 80)} » : {(r.Verdict.StartsWith("CONF") ? "confirmé" : r.Verdict.StartsWith("REF") ? "réfuté, proposé : " + Head(r.Result.Length > 0 ? r.Result : "rien", 80) : "incertain")}");
                // Une seule proposition, confirmée par assez d'agents et réfutée par aucun : le tour peut s'arrêter.
                int now = r.Verdict.StartsWith("CONF") ? Interlocked.Increment(ref agreed) : r.Verdict.StartsWith("REF") ? Interlocked.Add(ref agreed, -checkers) : 0;
                if (open.Length == 1 && options.Quorum < 1 && now == Math.Max(3, (int)Math.Ceiling(options.Quorum * checkers))) checking.Cancel();
                return new Check(c, r);
            }));
            var reviews = checks.OfType<Check>().ToArray();
            foreach (var (target, r) in reviews)
            {
                var other = r.Result.Length == 0 ? null : Candidates.FirstOrDefault(c => Normal(c.Result) == Normal(r.Result));
                if (r.Verdict.StartsWith("CONF") && (other == null || other == target)) target.Confirmed++;
                else if (r.Verdict.StartsWith("REF") && other != target)
                {
                    target.Refuted++;
                    if (other != null) other.Confirmed++;   // retrouvé par une vérification partie d'une autre proposition
                    else if (r.Result.Length > 0) Add(r);   // nouveau : rien n'est acquis avant le tour suivant
                }
            }
            board = [.. board, .. Note("Checks of these proposals by fresh agents:\n\n" + string.Join("\n\n", reviews.Where(r => r.Reply.Text.Length > 0).Select(r => $"[Check of proposal {r.Target.Number}]\n{Cut(r.Reply.Text, PostLength / 2)}")))];
            Rank();
            var top = Candidates.OrderByDescending(c => c.Score).Take(2).ToArray();
            if (top[0].Confirmed > top[0].Refuted && (top.Length == 1 || top[0].Score - top[1].Score > 0.5)) break;
        }
        Rank();
        var best = Candidates.MaxBy(c => c.Score)!;
        Say($"Résultat retenu : {Head(best.Result, 200)} ({best.Support} agents sur {first.Length}, {best.Confirmed} confirmations, {best.Refuted} réfutations)");
        return [.. board, .. Note($"Now answer the user's latest message yourself, completely and in the form they asked for. After the checks, the best supported result is: {Cut(best.Result, 1000)}\nBuild the answer on it and on the soundest arguments above. Depart from it only if you can name the specific step that is wrong. If real doubt remains, say so. Do not mention the team, the proposals or the checks.")];

        Candidate Add(Reply r)
        {
            var known = Candidates.FirstOrDefault(c => Normal(c.Result) == Normal(r.Result));
            if (known == null) Candidates.Add(known = new() { Number = Candidates.Count + 1, Result = r.Result, Evidence = r.Text });
            else if (r.Complete && r.Text.Length > known.Evidence.Length && !known.Shown) known.Evidence = r.Text;
            return known;
        }
        // Part des agents aveugles, plus solde des vérifications, amorti : une seule réfutation ne renverse pas une majorité.
        void Rank() { foreach (var c in Candidates) c.Score = (double)c.Support / first.Length + (double)(c.Confirmed - c.Refuted) / (c.Confirmed + c.Refuted + 2); }

        // Pas de bonne réponse unique : on ne vote pas, on rassemble les meilleures idées et les critiques.
        async Task<int[]> Open()
        {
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
        ["candidates"] = new JsonArray(Candidates.OrderByDescending(c => c.Score).Select(c => (JsonNode)new JsonObject { ["result"] = c.Result, ["support"] = c.Support, ["confirmed"] = c.Confirmed, ["refuted"] = c.Refuted, ["score"] = Math.Round(c.Score, 3) }).ToArray()),
    };
}
