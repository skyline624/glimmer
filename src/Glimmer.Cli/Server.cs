using System.Diagnostics;
using System.Text.Json.Nodes;
using System.Threading.Channels;
using Glimmer;

/// <summary>API HTTP compatible OpenAI. Aucun contenu de conversation n'est journalisé.</summary>
static class Server
{
    readonly record struct Piece(string Reasoning, string Content, Produced? Token, Finish Finish, string? Error);

    /// <summary>Nom de modèle qui active l'équipe d'agents, pour les clients qui ne peuvent pas ajouter de champ.</summary>
    const string TeamSuffix = "-swarm";

    public static void Run(Engine engine, string address, string name, int mixedBatch)
    {
        var tokenizer = new Tokenizer(engine.File);
        using var scheduler = new Scheduler(engine, mixedBatch);
        var builder = WebApplication.CreateSlimBuilder();
        builder.Logging.SetMinimumLevel(LogLevel.Warning);
        builder.WebHost.UseUrls(address).ConfigureKestrel(o => o.Limits.MaxRequestBodySize = 64 << 20);
        var app = builder.Build();
        long started = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

        app.MapGet("/health", () => scheduler.Failure == null ? Results.Text("ok") : Results.Problem(scheduler.Failure.Message));
        app.MapGet("/ready", () => scheduler.Failure == null ? Results.Text("ok") : Results.StatusCode(503));
        app.MapGet("/v1/models", () => Answer(new JsonObject
        {
            ["object"] = "list",
            ["data"] = new JsonArray(new[] { name, name + TeamSuffix }.Select(id => (JsonNode)new JsonObject { ["id"] = id, ["object"] = "model", ["created"] = started, ["owned_by"] = "glimmer", ["max_model_len"] = engine.Options.MaxContext }).ToArray()),
        }));
        app.MapGet("/metrics", () =>
        {
            var s = scheduler.Stats;
            return Results.Text($"glimmer_active_requests {s.Active}\nglimmer_waiting_requests {s.Waiting}\nglimmer_cache_units_free {s.FreeUnits}\nglimmer_cache_units_total {s.TotalUnits}\nglimmer_prefix_snapshots {s.Snapshots}\n" +
                $"glimmer_prompt_tokens_total {s.PromptTokens}\nglimmer_cached_tokens_total {s.CachedTokens}\nglimmer_generated_tokens_total {s.GeneratedTokens}\nglimmer_passes_total {s.Passes}\nglimmer_preemptions_total {s.Preemptions}\nglimmer_drafted_tokens_total {s.Drafted}\nglimmer_accepted_draft_tokens_total {s.Accepted}\nglimmer_encoded_images_total {s.Images}\n" +
                FormattableString.Invariant($"glimmer_busy_seconds_total {s.BusySeconds:F3}\n"));
        });
        app.MapPost("/tokenize", async (HttpContext http) =>
        {
            var body = await JsonNode.ParseAsync(http.Request.Body);
            return Answer(new JsonObject { ["tokens"] = new JsonArray(tokenizer.Encode((string?)body?["content"] ?? "").Select(t => (JsonNode)t).ToArray()) });
        });
        app.MapPost("/v1/chat/completions", (HttpContext http) => Generate(http, true));
        app.MapPost("/v1/completions", (HttpContext http) => Generate(http, false));
        Console.WriteLine($"prêt : {address} (modèle {name})");
        app.Run();

        async Task Generate(HttpContext http, bool chat)
        {
            var aborted = http.RequestAborted;
            JsonObject body; Request request; Team? team = null; ChatOutput? output = null; int[] prompt; bool stream, usage;
            var channel = Channel.CreateUnbounded<Piece>(new() { SingleReader = true, SingleWriter = false });
            var plain = System.Text.Encoding.UTF8.GetDecoder();
            try
            {
                body = await JsonNode.ParseAsync(http.Request.Body) as JsonObject ?? throw new BadRequest("Objet JSON attendu.");
                stream = (bool?)body["stream"] ?? false; usage = (bool?)body["stream_options"]?["include_usage"] ?? false;
                if (((int?)body["n"] ?? 1) != 1) throw new BadRequest("n > 1 non pris en charge : envoyer plusieurs requêtes.");
                string[] stops = body["stop"] switch { JsonArray a => a.Select(s => (string)s!).ToArray(), JsonValue v => [v.GetValue<string>()], _ => [] };
                int[] checkpoints = []; IReadOnlyList<(int, Picture)> images = [];
                if (chat)
                {
                    var tools = body["tools"] as JsonArray; string? forced = null;
                    if (body["tool_choice"] is JsonObject choice) forced = (string?)choice["function"]?["name"];
                    else if ((string?)body["tool_choice"] == "none") tools = null;
                    else if ((string?)body["tool_choice"] == "required" && tools is { Count: 1 }) forced = (string?)(tools[0]!["function"] ?? tools[0])!["name"];
                    var format = body["response_format"];
                    var schema = (string?)format?["type"] == "json_schema" ? format!["json_schema"]?["schema"] : null;
                    string effort = (string?)body["reasoning_effort"] ?? (string?)body["chat_template_kwargs"]?["reasoning_effort"] ?? "medium";
                    var template = new ChatPrompt(tokenizer, engine.Vision?.MaxTokens ?? 0);
                    prompt = template.Build(body["messages"] as JsonArray ?? throw new BadRequest("messages manquant."), tools, effort, schema, forced, DateTime.Today);
                    checkpoints = [.. template.Checkpoints]; images = template.Images;
                    output = new(tokenizer, tools, stops, forced);
                }
                else
                {
                    prompt = body["prompt"] switch
                    {
                        JsonArray ids when ids.Count > 0 && ids[0] is JsonValue v && v.TryGetValue<int>(out _) => ids.Select(i => (int)i!).ToArray(),
                        JsonValue v => [tokenizer.Begin, .. tokenizer.Encode(v.GetValue<string>())],
                        _ => throw new BadRequest("prompt : texte ou liste de jetons attendu."),
                    };
                    if (prompt.Any(t => (uint)t >= (uint)engine.Vocabulary)) throw new BadRequest("Jeton hors vocabulaire.");
                }
                bool ignore = (bool?)body["ignore_eos"] ?? false;
                int top = chat ? ((bool?)body["logprobs"] ?? false ? (int?)body["top_logprobs"] ?? 0 : 0) : 0;
                Request Make(int[] tokens, int[] points) => new()
                {
                    Prompt = tokens, Images = images, Checkpoints = points,
                    MaxTokens = Math.Max(1, (int?)body["max_completion_tokens"] ?? (int?)body["max_tokens"] ?? int.MaxValue), TopLogprobs = Math.Clamp(top, 0, 20),
                    Sampling = new((float?)body["temperature"] ?? 1, (float?)body["top_p"] ?? 0.95f, (int?)body["top_k"] ?? 64, (float?)body["min_p"] ?? 0, (float?)body["presence_penalty"] ?? 0, (float?)body["frequency_penalty"] ?? 0, (int?)body["seed"]),
                    StopTokens = ignore ? [] : [tokenizer.EndTurn, tokenizer.End], Cancel = aborted,
                    OnToken = p =>
                    {
                        string reasoning = "", content;
                        if (output != null) (reasoning, content) = output.Feed(p.Token);
                        else { var bytes = tokenizer.Bytes(p.Token); var chars = new char[bytes.Length + 2]; content = new(chars, 0, plain.GetChars(bytes, chars, false)); }
                        channel.Writer.TryWrite(new(reasoning, content, p, Finish.None, null));
                        return output?.Stopped != true;
                    },
                    OnEnd = (finish, error) => { channel.Writer.TryWrite(new("", output?.Close() ?? "", null, finish, error)); channel.Writer.Complete(); },
                };
                request = Make(prompt, checkpoints);
                var swarm = TeamOptions.Parse(body["swarm"], ((string?)body["model"])?.EndsWith(TeamSuffix, StringComparison.Ordinal) == true);
                if (swarm == null) scheduler.Submit(request);
                else
                {
                    if (!chat) throw new BadRequest("swarm : disponible sur /v1/chat/completions seulement.");
                    int start = checkpoints[^1]; int[] opening = prompt[start..];
                    team = new(scheduler, tokenizer, swarm, body["tools"] as JsonArray, text => channel.Writer.TryWrite(new(text, "", null, Finish.None, null)), aborted);
                    if (start > Team.Room(swarm, engine.Options.MaxContext)) throw new BadRequest($"swarm : conversation de {start} jetons, {Team.Room(swarm, engine.Options.MaxContext)} au plus avec ce budget.");
                    _ = Task.Run(async () =>
                    {
                        try
                        {
                            int[] context = await team.Run(prompt[..start], images, request.Sampling, engine.Options.MaxContext);
                            request = Make([.. context, .. opening], [context.Length]);
                            aborted.ThrowIfCancellationRequested();
                            scheduler.Submit(request);
                        }
                        catch (Exception e)
                        {
                            channel.Writer.TryWrite(new("", "", null, e is OperationCanceledException ? Finish.Cancelled : Finish.Error, e.Message)); channel.Writer.Complete();
                        }
                    });
                }
            }
            catch (Exception e) when (e is BadRequest or System.Text.Json.JsonException or ArgumentException or FormatException or InvalidOperationException)
            {
                http.Response.StatusCode = e is InvalidOperationException && scheduler.Failure != null ? 503 : 400;
                await http.Response.WriteAsJsonAsync(new { error = new { message = e.Message, type = "invalid_request_error" } });
                return;
            }

            string id = (chat ? "chatcmpl-" : "cmpl-") + Guid.NewGuid().ToString("N"), kind = chat ? "chat.completion" : "text_completion";
            long created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
            int produced = 0;
            JsonObject Frame(string type, JsonNode choices) => new() { ["id"] = id, ["object"] = type, ["created"] = created, ["model"] = name, ["choices"] = choices };
            JsonObject Usage() => new()
            {
                ["prompt_tokens"] = prompt.Length, ["completion_tokens"] = produced + (team?.Tokens ?? 0), ["total_tokens"] = prompt.Length + produced + (team?.Tokens ?? 0),
                ["prompt_tokens_details"] = new JsonObject { ["cached_tokens"] = Math.Min(request.CachedTokens, prompt.Length) },
            };
            static string Reason(Finish f, bool tools) => tools ? "tool_calls" : f == Finish.Length ? "length" : "stop";
            JsonObject Log(Produced p) => new()
            {
                ["token"] = tokenizer.Decode([p.Token]), ["logprob"] = p.LogProbability,
                ["top_logprobs"] = new JsonArray(p.Top.Select(t => (JsonNode)new JsonObject { ["token"] = tokenizer.Decode([t.Token]), ["logprob"] = t.LogProbability }).ToArray()),
            };
            JsonArray ToolCalls() => new(output!.Calls.Select((c, i) => (JsonNode)new JsonObject { ["index"] = i, ["id"] = c.Id, ["type"] = "function", ["function"] = new JsonObject { ["name"] = c.Name, ["arguments"] = c.Arguments } }).ToArray());
            bool logs = request.TopLogprobs > 0 || chat && ((bool?)body["logprobs"] ?? false);

            if (stream)
            {
                http.Response.ContentType = "text/event-stream"; http.Response.Headers.CacheControl = "no-cache";
                string type = chat ? kind + ".chunk" : kind; int sent = 0;
                async Task Send(JsonObject o) => await http.Response.WriteAsync("data: " + o.ToJsonString(Json.Relaxed) + "\n\n");
                if (chat) await Send(Frame(type, new JsonArray(new JsonObject { ["index"] = 0, ["delta"] = new JsonObject { ["role"] = "assistant", ["content"] = "" }, ["finish_reason"] = null })));
                try
                {
                    await foreach (var p in channel.Reader.ReadAllAsync(http.RequestAborted))
                    {
                        if (p.Token != null) produced++;
                        var delta = new JsonObject();
                        if (p.Reasoning.Length > 0) delta["reasoning_content"] = p.Reasoning;
                        if (p.Content.Length > 0) delta["content"] = p.Content;
                        if (chat && output!.Calls.Count > sent && p.Finish != Finish.None) { delta["tool_calls"] = ToolCalls(); sent = output.Calls.Count; }
                        if (delta.Count > 0)
                        {
                            var choice = chat ? new JsonObject { ["index"] = 0, ["delta"] = delta, ["finish_reason"] = null } : new JsonObject { ["index"] = 0, ["text"] = p.Content, ["finish_reason"] = null };
                            if (logs && p.Token is { } t) choice["logprobs"] = new JsonObject { ["content"] = new JsonArray(Log(t)) };
                            await Send(Frame(type, new JsonArray(choice)));
                        }
                        if (p.Finish == Finish.Error) { await Send(new() { ["error"] = new JsonObject { ["message"] = p.Error, ["type"] = "server_error" } }); return; }
                        if (p.Finish != Finish.None)
                        {
                            string reason = Reason(p.Finish, output?.Calls.Count > 0);
                            var last = Frame(type, new JsonArray(chat ? new JsonObject { ["index"] = 0, ["delta"] = new JsonObject(), ["finish_reason"] = reason } : new JsonObject { ["index"] = 0, ["text"] = "", ["finish_reason"] = reason }));
                            if (team != null) last["swarm"] = team.Summary();
                            await Send(last);
                        }
                        // Un seul envoi réseau par rafale de jetons disponibles.
                        if (!channel.Reader.TryPeek(out _)) await http.Response.Body.FlushAsync();
                    }
                    if (usage) { var last = Frame(type, new JsonArray()); last["usage"] = Usage(); await Send(last); }
                    await http.Response.WriteAsync("data: [DONE]\n\n");
                }
                catch (OperationCanceledException) { }
                return;
            }

            var reasoning = new System.Text.StringBuilder(); var text = new System.Text.StringBuilder(); var log = new JsonArray(); Finish end = Finish.None;
            try
            {
                await foreach (var p in channel.Reader.ReadAllAsync(http.RequestAborted))
                {
                    reasoning.Append(p.Reasoning); text.Append(p.Content);
                    if (p.Token is { } t) { produced++; if (logs) log.Add(Log(t)); }
                    if (p.Finish == Finish.Error) { http.Response.StatusCode = 500; await http.Response.WriteAsJsonAsync(new { error = new { message = p.Error, type = "server_error" } }); return; }
                    if (p.Finish != Finish.None) end = p.Finish;
                }
            }
            catch (OperationCanceledException) { return; }
            var answer = new JsonObject { ["index"] = 0, ["finish_reason"] = Reason(end, output?.Calls.Count > 0) };
            if (chat)
            {
                var message = new JsonObject { ["role"] = "assistant", ["content"] = text.Length > 0 || output!.Calls.Count == 0 ? text.ToString() : null };
                if (reasoning.Length > 0) message["reasoning_content"] = reasoning.ToString();
                if (output!.Calls.Count > 0) message["tool_calls"] = ToolCalls();
                answer["message"] = message;
                if (logs) answer["logprobs"] = new JsonObject { ["content"] = log };
            }
            else answer["text"] = text.ToString();
            var full = Frame(kind, new JsonArray(answer)); full["usage"] = Usage();
            if (team != null) full["swarm"] = team.Summary();
            full["timings"] = new JsonObject { ["wait_ms"] = request.WaitMs, ["first_token_ms"] = request.FirstTokenMs };
            await http.Response.WriteAsync(full.ToJsonString(Json.Relaxed));
        }

        static IResult Answer(JsonNode n) => Results.Text(n.ToJsonString(Json.Relaxed), "application/json");
    }
}
