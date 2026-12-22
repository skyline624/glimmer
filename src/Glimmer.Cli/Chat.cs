using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Glimmer;

sealed class BadRequest(string message) : Exception(message);

/// <summary>Gabarit de conversation de Muse (équivalent du chat_template du modèle).</summary>
/// <param name="imageTokens">Jetons au plus par image ; 0 : images refusées.</param>
sealed class ChatPrompt(Tokenizer tokenizer, int imageTokens = 0)
{
    readonly List<int> tokens = [];
    readonly StringBuilder text = new();
    public List<int> Checkpoints { get; } = [];
    public List<(int Start, Picture Picture)> Images { get; } = [];

    void Flush() { if (text.Length > 0) { tokenizer.Encode(text.ToString(), tokens); text.Clear(); } }
    void Special(int id) { Flush(); tokens.Add(id); }
    void Open(string header) { Special(tokenizer.Start); text.Append(header); Special(tokenizer.Message); }

    static string Esc(string v) => v.Replace("<|", "< |").Replace("<image>", "< image>").Replace("<video>", "< video>");
    static string Header(string v) => Esc(v).Replace('\r', ' ').Replace('\n', ' ');
    static string Attribute(string v) => Header(v).Replace("&", "&amp;").Replace("\"", "&quot;").Replace("'", "&#39;").Replace("<", "&lt;").Replace(">", "&gt;");

    /// <summary>JSON au format de Python (séparateurs « , » et « : » suivis d'une espace, sans échappement Unicode).</summary>
    public static string Python(JsonNode? n) => n switch
    {
        null => "null",
        JsonObject o => "{" + string.Join(", ", o.Select(p => Quote(p.Key) + ": " + Python(p.Value))) + "}",
        JsonArray a => "[" + string.Join(", ", a.Select(Python)) + "]",
        JsonValue v when v.GetValueKind() == JsonValueKind.String => Quote(v.GetValue<string>()),
        _ => n.ToJsonString(),
    };
    static string Quote(string s)
    {
        var b = new StringBuilder("\"");
        foreach (char c in s) b.Append(c switch { '"' => "\\\"", '\\' => "\\\\", '\n' => "\\n", '\r' => "\\r", '\t' => "\\t", '\b' => "\\b", '\f' => "\\f", < ' ' => $"\\u{(int)c:x4}", _ => c.ToString() });
        return b.Append('"').ToString();
    }

    static string Content(JsonNode? content) => content switch
    {
        null => "",
        JsonValue v when v.GetValueKind() == JsonValueKind.String => Esc(v.GetValue<string>()),
        JsonArray parts => string.Concat(parts.Select(p => (string?)p?["type"] switch
        {
            "text" or "input_text" or "output_text" => Esc((string?)p!["text"] ?? ""),
            var type => throw new BadRequest($"Contenu de type « {type} » non pris en charge à cet endroit."),
        })),
        _ => throw new BadRequest("Champ content invalide."),
    };

    /// <summary>Ajoute un contenu qui peut comporter des images (utilisateur, résultat d'outil).</summary>
    void Append(JsonNode? content)
    {
        if (content is not JsonArray parts) { text.Append(Content(content)); return; }
        foreach (var part in parts)
        {
            if ((string?)part?["type"] is not ("image_url" or "input_image")) { text.Append(Content(new JsonArray(part?.DeepClone()))); continue; }
            if (imageTokens == 0) throw new BadRequest("Ce serveur est lancé sans encodeur d'image.");
            var source = part!["image_url"];
            string url = (string?)(source is JsonObject o ? o["url"] : source) ?? throw new BadRequest("Image sans image_url.");
            int comma = url.IndexOf(',');
            // Le serveur ne va rien chercher sur le réseau : une adresse fournie par un client pourrait viser un service interne.
            if (!url.StartsWith("data:", StringComparison.OrdinalIgnoreCase) || comma < 0 || !url[..comma].EndsWith(";base64", StringComparison.OrdinalIgnoreCase))
                throw new BadRequest("Image attendue sous la forme data:image/...;base64,... (les adresses http ne sont pas téléchargées).");
            var picture = global::Images.Decode(Convert.FromBase64String(url[(comma + 1)..]), imageTokens);
            Special(tokenizer.ImageStart);
            Images.Add((tokens.Count, picture)); tokens.AddRange(picture.Tokens());
            Special(tokenizer.ImageEnd);
            Checkpoints.Add(tokens.Count); // d'autres questions sur la même image repartiront d'ici
        }
    }

    static string Tools(JsonArray tools)
    {
        var b = new StringBuilder("""
In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas
""");
        foreach (var tool in tools)
        {
            var f = tool?["function"] ?? tool;
            string name = (string?)f?["name"] ?? throw new BadRequest("Outil sans nom.");
            var p = f!["parameters"] as JsonObject;
            string schema = p == null || p.Count == 0 ? "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"
                : p.ContainsKey("additionalProperties") ? Python(p) : Python(p)[..^1] + ", \"additionalProperties\": false}";
            b.Append($"\n{{\"name\": {Esc(Quote(name))}, \"description\": {Esc(Quote((string?)f["description"] ?? ""))}, \"parameters\": {Esc(schema)}}}");
        }
        return b.Append("""


Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.
""").ToString();
    }

    static string Recipients(JsonArray? tools)
    {
        var names = new List<string> { "\"self\"", "\"commentary\"" };
        var b = new StringBuilder("Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n" +
            "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
        if (tools is { Count: > 0 })
        {
            names.Add($"\"[func_name] (e.g., {Header((string)(tools[0]!["function"] ?? tools[0])!["name"]!)})\"");
            b.Append("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        }
        names.Add("\"user\"");
        return b.Append("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n")
            .Append($"\n# Valid recipients: {string.Join(", ", names)}.").ToString();
    }

    /// <summary>Construit l'invite complète. forced : destinataire imposé (outil choisi par l'appelant).</summary>
    public int[] Build(JsonArray messages, JsonArray? tools, string effort, JsonNode? schema, string? forced, DateTime today)
    {
        int strength = effort switch { "minimal" or "none" or "low" => 8, "medium" => 32, "high" => 256, "xhigh" => 512, _ => throw new BadRequest($"reasoning_effort inconnu : {effort}") };
        tokens.Add(tokenizer.Begin);
        int first = 0; string? instructions = null;
        if (messages.Count > 0 && (string?)messages[0]?["role"] is "system" or "developer")
        {
            instructions = Content(messages[0]!["content"]).Replace("Reasoning effort", "Reasoning strength").Replace("Reasoning Effort", "Reasoning Strength").Replace("reasoning effort", "reasoning strength").Replace("REASONING EFFORT", "REASONING STRENGTH");
            first = 1;
        }
        var parts = new List<string> { "You are an open source large language model trained by Meta Superintelligence Labs", "Knowledge cutoff: 2026-02-28.", $"Current date: {today:yyyy-MM-dd}." };
        if (!string.IsNullOrEmpty(instructions)) parts.Add(instructions);
        if (tools is { Count: > 0 }) parts.Add(Tools(tools).Trim());
        if (schema != null) parts.Add("In your final response to the user's latest message the output must adhere to the following json schema: " + Esc(Python(schema)));
        if (instructions?.Contains("reasoning strength:", StringComparison.OrdinalIgnoreCase) != true) parts.Add($"Reasoning strength: {strength}.");
        parts.Add(Recipients(tools));
        Open("system"); text.Append(string.Join("\n\n", parts)); Special(tokenizer.EndTurn);
        Checkpoints.Add(tokens.Count);

        var calls = new Dictionary<string, string>();
        for (int i = first; i < messages.Count; i++)
        {
            var m = messages[i] ?? throw new BadRequest("Message vide.");
            string role = (string?)m["role"] ?? throw new BadRequest("Message sans rôle.");
            bool followed = i + 1 < messages.Count && (string?)messages[i + 1]?["role"] == role;
            switch (role)
            {
                case "system" or "developer" or "user":
                    Open(role); Append(m["content"]); Special(tokenizer.EndTurn);
                    break;
                case "tool":
                    string name = (string?)m["name"] ?? calls.GetValueOrDefault((string?)m["tool_call_id"] ?? "") ?? throw new BadRequest("Message tool sans nom ni tool_call_id connu.");
                    Open("tool " + Header(name)); text.Append($"<tool_output name=\"{Attribute(name)}\">\n"); Append(m["content"]); text.Append("\n</tool_output>"); Special(tokenizer.EndTurn);
                    break;
                case "assistant":
                    string? reasoning = (string?)m["reasoning_content"] ?? (string?)m["reasoning"];
                    string body = Content(m["content"]);
                    if (!string.IsNullOrEmpty(reasoning)) { Open("assistant to=self"); text.Append(Esc(reasoning)); Special(tokenizer.EndMessage); }
                    if (m["tool_calls"] is JsonArray { Count: > 0 } list)
                    {
                        if (body.Length > 0) { Open("assistant to=commentary"); text.Append(body); Special(tokenizer.EndMessage); }
                        for (int k = 0; k < list.Count; k++)
                        {
                            string tool = (string?)list[k]?["function"]?["name"] ?? throw new BadRequest("Appel d'outil sans nom.");
                            if ((string?)list[k]!["id"] is string id) calls[id] = tool;
                            var raw = list[k]!["function"]!["arguments"];
                            JsonObject arguments;
                            try { arguments = raw is JsonObject o ? o : JsonNode.Parse(string.IsNullOrWhiteSpace((string?)raw) ? "{}" : (string)raw!) as JsonObject ?? throw new JsonException(); }
                            catch (JsonException) { throw new BadRequest($"Arguments de l'outil {tool} : objet JSON attendu."); }
                            Open("assistant to=" + Header(tool));
                            text.Append($"<atem:function_calls>\n<atem:invoke name=\"{Attribute(tool)}\">\n");
                            foreach (var (key, value) in arguments)
                                text.Append($"<atem:parameter name=\"{Attribute(key)}\">{(value is JsonValue v && v.GetValueKind() == JsonValueKind.String ? Esc(v.GetValue<string>()) : Esc(Python(value)))}</atem:parameter>\n");
                            text.Append("</atem:invoke>\n</atem:function_calls>");
                            Special(k + 1 < list.Count || followed ? tokenizer.EndMessage : tokenizer.EndTurn);
                        }
                    }
                    else if (body.Length > 0 || string.IsNullOrEmpty(reasoning)) { Open("assistant to=user"); text.Append(body); Special(tokenizer.EndTurn); }
                    break;
                default: throw new BadRequest($"Rôle inconnu : {role}");
            }
        }
        Flush();
        if (tokens.Count > Checkpoints[^1]) Checkpoints.Add(tokens.Count);
        Special(tokenizer.Start);
        text.Append("assistant");
        if (forced != null) { text.Append(" to=" + forced); Special(tokenizer.Message); }
        Flush();
        return tokens.ToArray();
    }
}

/// <summary>Découpe la sortie du modèle en raisonnement, contenu et appels d'outils, jeton par jeton.</summary>
sealed partial class ChatOutput(Tokenizer tokenizer, JsonArray? tools, string[] stops, string? forced)
{
    [GeneratedRegex("""<atem:invoke name="([^"]*)">(.*?)</atem:invoke>""", RegexOptions.Singleline)] private static partial Regex Invoke();
    [GeneratedRegex("""<atem:parameter name="([^"]*)">(.*?)</atem:parameter>""", RegexOptions.Singleline)] private static partial Regex Parameter();

    public sealed record Call(string Id, string Name, string Arguments);
    enum State { Header, Body, Between }
    State state = forced == null ? State.Header : State.Body;
    string recipient = forced ?? "user";
    readonly StringBuilder buffer = new();   // en-tête, ou corps d'un appel d'outil
    readonly StringBuilder held = new();     // fin de contenu qui pourrait commencer une chaîne d'arrêt
    Decoder utf8 = Encoding.UTF8.GetDecoder();
    public List<Call> Calls { get; } = [];
    public bool Stopped { get; private set; }

    string Text(int token)
    {
        var bytes = tokenizer.Bytes(token);
        Span<char> chars = stackalloc char[bytes.Length + 2];
        return new(chars[..utf8.GetChars(bytes, chars, false)]);
    }

    /// <summary>Consomme un jeton ; renvoie le texte de raisonnement et de contenu à émettre.</summary>
    public (string Reasoning, string Content) Feed(int token)
    {
        if (token == tokenizer.Start) { state = State.Header; buffer.Clear(); return ("", ""); }
        if (token == tokenizer.Message && state != State.Body)
        {
            var m = buffer.ToString(); int to = m.IndexOf("to=", StringComparison.Ordinal);
            recipient = to < 0 ? "user" : m[(to + 3)..].Trim();
            state = State.Body; buffer.Clear(); utf8 = Encoding.UTF8.GetDecoder();
            return ("", "");
        }
        if (token == tokenizer.EndMessage || token == tokenizer.EndTurn || token == tokenizer.End) { var rest = Close(); state = State.Between; return ("", rest); }
        string text = Text(token);
        if (state == State.Header) { buffer.Append(text); return ("", ""); }
        if (state == State.Between) return ("", "");
        if (recipient == "self") return (text, "");
        if (recipient is "user" or "commentary") return ("", Release(text));
        buffer.Append(text);
        return ("", "");
    }

    /// <summary>Fin de la génération : rend le texte retenu et termine un appel d'outil en cours.</summary>
    public string Close()
    {
        string rest = Stopped ? "" : held.ToString();
        held.Clear();
        if (state == State.Body && recipient is not ("self" or "user" or "commentary"))
            foreach (Match call in Invoke().Matches(buffer.ToString()))
            {
                string name = WebUtility.HtmlDecode(call.Groups[1].Value);
                var schema = tools?.Select(t => t?["function"] ?? t).FirstOrDefault(f => (string?)f?["name"] == name)?["parameters"]?["properties"];
                var arguments = new JsonObject();
                foreach (Match p in Parameter().Matches(call.Groups[2].Value))
                {
                    string key = WebUtility.HtmlDecode(p.Groups[1].Value), value = p.Groups[2].Value;
                    JsonNode? node = JsonValue.Create(value);
                    if ((schema?[key]?["type"] is not JsonValue type || type.GetValueKind() != JsonValueKind.String || type.GetValue<string>() != "string"))
                        try { node = JsonNode.Parse(value); } catch (JsonException) { }
                    arguments[key] = node;
                }
                Calls.Add(new("call_" + Guid.NewGuid().ToString("N")[..24], name, arguments.ToJsonString(Json.Relaxed)));
            }
        buffer.Clear();
        return rest;
    }

    string Release(string text)
    {
        if (stops.Length == 0 || Stopped) return Stopped ? "" : text;
        held.Append(text);
        string all = held.ToString();
        int cut = stops.Select(s => all.IndexOf(s, StringComparison.Ordinal)).Where(i => i >= 0).DefaultIfEmpty(-1).Min();
        if (cut >= 0) { Stopped = true; held.Clear(); return all[..cut]; }
        int keep = 0;
        foreach (var s in stops) for (int n = Math.Min(s.Length - 1, all.Length); n > keep; n--) if (all.EndsWith(s[..n], StringComparison.Ordinal)) { keep = n; break; }
        held.Clear(); held.Append(all[^keep..]);
        return all[..^keep];
    }
}

static class Json
{
    public static readonly JsonSerializerOptions Relaxed = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
}
