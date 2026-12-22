using System.Collections.Concurrent;
using System.Text;
using System.Text.RegularExpressions;

namespace Glimmer;

/// <summary>BPE par octets de Muse (pré-découpage o200k). Encode ne reconnaît jamais les jetons spéciaux dans un texte :
/// la structure des conversations est ajoutée par identifiant, un texte d'utilisateur ne peut donc pas l'imiter.</summary>
public sealed partial class Tokenizer
{
    // shortcut: .NET classe les lettres hors du plan de base (CJK rares) comme symboles ; le découpage y est moins compact mais reste valide.
    [GeneratedRegex(@"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")]
    private static partial Regex Words();

    readonly Dictionary<string, int> ids;
    readonly Dictionary<(int, int), (int Rank, int Merged)> merges;
    readonly byte[]?[] bytes;
    readonly int[] single = new int[256];
    readonly ConcurrentDictionary<string, int[]> cache = new();

    public Tokenizer(Gguf file)
    {
        var tokens = (string[])file.Metadata["tokenizer.ggml.tokens"];
        var types = (object[])file.Metadata["tokenizer.ggml.token_type"];
        var rules = (string[])file.Metadata["tokenizer.ggml.merges"];
        var symbol = new char[256]; var value = new Dictionary<char, byte>();
        for (int b = 0, extra = 256; b < 256; b++)
        {
            symbol[b] = b is >= '!' and <= '~' or >= 0xA1 and <= 0xAC or >= 0xAE and <= 0xFF ? (char)b : (char)extra++;
            value[symbol[b]] = (byte)b;
        }
        ids = new(tokens.Length, StringComparer.Ordinal);
        bytes = new byte[tokens.Length][];
        for (int i = 0; i < tokens.Length; i++)
        {
            ids.TryAdd(tokens[i], i);
            if (Convert.ToInt32(types[i]) == 1) bytes[i] = tokens[i].Select(c => value[c]).ToArray();
        }
        for (int b = 0; b < 256; b++) single[b] = ids[symbol[b].ToString()];
        merges = new(rules.Length);
        for (int i = 0; i < rules.Length; i++)
        {
            int cut = rules[i].IndexOf(' ', 1);
            string left = rules[i][..cut], right = rules[i][(cut + 1)..];
            if (ids.TryGetValue(left, out int l) && ids.TryGetValue(right, out int r) && ids.TryGetValue(left + right, out int m)) merges.TryAdd((l, r), (i, m));
        }
        Begin = Special("<|begin_of_text|>"); End = Special("<|end_of_text|>"); Start = Special("<|start|>"); Message = Special("<|message|>");
        EndMessage = Special("<|eom|>"); EndTurn = Special("<|eot|>"); ImageStart = Special("<|image_start|>"); ImageEnd = Special("<|image_end|>");
    }

    public int Begin { get; }
    public int End { get; }
    public int Start { get; }
    public int Message { get; }
    public int EndMessage { get; }
    public int EndTurn { get; }
    public int ImageStart { get; }
    public int ImageEnd { get; }
    public int Special(string name) => ids.TryGetValue(name, out int id) ? id : throw new InvalidDataException($"Jeton spécial absent : {name}");

    public void Encode(string text, List<int> output) { foreach (var m in Words().EnumerateMatches(text)) output.AddRange(Word(text.Substring(m.Index, m.Length))); }
    public List<int> Encode(string text) { var l = new List<int>(); Encode(text, l); return l; }

    int[] Word(string word)
    {
        if (cache.TryGetValue(word, out var known)) return known;
        var parts = new List<int>(Encoding.UTF8.GetBytes(word).Select(b => single[b]));
        while (parts.Count > 1)
        {
            int best = int.MaxValue, at = -1, merged = 0;
            for (int i = 0; i + 1 < parts.Count; i++)
                if (merges.TryGetValue((parts[i], parts[i + 1]), out var m) && m.Rank < best) (best, at, merged) = (m.Rank, i, m.Merged);
            if (at < 0) break;
            parts[at] = merged; parts.RemoveAt(at + 1);
        }
        var result = parts.ToArray();
        if (cache.Count > 200_000) cache.Clear();
        return cache[word] = result;
    }

    /// <summary>Octets d'un jeton ; vide pour un jeton spécial.</summary>
    public ReadOnlySpan<byte> Bytes(int token) => (uint)token < (uint)bytes.Length ? bytes[token] : default;
    public string Decode(IEnumerable<int> tokens) { var b = new List<byte>(); foreach (int t in tokens) b.AddRange(Bytes(t)); return Encoding.UTF8.GetString(b.ToArray()); }
}
