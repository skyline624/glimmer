using System.Diagnostics;
using Glimmer;

string Option(string name, string missing) { int i = Array.IndexOf(args, name); return i >= 0 && i + 1 < args.Length ? args[i + 1] : missing; }
string model = Option("--model", "/mnt/donnees/modeles/muse-glimmer-1.5-30b-gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");

string reference = Option("--reference", ".cache/reference.json");
switch (args.FirstOrDefault())
{
    case "reference": await Reference.Create(Option("--url", "http://127.0.0.1:8130"), Option("--sources", "/mnt/donnees/llama.cpp/docs"), reference); return 0;
    case "check":
        using (var engine = Load()) return Reference.Compare(engine, reference, int.Parse(Option("--chunk", "512"))) ? 0 : 1;
    case "bench":
        using (var engine = Load())
            Bench.Run(engine, Option("--requests", "1,2,4,8,16,32,64,128").Split(',').Select(int.Parse).ToArray(), int.Parse(Option("--context", "512")), int.Parse(Option("--steps", "48")), args.Contains("--profile"));
        return 0;
    case "serve":
        Server.Run(Load(), Option("--url", "http://127.0.0.1:8130"), Option("--name", "muse-glimmer"), int.Parse(Option("--mixed", "192")));
        return 0;
    case "load":
        foreach (int agents in Option("--agents", "1,8,32").Split(',').Select(int.Parse))
            await global::Load.Run(Option("--url", "http://127.0.0.1:8130"), agents, int.Parse(Option("--turns", "3")), int.Parse(Option("--shared", "3000")), int.Parse(Option("--history", "5000")), int.Parse(Option("--added", "500")), int.Parse(Option("--output", "300")));
        return 0;
    case "team": // seul, vote et équipe sur des problèmes à réponse vérifiable
        await Exam.Run(Option("--url", "http://127.0.0.1:8130"), Option("--tasks", ".cache/tasks/aime2026.json"), int.Parse(Option("--agents", "8")), int.Parse(Option("--rounds", "3")), int.Parse(Option("--budget", "32768")), int.Parse(Option("--skip", "0")), int.Parse(Option("--count", "1000")), args.Contains("--solo"), int.Parse(Option("--parallel", "8")));
        return 0;
    case "tokens": // compare le découpage de texte à celui de llama-server
        return await Reference.CompareTokens(model, Option("--url", "http://127.0.0.1:8131"), Option("--sources", "/mnt/donnees/llama.cpp"));
    case "tune":
        using (var engine = Load()) Bench.Tune(engine, Option("--requests", "8,16,32,64,512").Split(',').Select(int.Parse).ToArray(), double.Parse(Option("--seconds", "1")));
        return 0;
    case "latency": Latency.Run(); return 0;
    case "speculate":
        using (var engine = Load()) Bench.Speculate(engine, Option("--requests", "1,2,4,8,16").Split(',').Select(int.Parse).ToArray(), reference);
        return 0;
    case "depth":
        using (var engine = Load()) Bench.Depth(engine, int.Parse(Option("--context", "261120")));
        return 0;
    case "vision": return Images.Check(Encoder(), Option("--images", ".cache/images"), args.Contains("--thorough"));
    case "peak": Peak.Run(); return 0;
    case "micro":
        int[] List(string name, string missing) => Option(name, missing).Split(',').Select(int.Parse).ToArray();
        Micro.Run(List("--tokens", "1,8,32,128,512"), List("--widths", "6656,19968,4096"), List("--warps", "4,8,16"), List("--tiles", "8,16,32,64"), List("--stacks", "1,2"), double.Parse(Option("--seconds", "2")));
        return 0;
    default: Console.Error.WriteLine("Usage : glimmer serve|load|check|bench|tune|micro|peak|reference|vision [--model F] [--reference F]"); return 2;
}

string Encoder() => Option("--vision", Path.Combine(Path.GetDirectoryName(model)!, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"));

Engine Load()
{
    var clock = Stopwatch.StartNew();
    var engine = new Engine(model, 0, new() { Slots = int.Parse(Option("--slots", "128")), MaxContext = int.Parse(Option("--max-context", "262144")), MarginMb = int.Parse(Option("--margin", "400")), CacheMb = int.Parse(Option("--cache-mb", "0")), DraftPath = args.Contains("--no-draft") ? null : Option("--draft", Path.Combine(Path.GetDirectoryName(model)!, "dflash-" + Path.GetFileName(model))), DraftSlots = int.Parse(Option("--draft-slots", "16")),
        VisionPath = args[0] != "serve" || args.Contains("--no-vision") ? null : Encoder(), ImageTokens = int.Parse(Option("--image-tokens", "4096")) });
    Console.WriteLine($"chargement {clock.Elapsed.TotalSeconds:F1} s, cache {engine.TotalUnits} unités ({(long)engine.TotalUnits * Layout.UnitBytes >> 20} Mio)");
    return engine;
}
