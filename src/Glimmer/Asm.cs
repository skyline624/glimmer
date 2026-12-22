using System.Text;

namespace Glimmer;

/// <summary>Registers : registres par fil au plus ; moins de registres = plus de blocs simultanés par processeur.</summary>
public sealed record KernelSource(string Name, string Ptx, int Threads, int Registers = 255);

/// <summary>Assembleur PTX minimal : registres nommés à la volée, une méthode par type de résultat.</summary>
public sealed class Asm(string name, int threads)
{
    readonly StringBuilder parameters = new(), declarations = new(), body = new();
    int registers, labels, count;
    string guard = "";

    public string Reg(string type) { string r = $"%{type[0]}{registers++}"; declarations.AppendLine($".reg .{type} {r};"); return r; }
    public string[] Regs(string type, int n) => Enumerable.Range(0, n).Select(_ => Reg(type)).ToArray();
    public string Ptr() => Parameter("u64");
    public string Int() => Parameter("u32");
    string Parameter(string type)
    {
        parameters.Append(count == 0 ? "" : ", ").Append($".param .{type} p{count}");
        return Do(type, $"ld.param.{type}", $"[p{count++}]");
    }

    public void Op(string op) => body.Append(guard).Append(op).AppendLine(";");
    string Do(string type, string op, params object[] a) { var r = Reg(type); Op($"{op} {r}, {string.Join(", ", a)}"); return r; }
    public string U(string op, params object[] a) => Do("u32", op, a);
    public string L(string op, params object[] a) => Do("u64", op, a);
    public string F(string op, params object[] a) => Do("f32", op, a);
    public string B(string op, params object[] a) => Do("b32", op, a);
    public string H(string op, params object[] a) => Do("b16", op, a);
    public string P(string op, params object[] a) => Do("pred", op, a);

    public void If(string predicate, Action then) { guard = $"@{predicate} "; then(); guard = ""; }
    public string Label() => $"$L{labels++}";
    public void Mark(string label) => body.AppendLine($"{label}:");
    public void Branch(string label, string? predicate = null) => Op((predicate == null ? "" : $"@{predicate} ") + $"bra {label}");
    public void Barrier() => Op("bar.sync 0");
    public void Shared(string symbol, int bytes) => declarations.AppendLine($".shared .align 16 .b8 {symbol}[{bytes}];");

    /// <summary>Boucle « tant que i &lt; fin » ; le corps reçoit le registre d'indice.</summary>
    public void Loop(string start, object end, object step, Action<string> content)
    {
        string i = U("mov.u32", start), top = Label(), done = Label();
        Mark(top);
        Branch(done, P("setp.ge.u32", i, end));
        content(i);
        Op($"add.u32 {i}, {i}, {step}");
        Branch(top);
        Mark(done);
    }

    public string At(string pointer, string index, int stride) => L("add.u64", pointer, L("mul.wide.u32", index, stride));
    public string Mul(object a, object b) => U("mul.lo.u32", a, b);
    public string Mad(object a, object b, object c) => U("mad.lo.u32", a, b, c);
    public string And(object a, object b) => U("and.b32", a, b);
    public string Shr(object a, object b) => U("shr.u32", a, b);
    public string Tid() => U("mov.u32", "%tid.x");
    public string Block() => U("mov.u32", "%ctaid.x");
    public static string Hex(double v) => $"0f{BitConverter.SingleToUInt32Bits((float)v):X8}";
    public static string Set(IEnumerable<string> r) => "{" + string.Join(", ", r) + "}";
    /// <summary>Voies actives lors des échanges (toutes par défaut).</summary>
    public uint Lanes { get; set; } = 0xffffffff;

    /// <summary>Réduction dans le warp par échanges papillon ; op = add.f32, max.f32, add.u32…</summary>
    public void Reduce(string op, string r, params int[] lanes)
    {
        foreach (int x in lanes.Length > 0 ? lanes : [16, 8, 4, 2, 1])
        {
            var t = Reg("b32");
            Op($"shfl.sync.bfly.b32 {t}, {r}, {x}, 31, 0x{Lanes:x8}");
            Op($"{op} {r}, {r}, {t}");
        }
    }

    public KernelSource Build() => new(name,
        $".version 7.8\n.target sm_86\n.address_size 64\n.visible .entry {name}({parameters})\n{{\n{declarations}{body}ret;\n}}\n", threads);
}
