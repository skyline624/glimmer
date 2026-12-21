using static Glimmer.Asm;

namespace Glimmer;

/// <summary>Noyaux propres au brouillon DFlash-2 : quantification simple et convolutions dynamiques le long du bloc.</summary>
public static class DraftKernels
{
    public const int Width = 6656, Coefficients = Width / 16 * 4; // [côté][décalage][groupe de 16 dimensions]

    sealed class Frame
    {
        public readonly string Tid, Lane, Warp, Block;
        public readonly string[] Group, Column;
        /// <summary>Groupes traités par un warp ; un groupe absent refait le dernier.</summary>
        public Frame(Asm a, int groups)
        {
            Tid = a.Tid(); Lane = a.And(Tid, 31); Warp = a.Shr(Tid, 5); Block = a.Block();
            Group = Enumerable.Range(0, (groups + 7) / 8).Select(i => a.U("min.u32", a.U("add.u32", Warp, i * 8), groups - 1)).ToArray();
            Column = Group.Select(g => a.Mad(g, 256, a.Mad(a.And(Lane, 7), 32, a.Mul(a.Shr(Lane, 3), 4)))).ToArray();
        }
    }

    static string[] Floats(Asm a, string row, string column)
    {
        string p = a.At(row, column, 4); var v = a.Regs("f32", 8);
        a.Op($"ld.global.v4.f32 {Set(v[..4])}, [{p}]"); a.Op($"ld.global.v4.f32 {Set(v[4..])}, [{p}+64]");
        return v;
    }
    static string[] Halves(Asm a, string row, string column, int offset = 0)
    {
        string p = a.At(row, column, 2);
        return [.. StateKernels.Halves(a, p, offset), .. StateKernels.Halves(a, p, offset + 32)];
    }

    static void Finish(Asm a, Frame f, string[][] v, string x, string xs, string ratios, string sums, string token)
    {
        string max = StateKernels.Peak(a);
        foreach (var t in v) StateKernels.Peak(a, max, t);
        StateKernels.BlockReduce(a, "max.f32", f.Lane, f.Warp, max, "partial");
        StateKernels.Scale(a, f.Tid, max, null, xs, token);
        for (int i = 0; i < v.Length; i++) StateKernels.Quantize(a, f.Lane, v[i], max, a.At(x, f.Group[i], 256), a.At(ratios, f.Group[i], Layout.RatioBytes), sums, token, f.Group[i]);
    }

    /// <summary>Quantifie une tranche telle quelle, un bloc par jeton. Paramètres : source, pas de la source (octets), x, pas de x
    /// (octets), échelles, ratios, sommes de la tranche.</summary>
    public static KernelSource Raw(int groups, bool half)
    {
        var a = new Asm($"raw_{groups}{(half ? "h" : "")}", 256);
        string source = a.Ptr(), stride = a.Int(), x = a.Ptr(), pitch = a.Int(), xs = a.Ptr(), ratios = a.Ptr(), sums = a.Ptr();
        a.Shared("partial", 32);
        var f = new Frame(a, groups);
        source = a.L("mad.wide.u32", f.Block, stride, source); x = a.L("mad.wide.u32", f.Block, pitch, x);
        Finish(a, f, f.Column.Select(c => half ? Halves(a, source, c) : Floats(a, source, c)).ToArray(), x, xs, ratios, sums, f.Block);
        return a.Build();
    }

    /// <summary>Convolution dynamique de noyau 2 : r[t] = Σ_i (c[t][i] + base[i])·v[t − i], sans sortir du bloc de `length` jetons.</summary>
    static string[][] Convolve(Asm a, Frame f, string dynamic, string basis, int side, string length, Func<string, string[][]> values)
    {
        string t = f.Block, previous = a.U("sub.u32", t, a.U("min.u32", a.U("rem.u32", t, length), 1));
        string inside = a.F("selp.f32", Hex(0), Hex(1), a.P("setp.eq.u32", a.U("rem.u32", t, length), 0));
        string c = a.At(dynamic, t, 2 * Coefficients * 2);
        var r = new string[f.Group.Length][];
        for (int tap = 0; tap < 2; tap++)
        {
            var v = values(tap == 0 ? t : previous);
            for (int i = 0; i < r.Length; i++)
            {
                // Coefficient = quartets hauts + quartets bas (matrice 8 bits en deux moitiés).
                string p = a.At(c, a.Shr(f.Column[i], 4), 2); int o = (side * 2 + tap) * (Width / 16) * 2;
                var k = new string[2];
                for (int g = 0; g < 2; g++)
                {
                    string hi = a.Reg("b16"), lo = a.Reg("b16");
                    a.Op($"ld.global.b16 {hi}, [{p}+{o + g * 2}]"); a.Op($"ld.global.b16 {lo}, [{p}+{o + g * 2 + Coefficients * 2}]");
                    k[g] = a.F("add.f32", a.F("cvt.f32.f16", hi), a.F("cvt.f32.f16", lo));
                }
                var b = Floats(a, a.L("add.u64", basis, (side * 2 + tap) * Width * 4), f.Column[i]);
                if (tap == 0) r[i] = a.Regs("f32", 8);
                for (int j = 0; j < 8; j++)
                {
                    string w = a.F("add.f32", b[j], k[j / 4]);
                    if (tap == 0) a.Op($"mul.f32 {r[i][j]}, {w}, {v[i][j]}");
                    else a.Op($"fma.rn.f32 {r[i][j]}, {a.F("mul.f32", w, inside)}, {v[i][j]}, {r[i][j]}");
                }
            }
        }
        return r;
    }

    /// <summary>Entrée d'un sous-bloc : convolution de n (états normalisés) puis quantification.
    /// Paramètres : n, coefficients, base, x, échelles, ratios, sommes, longueur de bloc.</summary>
    public static KernelSource Enter()
    {
        var a = new Asm("draft_enter", 256);
        string n = a.Ptr(), dynamic = a.Ptr(), basis = a.Ptr(), x = a.Ptr(), xs = a.Ptr(), ratios = a.Ptr(), sums = a.Ptr(), length = a.Int();
        a.Shared("partial", 32);
        var f = new Frame(a, Width / 256);
        var v = Convolve(a, f, dynamic, basis, 0, length, t => { string row = a.At(n, t, Width * 4); return f.Column.Select(c => Floats(a, row, c)).ToArray(); });
        Finish(a, f, v, a.At(x, f.Block, Width), xs, ratios, sums, f.Block);
        return a.Build();
    }

    /// <summary>Sortie d'un sous-bloc : h += convolution de y (somme de `parts` tranches), puis n = rms(h)·pre, rangé et quantifié.
    /// parts = 0 : première norme, sans sortie à ajouter.
    /// Paramètres : h, y, coefficients, base, pre, n, x, échelles, ratios, sommes, longueur de bloc.</summary>
    public static KernelSource Leave(int parts)
    {
        var a = new Asm($"draft_leave_{parts}", 256);
        string h = a.Ptr(), y = a.Ptr(), dynamic = a.Ptr(), basis = a.Ptr(), pre = a.Ptr(), n = a.Ptr(), x = a.Ptr(), xs = a.Ptr(), ratios = a.Ptr(), sums = a.Ptr(), length = a.Int();
        a.Shared("partial", 32);
        int groups = Width / 256;
        var f = new Frame(a, groups);
        string row = a.At(h, f.Block, Width * 4);
        var v = f.Column.Select(c => Floats(a, row, c)).ToArray();
        if (parts > 0)
        {
            var add = Convolve(a, f, dynamic, basis, 1, length, t =>
            {
                string p = a.At(y, t, parts * Width * 2);
                var sum = f.Column.Select(c => Halves(a, p, c)).ToArray();
                for (int k = 1; k < parts; k++)
                    for (int i = 0; i < sum.Length; i++) { var more = Halves(a, p, f.Column[i], k * Width * 2); for (int j = 0; j < 8; j++) a.Op($"add.f32 {sum[i][j]}, {sum[i][j]}, {more[j]}"); }
                return sum;
            });
            for (int i = 0; i < v.Length; i++)
            {
                for (int j = 0; j < 8; j++) a.Op($"add.f32 {v[i][j]}, {v[i][j]}, {add[i][j]}");
                string p = a.At(row, f.Column[i], 4);
                a.Op($"st.global.v4.f32 [{p}], {Set(v[i][..4])}"); a.Op($"st.global.v4.f32 [{p}+64], {Set(v[i][4..])}");
            }
        }
        string total = a.F("mov.f32", Hex(0));
        for (int i = 0; i < v.Length; i++)
        {
            string present = a.F("selp.f32", Hex(1), Hex(0), a.P("setp.lt.u32", a.U("add.u32", f.Warp, i * 8), groups));
            foreach (var r in v[i]) a.Op($"fma.rn.f32 {total}, {r}, {a.F("mul.f32", r, present)}, {total}");
        }
        StateKernels.BlockReduce(a, "add.f32", f.Lane, f.Warp, total, "partial");
        string inverse = a.F("rsqrt.approx.f32", a.F("fma.rn.f32", total, Hex(1.0 / Width), Hex(1e-5))), store = a.At(n, f.Block, Width * 4);
        for (int i = 0; i < v.Length; i++)
        {
            var w = Floats(a, pre, f.Column[i]);
            for (int j = 0; j < 8; j++) { a.Op($"mul.f32 {v[i][j]}, {v[i][j]}, {inverse}"); a.Op($"mul.f32 {v[i][j]}, {v[i][j]}, {w[j]}"); }
            string p = a.At(store, f.Column[i], 4);
            a.Op($"st.global.v4.f32 [{p}], {Set(v[i][..4])}"); a.Op($"st.global.v4.f32 [{p}+64], {Set(v[i][4..])}");
        }
        Finish(a, f, v, a.At(x, f.Block, Width), xs, ratios, sums, f.Block);
        return a.Build();
    }
}
