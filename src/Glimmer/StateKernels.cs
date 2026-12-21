using static Glimmer.Asm;

namespace Glimmer;

/// <summary>Normes, quantification des activations, activation SwiGLU et sélection des candidats.</summary>
public static class StateKernels
{
    /// <summary>Colonnes traitées par une voie : deux mots de quatre colonnes, à e et e+16.</summary>
    static string FirstColumn(Asm a, string lane) => a.Mad(a.And(lane, 7), 32, a.Mul(a.Shr(lane, 3), 4));

    /// <summary>Quantifie un groupe de 256 valeurs (8 par voie) en INT8 symétrique selon son propre maximum, puis range son
    /// ratio et sa somme. peak : maximum de la tranche ; x, ratios : adresses du groupe ; sums : sommes de la tranche.</summary>
    internal static void Quantize(Asm a, string lane, string[] v, string peak, string x, string ratios, string sums, string token, string group)
    {
        string max = Peak(a);
        Peak(a, max, v);
        a.Reduce("max.f32", max);
        string inverse = a.F("div.full.f32", Hex(127), max), ratio = a.F("div.full.f32", max, peak);
        string sum = a.Reg("s32");
        a.Op($"mov.b32 {sum}, 0");
        var words = new string[2];
        for (int h = 0; h < 2; h++)
        {
            string word = a.U("mov.u32", 0);
            for (int b = 0; b < 4; b++)
            {
                string q = a.Reg("s32");
                a.Op($"cvt.rni.s32.f32 {q}, {a.F("mul.f32", v[h * 4 + b], inverse)}");
                a.Op($"add.s32 {sum}, {sum}, {q}");
                a.Op($"bfi.b32 {word}, {q}, {word}, {b * 8}, 8");
            }
            words[h] = word;
        }
        a.Op($"st.global.v2.b32 [{a.At(x, lane, 8)}], {Set(words)}");
        a.Reduce("add.s32", sum);
        // Layout.Sum(jeton, groupe)
        string voice = a.Mad(a.And(token, 7), 4, a.And(a.Shr(group, 1), 3));
        string half = a.Mad(voice, 8, a.Mad(a.Shr(group, 4), 4, a.Mad(a.And(a.Shr(group, 3), 1), 2, a.And(group, 1))));
        string dst = a.At(a.At(sums, a.Shr(token, 3), 512), half, 2), value = a.H("cvt.rn.f16.f32", a.F("mul.f32", a.F("cvt.rn.f32.s32", sum), ratio)), where = a.At(ratios, token, 4);
        a.If(a.P("setp.eq.u32", lane, 0), () => { a.Op($"st.global.b16 [{dst}], {value}"); a.Op($"st.global.f32 [{where}], {ratio}"); });
    }

    /// <summary>Maximum absolu courant ; plancher pour éviter la division par zéro.</summary>
    internal static string Peak(Asm a) => a.F("mov.f32", Hex(1e-20));
    internal static void Peak(Asm a, string max, IEnumerable<string> v) { foreach (var f in v) a.Op($"max.f32 {max}, {max}, {a.F("abs.f32", f)}"); }

    /// <summary>Range l'échelle de la tranche (divisée par 16, voir Layout).
    /// gain : facteur appliqué aux valeurs réelles par rapport à celles qui seront quantifiées.</summary>
    internal static void Scale(Asm a, string tid, string max, string? gain, string xs, string token)
    {
        string scale = a.F("mul.f32", max, Hex(1.0 / 127 / 16));
        if (gain != null) a.Op($"mul.f32 {scale}, {scale}, {gain}");
        string dst = a.At(xs, token, 4);
        a.If(a.P("setp.eq.u32", tid, 0), () => a.Op($"st.global.f32 [{dst}], {scale}"));
    }

    /// <summary>Lit `count` valeurs FP16 consécutives (multiple de 4) et les convertit en FP32.</summary>
    internal static string[] Halves(Asm a, string address, int offset, int count = 4)
    {
        var h = a.Regs("b16", count);
        for (int i = 0; i < count; i += 4) a.Op($"ld.global.v4.b16 {Set(h[i..(i + 4)])}, [{address}+{offset + 2 * i}]");
        return h.Select(v => a.F("cvt.f32.f16", v)).ToArray();
    }

    /// <summary>Huit valeurs FP16 d'une voie dans un groupe.</summary>
    static string[] Half8(Asm a, string ptr, string column, int offset = 0)
    {
        string p = a.At(ptr, column, 2);
        return [.. Halves(a, p, offset), .. Halves(a, p, offset + 32)];
    }

    static string[] Load8(Asm a, string ptr, string column, int stride = 4)
    {
        string p = a.At(ptr, column, stride);
        var v = a.Regs("f32", 8);
        a.Op($"ld.global.v4.f32 {Set(v[..4])}, [{p}]");
        a.Op($"ld.global.v4.f32 {Set(v[4..])}, [{p}+64]");
        return v;
    }

    /// <summary>Réduction de `r` sur les 256 fils du bloc ; op = add.f32 ou max.f32.</summary>
    internal static void BlockReduce(Asm a, string op, string lane, string warp, string r, string symbol)
    {
        a.Reduce(op, r);
        string buffer = a.U("mov.u32", symbol), slot = a.U("add.u32", buffer, a.Mul(warp, 4));
        a.If(a.P("setp.eq.u32", lane, 0), () => a.Op($"st.shared.f32 [{slot}], {r}"));
        a.Barrier();
        for (int i = 0; i < 8; i++)
        {
            string t = a.Reg("f32");
            a.Op($"ld.shared.f32 {t}, [{buffer}+{i * 4}]");
            a.Op(i == 0 ? $"mov.f32 {r}, {t}" : $"{op} {r}, {r}, {t}");
        }
        a.Barrier();
    }

    /// <summary>Fin d'un sous-bloc et début du suivant, un bloc par jeton :
    /// h += y/rms(y, 1e-8)·post, puis z = h/rms(h, eps)·pre, quantifié.
    /// Paramètres : h, y, post, pre, x, échelles, ratios, sommes, sélection (u32 : jeton source de chaque sortie), pas de y (flottants).
    /// y est la somme de `parts` tranches consécutives (voir ProductKernels) ; 0 : début du modèle, sans résidu.
    /// fresh : z part de y seul, sans résidu ni norme de sortie.</summary>
    public static KernelSource Norm(int width, int parts, float eps, bool fresh = false)
    {
        int groups = width / 256;
        bool residual = parts > 0;
        var a = new Asm($"norm_{width}_{parts}{(fresh ? "_fresh" : "")}", 256);
        string h = a.Ptr(), y = a.Ptr(), post = a.Ptr(), pre = a.Ptr(), x = a.Ptr(), xs = a.Ptr(), ratios = a.Ptr(), sums = a.Ptr(), select = a.Ptr(), stride = a.Int();
        a.Shared("partial", 32);
        string tid = a.Tid(), lane = a.And(tid, 31), warp = a.Shr(tid, 5), index = a.Block(), t = a.Reg("u32");
        a.Op($"ld.global.u32 {t}, [{a.At(select, index, 4)}]");
        h = a.At(h, t, width * 4);
        string sum = a.F("mov.f32", Hex(0)), max = Peak(a), first = FirstColumn(a, lane);
        if (residual) y = a.L("add.u64", y, a.L("shl.b64", a.L("mul.wide.u32", t, stride), 1));
        // Chaque warp garde ses quatre groupes au plus en registres : une seule attente mémoire par lecture groupée.
        // Un groupe absent (indice ≥ groups) relit le dernier, avec un poids nul.
        int turns = (groups + 7) / 8;
        var group = new string[turns]; var column = new string[turns]; var present = new string[turns];
        for (int i = 0; i < turns; i++)
        {
            string g = a.U("add.u32", warp, i * 8);
            present[i] = a.F("selp.f32", Hex(1), Hex(0), a.P("setp.lt.u32", g, groups));
            group[i] = a.U("min.u32", g, groups - 1); column[i] = a.Mad(group[i], 256, first);
        }
        string[][] Gather(string p) => column.Select(c => Load8(a, p, c)).ToArray();
        string[][] Slab(int k) => column.Select(c => Half8(a, y, c, k * width * 2)).ToArray();
        var v = fresh ? Slab(0) : Gather(h);
        if (fresh)
            for (int k = 1; k < parts; k++)
            {
                var more = Slab(k);
                for (int i = 0; i < turns; i++) for (int j = 0; j < 8; j++) a.Op($"add.f32 {v[i][j]}, {v[i][j]}, {more[i][j]}");
            }
        else if (residual)
        {
            var d = Slab(0); var w = Gather(post);
            for (int k = 1; k < parts; k++)
            {
                var more = Slab(k);
                for (int i = 0; i < turns; i++) for (int j = 0; j < 8; j++) a.Op($"add.f32 {d[i][j]}, {d[i][j]}, {more[i][j]}");
            }
            for (int i = 0; i < turns; i++) foreach (var f in d[i]) a.Op($"fma.rn.f32 {sum}, {f}, {a.F("mul.f32", f, present[i])}, {sum}");
            BlockReduce(a, "add.f32", lane, warp, sum, "partial");
            string factor = a.F("rsqrt.approx.f32", a.F("fma.rn.f32", sum, Hex(1.0 / width), Hex(1e-8)));
            a.Op($"mov.f32 {sum}, {Hex(0)}");
            for (int i = 0; i < turns; i++)
            {
                for (int j = 0; j < 8; j++) a.Op($"fma.rn.f32 {v[i][j]}, {a.F("mul.f32", d[i][j], factor)}, {w[i][j]}, {v[i][j]}");
                string dst = a.At(h, column[i], 4);
                a.Op($"st.global.v4.f32 [{dst}], {Set(v[i][..4])}"); a.Op($"st.global.v4.f32 [{dst}+64], {Set(v[i][4..])}");
            }
        }
        var p8 = Gather(pre);
        for (int i = 0; i < turns; i++)
        {
            foreach (var f in v[i]) a.Op($"fma.rn.f32 {sum}, {f}, {a.F("mul.f32", f, present[i])}, {sum}");
            for (int j = 0; j < 8; j++) a.Op($"mul.f32 {v[i][j]}, {v[i][j]}, {p8[i][j]}");
            Peak(a, max, v[i]);
        }
        BlockReduce(a, "add.f32", lane, warp, sum, "partial");
        BlockReduce(a, "max.f32", lane, warp, max, "partial");
        Scale(a, tid, max, a.F("rsqrt.approx.f32", a.F("fma.rn.f32", sum, Hex(1.0 / width), Hex(eps))), xs, index);
        x = a.At(x, index, width);
        for (int i = 0; i < turns; i++)
            Quantize(a, lane, v[i], max, a.At(x, group[i], 256), a.At(ratios, group[i], Layout.RatioBytes), sums, index, group[i]);
        return a.Build();
    }

    /// <summary>silu(gate)·up quantifié ; y = [gate, up] par jeton. Un bloc par jeton et par tranche.
    /// Paramètres : y, x, échelles, ratios, sommes.</summary>
    public static KernelSource Swiglu(int width)
    {
        int slabs = Layout.Slabs(width), each = width / 256 / slabs;
        var a = new Asm("swiglu", 256);
        string y = a.Ptr(), x = a.Ptr(), xs = a.Ptr(), ratios = a.Ptr(), sums = a.Ptr();
        a.Shared("partial", 32);
        string tid = a.Tid(), lane = a.And(tid, 31), warp = a.Shr(tid, 5), block = a.Block();
        string t = a.U("div.u32", block, slabs), slab = a.U("rem.u32", block, slabs), first = FirstColumn(a, lane);
        y = a.At(a.At(y, t, width * 4), slab, each * 512); x = a.At(a.At(x, t, width), slab, each * 256);
        xs = a.At(xs, slab, Layout.ScaleBytes); sums = a.At(sums, slab, Layout.SumBytes);
        string max = Peak(a);
        int turns = (each + 7) / 8;
        // Un groupe absent recalcule le dernier : même résultat écrit deux fois.
        var group = Enumerable.Range(0, turns).Select(i => a.U("min.u32", a.U("add.u32", warp, i * 8), each - 1)).ToArray();
        var column = group.Select(g => a.Mad(g, 256, first)).ToArray();
        var values = column.Select(c => Half8(a, y, c)).ToArray(); var others = column.Select(c => Half8(a, y, c, width * 2)).ToArray();
        for (int i = 0; i < turns; i++)
        {
            for (int k = 0; k < 8; k++) values[i][k] = a.F("mul.f32", a.F("mul.f32", others[i][k], values[i][k]), Sigmoid(a, values[i][k]));
            Peak(a, max, values[i]);
        }
        BlockReduce(a, "max.f32", lane, warp, max, "partial");
        Scale(a, tid, max, null, xs, t);
        ratios = a.At(ratios, slab, each * Layout.RatioBytes);
        for (int i = 0; i < turns; i++) Quantize(a, lane, values[i], max, a.At(x, group[i], 256), a.At(ratios, group[i], Layout.RatioBytes), sums, t, group[i]);
        return a.Build();
    }

    internal static string Sigmoid(Asm a, string v)
    {
        string e = a.F("ex2.approx.f32", a.F("mul.f32", v, Hex(-1.4426950408889634)));
        return a.F("rcp.approx.f32", a.F("add.f32", e, Hex(1)));
    }

    public const int Candidates = 256, CandidateStride = 8 + Candidates * 8;

    /// <summary>Logits finaux d'un jeton par bloc : plafonnement 20·tanh(x·scale/20), log-somme-exp, puis au moins `keep`
    /// meilleurs candidats. Sortie par jeton : (nombre u32, lse f32) puis (indice u32, logit f32)…
    /// Paramètres : logits bruts, sortie.</summary>
    public static KernelSource Top(int vocab, int pitch, float scale, float cap, int keep)
    {
        const int bins = 2048; // pas de 1/64 sous le maximum
        var a = new Asm($"top_{keep}", 256);
        string y = a.Ptr(), output = a.Ptr();
        a.Shared("partial", 32); a.Shared("bins", bins * 4);
        string tid = a.Tid(), lane = a.And(tid, 31), warp = a.Shr(tid, 5), block = a.Block();
        y = a.At(y, block, pitch * 2); output = a.At(output, block, CandidateStride);
        string Logit(string i)
        {
            string h = a.Reg("b16");
            a.Op($"ld.global.b16 {h}, [{a.At(y, i, 2)}]");
            string v = a.F("cvt.f32.f16", h);
            return cap == 0 ? a.F("mul.f32", v, Hex(scale)) : a.F("mul.f32", a.F("tanh.approx.f32", a.F("mul.f32", v, Hex(scale / cap))), Hex(cap));
        }
        string max = a.F("mov.f32", Hex(-1e30));
        a.Loop(tid, vocab, 256, i => a.Op($"max.f32 {max}, {max}, {Logit(i)}"));
        a.Reduce("max.f32", max);
        string buffer = a.U("mov.u32", "partial");
        string slot = a.U("add.u32", buffer, a.Mul(warp, 4));
        a.If(a.P("setp.eq.u32", lane, 0), () => a.Op($"st.shared.f32 [{slot}], {max}"));
        a.Barrier();
        for (int i = 0; i < 8; i++) { string v = a.Reg("f32"); a.Op($"ld.shared.f32 {v}, [{buffer}+{i * 4}]"); a.Op($"max.f32 {max}, {max}, {v}"); }
        string histogram = a.U("mov.u32", "bins");
        a.Loop(tid, bins, 256, i => a.Op($"st.shared.u32 [{a.U("add.u32", histogram, a.Mul(i, 4))}], 0"));
        a.Barrier();
        string Bin(string v)
        {
            string b = a.U("cvt.rzi.u32.f32", a.F("mul.f32", a.F("sub.f32", max, v), Hex(64)));
            return a.U("min.u32", b, bins - 1);
        }
        string sum = a.F("mov.f32", Hex(0));
        a.Loop(tid, vocab, 256, i =>
        {
            string v = Logit(i);
            a.Op($"add.f32 {sum}, {sum}, {a.F("ex2.approx.f32", a.F("mul.f32", a.F("sub.f32", v, max), Hex(1.4426950408889634)))}");
            a.Op($"atom.shared.add.u32 {a.Reg("u32")}, [{a.U("add.u32", histogram, a.Mul(Bin(v), 4))}], 1");
        });
        BlockReduce(a, "add.f32", lane, warp, sum, "partial");
        // Premier intervalle dont le cumul atteint `keep` (calcul identique sur tous les fils).
        string cut = a.U("mov.u32", 0), total = a.U("mov.u32", 0), top = a.Label(), done = a.Label();
        a.Mark(top);
        string n = a.Reg("u32");
        a.Op($"ld.shared.u32 {n}, [{a.U("add.u32", histogram, a.Mul(cut, 4))}]");
        a.Op($"add.u32 {total}, {total}, {n}");
        a.Branch(done, a.P("setp.ge.u32", total, keep));
        a.Op($"add.u32 {cut}, {cut}, 1");
        a.Branch(top, a.P("setp.lt.u32", cut, bins - 1));
        a.Mark(done);
        a.Barrier();
        a.If(a.P("setp.eq.u32", tid, 0), () => a.Op($"st.shared.u32 [{buffer}], 0"));
        a.Barrier();
        a.Loop(tid, vocab, 256, i =>
        {
            string v = Logit(i), skip = a.Label();
            a.Branch(skip, a.P("setp.gt.u32", Bin(v), cut));
            string k = a.Reg("u32");
            a.Op($"atom.shared.add.u32 {k}, [{buffer}], 1");
            a.Branch(skip, a.P("setp.ge.u32", k, Candidates));
            string p = a.At(output, k, 8);
            a.Op($"st.global.u32 [{p}+8], {i}"); a.Op($"st.global.f32 [{p}+12], {v}");
            a.Mark(skip);
        });
        a.Barrier();
        string found = a.Reg("u32");
        a.Op($"ld.shared.u32 {found}, [{buffer}]");
        found = a.U("min.u32", found, Candidates);
        string lse = a.F("add.f32", max, a.F("mul.f32", a.F("lg2.approx.f32", sum), Hex(0.6931471805599453)));
        a.If(a.P("setp.eq.u32", tid, 0), () => { a.Op($"st.global.u32 [{output}], {found}"); a.Op($"st.global.f32 [{output}+4], {lse}"); });
        return a.Build();
    }
}
