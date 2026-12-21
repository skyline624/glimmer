using static Glimmer.Asm;

namespace Glimmer;

/// <summary>Attention GQA de Muse : 32 têtes Q de 128, deux têtes KV. Chaque bloc traite un jeton et une tête KV
/// (16 têtes Q), ce qui correspond exactement aux 16 lignes d'un mma.m16n8k16 FP16.</summary>
public static class AttentionKernels
{
    public const int Heads = 16, Dim = 128, QueryBytes = Heads * Dim * 2;
    // Lignes de la matrice fusionnée Q|K|V|porte.
    public const int RowK = 4096, RowV = 4352, RowGate = 4608, Rows = 8704;

    static string Pack(Asm a, string lo, string hi)
    {
        string h0 = a.H("cvt.rn.f16.f32", lo), h1 = a.H("cvt.rn.f16.f32", hi);
        return a.B("mov.b32", $"{{{h0}, {h1}}}");
    }

    /// <summary>Adresse de la page contenant `position` (u32) : base de la couche + table[position/64]·unité + tête·32 Kio.</summary>
    static string Page(Asm a, string pages, string table, string page, string head)
    {
        string index = a.Reg("u32");
        a.Op($"ld.global.u32 {index}, [{a.At(table, page, 4)}]");
        return a.L("add.u64", a.At(pages, index, Layout.UnitBytes), a.L("mul.wide.u32", head, Layout.PageHeadBytes));
    }

    /// <summary>Normes Q/K, RoPE (couches locales) et écriture de K et V dans le cache. Un bloc par (jeton, tête KV).
    /// Paramètres : y, qw, kw, q (sortie), pages de la couche, table des pages (par emplacement), pas de table (u32),
    /// lignes (emplacement, position), table cos/sin.</summary>
    public static KernelSource Project(bool rope)
    {
        var a = new Asm(rope ? "project_local" : "project_global", 256);
        string y = a.Ptr(), qw = a.Ptr(), kw = a.Ptr(), q = a.Ptr(), pages = a.Ptr(), table = a.Ptr(), tableStride = a.Int(), rows = a.Ptr(), angles = a.Ptr();
        string tid = a.Tid(), lane = a.And(tid, 31), warp = a.Shr(tid, 5), block = a.Block();
        string t = a.Shr(block, 1), head = a.And(block, 1), slot = a.Reg("u32"), pos = a.Reg("u32");
        a.Op($"ld.global.v2.u32 {{{slot}, {pos}}}, [{a.At(rows, t, 8)}]");
        table = a.At(table, a.Mul(slot, tableStride), 4);
        y = a.At(y, t, Rows * 4);
        q = a.At(q, block, QueryBytes);
        string d = a.Mul(lane, 4); // quatre dimensions consécutives par voie
        string[] cos = [], sin = [];
        if (rope)
        {
            var v = a.Regs("f32", 4);
            a.Op($"ld.global.v4.f32 {Set(v)}, [{a.At(a.At(angles, pos, Dim * 4), d, 4)}]"); // (cos, sin) par paire
            cos = [v[0], v[2]]; sin = [v[1], v[3]];
        }
        string[] Vector(string row)
        {
            var v = a.Regs("f32", 4);
            a.Op($"ld.global.v4.f32 {Set(v)}, [{a.At(y, a.U("add.u32", row, d), 4)}]");
            return v;
        }
        void Normalize(string[] v, string weights)
        {
            string sum = a.F("mov.f32", Hex(0));
            foreach (var f in v) a.Op($"fma.rn.f32 {sum}, {f}, {f}, {sum}");
            a.Reduce("add.f32", sum);
            string inverse = a.F("rsqrt.approx.f32", a.F("fma.rn.f32", sum, Hex(1.0 / Dim), Hex(1e-5)));
            var w = a.Regs("f32", 4);
            a.Op($"ld.global.v4.f32 {Set(w)}, [{a.At(weights, d, 4)}]");
            for (int i = 0; i < 4; i++) { a.Op($"mul.f32 {v[i]}, {v[i]}, {inverse}"); a.Op($"mul.f32 {v[i]}, {v[i]}, {w[i]}"); }
            if (rope)
                for (int i = 0; i < 2; i++)
                {
                    string re = a.F("mul.f32", v[2 * i], cos[i]), im = a.F("mul.f32", v[2 * i], sin[i]);
                    a.Op($"fma.rn.f32 {re}, {a.F("neg.f32", v[2 * i + 1])}, {sin[i]}, {re}");
                    a.Op($"fma.rn.f32 {im}, {v[2 * i + 1]}, {cos[i]}, {im}");
                    v[2 * i] = re; v[2 * i + 1] = im;
                }
        }
        // Q : deux têtes par warp, rangées comme fragments A.
        for (int k = 0; k < 2; k++)
        {
            string h = a.Mad(warp, 2, k);
            var v = Vector(a.Mul(a.Mad(head, Heads, h), Dim));
            Normalize(v, qw);
            for (int i = 0; i < 2; i++)
            {
                string dim = a.U("add.u32", d, 2 * i), kk = a.And(dim, 15);
                string voice = a.Mad(a.And(h, 7), 4, a.And(a.Shr(kk, 1), 3));
                string frag = a.U("add.u32", a.Shr(h, 3), a.Mul(a.Shr(kk, 3), 2));
                string word = a.Mad(voice, 32, a.Mad(a.Shr(dim, 4), 4, frag));
                a.Op($"st.global.b32 [{a.At(q, word, 4)}], {Pack(a, v[2 * i], v[2 * i + 1])}");
            }
        }
        string page = Page(a, pages, table, a.Shr(pos, 6), head), local = a.And(pos, 63);
        string end = a.Label(), notK = a.Label();
        a.Branch(notK, a.P("setp.ne.u32", warp, 0));
        {
            var v = Vector(a.Mad(head, Dim, RowK));
            Normalize(v, kw);
            for (int i = 0; i < 2; i++)
            {
                string dim = a.U("add.u32", d, 2 * i), c = a.And(a.Shr(dim, 1), 3);
                string word = a.Mad(c, 16, a.Mad(a.Shr(dim, 4), 2, a.And(a.Shr(dim, 3), 1)));
                a.Op($"st.global.b32 [{a.At(a.At(page, local, 256), word, 4)}], {Pack(a, v[2 * i], v[2 * i + 1])}");
            }
        }
        a.Branch(end);
        a.Mark(notK);
        a.Branch(end, a.P("setp.ne.u32", warp, 1));
        {
            var v = Vector(a.Mad(head, Dim, RowV));
            string basis = a.At(a.L("add.u64", page, 16384), a.Shr(local, 4), 4096);
            string half = a.And(a.Shr(pos, 3), 1), pair = a.And(a.Shr(pos, 1), 3), odd = a.And(pos, 1);
            for (int i = 0; i < 4; i++)
            {
                string dim = a.U("add.u32", d, i), voice = a.Mad(a.And(dim, 7), 4, pair);
                string element = a.Mad(voice, 64, a.Mad(a.Shr(dim, 3), 4, a.Mad(half, 2, odd)));
                a.Op($"st.global.b16 [{a.At(basis, element, 2)}], {a.H("cvt.rn.f16.f32", v[i])}");
            }
        }
        a.Mark(end);
        return a.Build();
    }

    /// <summary>Produit scalaire, softmax en ligne, combinaison des V, porte sigmoïde et quantification pour la projection O.
    /// Les huit warps se partagent les positions par tranches de 16 puis fusionnent leurs résultats partiels.
    /// Paramètres : q, pages de la couche, table, pas de table, lignes, y (porte), x, échelles, ratios, sommes, fenêtre (positions visibles).</summary>
    public static KernelSource Attend()
    {
        var a = new Asm("attend", 256);
        string q = a.Ptr(), pages = a.Ptr(), table = a.Ptr(), tableStride = a.Int(), rows = a.Ptr(), y = a.Ptr(), x = a.Ptr(), xs = a.Ptr(), ratios = a.Ptr(), sums = a.Ptr(), window = a.Int();
        a.Shared("merge", 4 * 8192);
        string tid = a.Tid(), lane = a.And(tid, 31), warp = a.Shr(tid, 5), block = a.Block();
        string t = a.Shr(block, 1), head = a.And(block, 1), slot = a.Reg("u32"), pos = a.Reg("u32");
        a.Op($"ld.global.v2.u32 {{{slot}, {pos}}}, [{a.At(rows, t, 8)}]");
        table = a.At(table, a.Mul(slot, tableStride), 4);
        string c = a.And(lane, 3), r = a.Shr(lane, 2);
        string end = a.U("add.u32", pos, 1), low = a.U("sub.u32", a.U("max.u32", end, window), window);
        q = a.At(a.At(q, block, QueryBytes), lane, 128);
        var query = a.Regs("b32", 32);
        for (int i = 0; i < 32; i += 4) a.Op($"ld.global.v4.b32 {Set(query[i..(i + 4)])}, [{q}+{i * 4}]");
        var acc = Enumerable.Range(0, 16).Select(_ => a.Regs("f32", 4)).ToArray();
        foreach (var f in acc.SelectMany(v => v)) a.Op($"mov.f32 {f}, {Hex(0)}");
        const double none = -1e30;
        string[] max = [a.F("mov.f32", Hex(none)), a.F("mov.f32", Hex(none))], mass = [a.F("mov.f32", Hex(0)), a.F("mov.f32", Hex(0))];
        string scale = Hex(1.4426950408889634 / Math.Sqrt(Dim)); // scores en log2
        string kLane = a.Mad(r, 256, a.Mul(c, 64)), vLane = a.Mad(lane, 128, 16384);

        a.Loop(a.U("add.u32", a.Shr(low, 4), warp), a.U("add.u32", a.Shr(pos, 4), 1), 8, step =>
        {
            string page = Page(a, pages, table, a.Shr(step, 2), head);
            string inside = a.At(page, a.And(step, 3), 4096), keys = a.L("add.u64", inside, a.L("cvt.u64.u32", kLane)), values = a.L("add.u64", inside, a.L("cvt.u64.u32", vLane));
            var k = a.Regs("b32", 32); var v = a.Regs("b32", 32);
            for (int h = 0; h < 2; h++)
                for (int i = 0; i < 16; i += 4) a.Op($"ld.global.v4.b32 {Set(k[(h * 16 + i)..(h * 16 + i + 4)])}, [{keys}+{h * 2048 + i * 4}]");
            for (int i = 0; i < 32; i += 4) a.Op($"ld.global.v4.b32 {Set(v[i..(i + 4)])}, [{values}+{i * 4}]");
            var s = new[] { a.Regs("f32", 4), a.Regs("f32", 4) };
            string first = a.Mad(step, 16, a.Mul(c, 2));
            for (int h = 0; h < 2; h++)
            {
                foreach (var f in s[h]) a.Op($"mov.f32 {f}, {Hex(0)}");
                for (int j = 0; j < 8; j++)
                    a.Op($"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {Set(s[h])}, {Set(query[(j * 4)..(j * 4 + 4)])}, {Set(k[(h * 16 + j * 2)..(h * 16 + j * 2 + 2)])}, {Set(s[h])}");
                for (int o = 0; o < 2; o++)
                {
                    string p = a.U("add.u32", first, h * 8 + o), masked = a.P("setp.lt.u32", p, low);
                    a.Op($"setp.ge.or.u32 {masked}, {p}, {end}, {masked}");
                    foreach (int i in new[] { o, o + 2 })
                    {
                        a.Op($"mul.f32 {s[h][i]}, {s[h][i]}, {scale}");
                        a.Op($"selp.f32 {s[h][i]}, {Hex(2 * none)}, {s[h][i]}, {masked}");
                    }
                }
            }
            var probability = new[] { a.Regs("f32", 4), a.Regs("f32", 4) };
            var decay = new string[2];
            for (int i = 0; i < 2; i++)
            {
                string m = a.F("max.f32", a.F("max.f32", s[0][2 * i], s[0][2 * i + 1]), a.F("max.f32", s[1][2 * i], s[1][2 * i + 1]));
                a.Reduce("max.f32", m, 2, 1);
                a.Op($"max.f32 {m}, {m}, {max[i]}");
                decay[i] = a.F("ex2.approx.f32", a.F("sub.f32", max[i], m));
                a.Op($"mov.f32 {max[i]}, {m}");
                string sum = a.F("mov.f32", Hex(0));
                for (int h = 0; h < 2; h++)
                    for (int o = 0; o < 2; o++)
                    {
                        a.Op($"ex2.approx.f32 {probability[h][2 * i + o]}, {a.F("sub.f32", s[h][2 * i + o], m)}");
                        a.Op($"add.f32 {sum}, {sum}, {probability[h][2 * i + o]}");
                    }
                a.Reduce("add.f32", sum, 2, 1);
                a.Op($"fma.rn.f32 {mass[i]}, {mass[i]}, {decay[i]}, {sum}");
            }
            // Le maximum change rarement après les premières tranches : remise à l'échelle seulement si nécessaire.
            string steady = a.P("setp.eq.f32", decay[0], Hex(1)), all = a.Reg("pred"), skip = a.Label();
            a.Op($"setp.eq.and.f32 {steady}, {decay[1]}, {Hex(1)}, {steady}");
            a.Op($"vote.sync.all.pred {all}, {steady}, 0xffffffff");
            a.Branch(skip, all);
            foreach (var f in acc) for (int i = 0; i < 4; i++) a.Op($"mul.f32 {f[i]}, {f[i]}, {decay[i / 2]}");
            a.Mark(skip);
            string[] pf = [Pack(a, probability[0][0], probability[0][1]), Pack(a, probability[0][2], probability[0][3]), Pack(a, probability[1][0], probability[1][1]), Pack(a, probability[1][2], probability[1][3])];
            for (int j = 0; j < 16; j++)
                a.Op($"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {Set(acc[j])}, {Set(pf)}, {Set(v[(j * 2)..(j * 2 + 2)])}, {Set(acc[j])}");
        });

        // Fusion : maximum et masse globaux par tête, puis trois tours d'additions par paires de warps.
        string buffer = a.U("mov.u32", "merge");
        a.Barrier();
        string mine = a.U("add.u32", buffer, a.Mad(warp, 256, a.Mul(lane, 8)));
        a.Op($"st.shared.v2.f32 [{mine}], {Set(max)}"); a.Op($"st.shared.v2.f32 [{mine}+2048], {Set(mass)}");
        a.Barrier();
        string[] top = [a.F("mov.f32", Hex(2 * none)), a.F("mov.f32", Hex(2 * none))], total = [a.F("mov.f32", Hex(0)), a.F("mov.f32", Hex(0))];
        string column = a.U("add.u32", buffer, a.Mul(lane, 8));
        var m8 = Enumerable.Range(0, 8).Select(_ => a.Regs("f32", 2)).ToArray(); var l8 = Enumerable.Range(0, 8).Select(_ => a.Regs("f32", 2)).ToArray();
        for (int i = 0; i < 8; i++)
        {
            a.Op($"ld.shared.v2.f32 {Set(m8[i])}, [{column}+{i * 256}]"); a.Op($"ld.shared.v2.f32 {Set(l8[i])}, [{column}+{i * 256 + 2048}]");
            for (int k = 0; k < 2; k++) a.Op($"max.f32 {top[k]}, {top[k]}, {m8[i][k]}");
        }
        var weight = new string[2];
        for (int k = 0; k < 2; k++)
        {
            for (int i = 0; i < 8; i++) a.Op($"fma.rn.f32 {total[k]}, {l8[i][k]}, {a.F("ex2.approx.f32", a.F("sub.f32", m8[i][k], top[k]))}, {total[k]}");
            weight[k] = a.F("div.full.f32", a.F("ex2.approx.f32", a.F("sub.f32", max[k], top[k])), total[k]);
        }
        foreach (var f in acc) for (int i = 0; i < 4; i++) a.Op($"mul.f32 {f[i]}, {f[i]}, {weight[i / 2]}");
        a.Barrier();
        string finish = a.Label();
        for (int round = 0; round < 3; round++)
        {
            // Au tour n, les warps multiples de 2^n restent ; les impairs donnent leur partie au précédent.
            string rank = a.Shr(warp, round), pair = a.Shr(rank, 1), receive = a.Label(), next = a.Label();
            string active = a.P("setp.eq.u32", a.And(warp, (1 << round) - 1), 0);
            string area = a.U("add.u32", buffer, a.Mad(pair, 8192, a.Mul(lane, 16)));
            string wait = a.Label();
            string idle = a.Reg("pred"); a.Op($"not.pred {idle}, {active}");
            a.Branch(wait, idle);
            a.Branch(wait, a.P("setp.eq.u32", a.And(rank, 1), 0));
            for (int j = 0; j < 16; j++) a.Op($"st.shared.v4.f32 [{area}+{j * 512}], {Set(acc[j])}");
            a.Mark(wait);
            a.Barrier();
            a.Branch(next, idle);
            a.Branch(next, a.P("setp.ne.u32", a.And(rank, 1), 0));
            for (int j = 0; j < 16; j++)
            {
                var o = a.Regs("f32", 4);
                a.Op($"ld.shared.v4.f32 {Set(o)}, [{area}+{j * 512}]");
                for (int i = 0; i < 4; i++) a.Op($"add.f32 {acc[j][i]}, {acc[j][i]}, {o[i]}");
            }
            a.Mark(next);
            a.Barrier();
        }
        // Le warp 0 dépose les 16×128 valeurs, puis chaque warp quantifie un groupe (deux têtes) après la porte.
        a.Branch(finish, a.P("setp.ne.u32", warp, 0));
        for (int j = 0; j < 16; j++)
        {
            string dst = a.U("add.u32", buffer, a.Mad(r, Dim * 4, a.Mad(c, 8, j * 32)));
            a.Op($"st.shared.v2.f32 [{dst}], {{{acc[j][0]}, {acc[j][1]}}}");
            a.Op($"st.shared.v2.f32 [{dst}+{8 * Dim * 4}], {{{acc[j][2]}, {acc[j][3]}}}");
        }
        a.Mark(finish);
        a.Barrier();
        string firstColumn = a.Mad(warp, 256, a.Mad(a.And(lane, 7), 32, a.Mul(a.Shr(lane, 3), 4)));
        string from = a.U("add.u32", buffer, a.Mul(firstColumn, 4)), gate = a.At(a.At(y, t, Rows * 4), a.U("add.u32", a.Mad(head, 2048, RowGate), firstColumn), 4);
        var z = a.Regs("f32", 8); var g8 = a.Regs("f32", 8);
        for (int i = 0; i < 2; i++)
        {
            a.Op($"ld.shared.v4.f32 {Set(z[(i * 4)..(i * 4 + 4)])}, [{from}+{i * 64}]");
            a.Op($"ld.global.v4.f32 {Set(g8[(i * 4)..(i * 4 + 4)])}, [{gate}+{i * 64}]");
        }
        for (int i = 0; i < 8; i++) a.Op($"mul.f32 {z[i]}, {z[i]}, {StateKernels.Sigmoid(a, g8[i])}");
        string peak = StateKernels.Peak(a);
        StateKernels.Peak(a, peak, z);
        StateKernels.BlockReduce(a, "max.f32", lane, warp, peak, "merge"); // une tranche de la projection O par tête KV
        string group = a.Mad(head, 8, warp);
        StateKernels.Scale(a, tid, peak, null, a.At(xs, head, Layout.ScaleBytes), t);
        StateKernels.Quantize(a, lane, z, peak, a.At(a.At(x, t, 4096), group, 256), a.At(ratios, group, Layout.RatioBytes), a.At(sums, head, Layout.SumBytes), t, warp);
        return a.Build();
    }
}
