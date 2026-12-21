using static Glimmer.Asm;

namespace Glimmer;

/// <summary>Produits poids 4 bits × activations INT8.</summary>
public static class ProductKernels
{
    static string[] Load4(Asm a, string type, string space, string ptr, int offset, int count)
    {
        var r = a.Regs(type, count);
        for (int i = 0; i < count; i += 4) a.Op($"ld.{space}.v4.{type} {Set(r[i..(i + 4)])}, [{ptr}+{offset + i * 4}]");
        return r;
    }

    /// <summary>Un seul vecteur : un warp par tuile de 16 lignes, dp4a. Limité par la bande passante de la carte.
    /// Paramètres : poids, échelles, x, xs, sortie, lignes. `parts` découpe la largeur en tranches (blocs plus nombreux).</summary>
    public static KernelSource Vector(int width, int warps, int parts = 1)
    {
        int all = width / Layout.Group, groups = all / parts;
        var a = new Asm($"gemv_{width}_{warps}_{parts}", warps * 32);
        string w = a.Ptr(), sc = a.Ptr(), x = a.Ptr(), xs = a.Ptr(), y = a.Ptr();
        string tid = a.Tid(), lane = a.And(tid, 31), c = a.And(lane, 3), r = a.Shr(lane, 2);
        string block = a.Block(), part = a.U("rem.u32", block, parts), tile = a.Mad(a.U("div.u32", block, parts), warps, a.Shr(tid, 5));
        string column = a.Mul(part, groups);
        w = a.At(a.At(a.At(w, tile, all * Layout.TileBytes), column, Layout.TileBytes), lane, 64);
        sc = a.At(a.At(a.At(sc, tile, all * Layout.TileScaleBytes), column, Layout.TileScaleBytes), r, 4);
        x = a.At(a.At(x, column, 256), c, 64); xs = a.At(xs, column, Layout.MaxBatch * 8);
        string rows = a.Int();
        string f0 = a.F("mov.f32", Hex(0)), f1 = a.F("mov.f32", Hex(0)), mask = a.B("mov.b32", "0x0F0F0F0F");
        // Lecture anticipée : le groupe suivant est demandé avant de calculer le groupe courant.
        var next = Load4(a, "b32", "global", w, 0, 16);
        for (int g = 0; g < groups; g++)
        {
            var q = next;
            if (g + 1 < groups) next = Load4(a, "b32", "global", w, (g + 1) * Layout.TileBytes, 16);
            var v = Load4(a, "b32", "global", x, g * 256, 16);
            string d0 = a.Reg("s32"), d1 = a.Reg("s32");
            a.Op($"mov.b32 {d0}, 0"); a.Op($"mov.b32 {d1}, 0");
            for (int i = 0; i < 16; i++)
            {
                string lo = a.B("and.b32", q[i], mask), hi = a.B("shr.b32", q[i], 4);
                a.Op($"and.b32 {hi}, {hi}, {mask}");
                a.Op($"dp4a.s32.s32 {d0}, {lo}, {v[i]}, {d0}");
                a.Op($"dp4a.s32.s32 {d1}, {hi}, {v[i]}, {d1}");
            }
            Accumulate(a, sc, g, xs, d0, d1, f0, f1);
        }
        a.Reduce("add.f32", f0, 2, 1); a.Reduce("add.f32", f1, 2, 1);
        string dst = a.At(y, a.Mad(part, rows, a.Mad(tile, 16, r)), 4);
        a.If(a.P("setp.eq.u32", c, 0), () => { a.Op($"st.global.f32 [{dst}], {f0}"); a.Op($"st.global.f32 [{dst}+32], {f1}"); });
        return a.Build();
    }

    static void Accumulate(Asm a, string sc, int g, string xs, string d0, string d1, string f0, string f1)
    {
        string sx = a.Reg("f32"), sum = a.Reg("f32");
        a.Op($"ld.global.v2.f32 {{{sx}, {sum}}}, [{xs}+{g * Layout.MaxBatch * 8}]");
        a.Op($"mul.f32 {sum}, {sum}, {Hex(-0.25)}"); // réparti sur les quatre voies de la ligne
        foreach (var (d, f, o) in new[] { (d0, f0, 0), (d1, f1, 32) })
        {
            var (s, m) = Scale(a, sc, g * Layout.TileScaleBytes + o);
            string t = a.F("cvt.rn.f32.s32", d);
            a.Op($"mul.f32 {t}, {t}, {sx}");
            a.Op($"fma.rn.f32 {f}, {t}, {s}, {f}");
            a.Op($"fma.rn.f32 {f}, {m}, {sum}, {f}");
        }
    }

    static (string S, string M) Scale(Asm a, string sc, int offset)
    {
        string h0 = a.Reg("b16"), h1 = a.Reg("b16");
        a.Op($"ld.global.v2.b16 {{{h0}, {h1}}}, [{sc}+{offset}]");
        return (a.F("cvt.f32.f16", h0), a.F("cvt.f32.f16", h1));
    }

    /// <summary>Lot de jetons : Tensor Cores INT8 (mma.m16n8k32). Chaque bloc traite warps×16 lignes et `tokens` jetons ;
    /// les activations du groupe courant passent par la mémoire partagée.
    /// Paramètres : poids, échelles, x, xs, sortie, pas de sortie (flottants), pas de x (octets), tuiles de jetons,
    /// lignes. `parts` découpe la largeur en tranches de colonnes calculées par des blocs différents.</summary>
    public static KernelSource Matrix(int width, int tokens, int warps, int parts = 1)
    {
        int all = width / Layout.Group, groups = all / parts, tiles = tokens / 8, share = warps / tiles, words = share == 0 ? 0 : 16 / share;
        if (words is not (2 or 4 or 8 or 16) || warps % tiles != 0) throw new ArgumentException("Découpage de la tuile d'activations non pris en charge.");
        var a = new Asm($"gemm_{width}_{tokens}_{warps}_{parts}", warps * 32);
        string w = a.Ptr(), sc = a.Ptr(), x = a.Ptr(), xs = a.Ptr(), y = a.Ptr();
        string stride = a.Int(), pitch = a.Int(), columns = a.Int(), rows = a.Int();
        a.Shared("tile", tokens * 256);
        string tid = a.Tid(), lane = a.And(tid, 31), warp = a.Shr(tid, 5), c = a.And(lane, 3), r = a.Shr(lane, 2), block = a.Block();
        string token = a.Mul(a.U("rem.u32", block, columns), tokens);
        string rest = a.U("div.u32", block, columns), slab = a.U("rem.u32", rest, parts), tile = a.Mad(a.U("div.u32", rest, parts), warps, warp);
        string column = a.Mul(slab, groups);
        w = a.At(a.At(a.At(w, tile, all * Layout.TileBytes), column, Layout.TileBytes), lane, 64);
        sc = a.At(a.At(a.At(sc, tile, all * Layout.TileScaleBytes), column, Layout.TileScaleBytes), r, 4);
        x = a.At(x, column, 256); xs = a.At(xs, column, Layout.MaxBatch * 8);
        // Mémoire partagée rangée [tranche][huit jetons][voie] : chaque lecture d'un warp couvre 256 octets contigus,
        // sans conflit de banques. Le warp v copie `words` mots par voie pour les jetons 8·(v/share)….
        string part = a.U("rem.u32", warp, share), eight = a.U("div.u32", warp, share);
        string source = a.L("mad.wide.u32", a.U("add.u32", token, a.Mad(eight, 8, r)), pitch, x);
        source = a.At(source, a.Mad(c, 64, a.Mul(part, words * 4)), 1);
        string buffer = a.U("mov.u32", "tile"), get = a.U("add.u32", buffer, a.Mul(lane, 8));
        string put = a.U("add.u32", get, a.Mad(part, words / 2 * tiles * 256, a.Mul(eight, 256)));
        string scaleX = a.At(xs, a.Mad(c, 2, token), 8);
        string mask = a.B("mov.b32", "0x0F0F0F0F");
        var acc = Enumerable.Range(0, tiles).Select(_ => a.Regs("f32", 4)).ToArray();
        foreach (var f in acc.SelectMany(v => v)) a.Op($"mov.f32 {f}, {Hex(0)}");

        string[] LoadX(int g)
        {
            var v = a.Regs("b32", words);
            int n = Math.Min(words, 4);
            for (int i = 0; i < words; i += n) a.Op($"ld.global.v{n}.b32 {Set(v[i..(i + n)])}, [{source}+{g * 256 + i * 4}]");
            return v;
        }
        var nextX = LoadX(0);
        var nextQ = Load4(a, "b32", "global", w, 0, 16);
        for (int g = 0; g < groups; g++)
        {
            var q = nextQ;
            a.Barrier();
            for (int i = 0; i < words; i += 2) a.Op($"st.shared.v2.b32 [{put}+{i / 2 * tiles * 256}], {Set(nextX[i..(i + 2)])}");
            a.Barrier();
            // Petits lots : la mémoire de la carte limite, tout est demandé d'avance. Grands lots : le calcul limite, les poids
            // suivants reprennent les registres au fur et à mesure qu'ils se libèrent.
            bool lazy = tokens >= 64;
            if (g + 1 < groups && !lazy) { nextQ = Load4(a, "b32", "global", w, (g + 1) * Layout.TileBytes, 16); nextX = LoadX(g + 1); }
            if (lazy) nextQ = new string[16];
            var dots = Enumerable.Range(0, tiles).Select(_ => a.Regs("s32", 4)).ToArray();
            foreach (var d in dots.SelectMany(v => v)) a.Op($"mov.b32 {d}, 0");
            for (int s = 0; s < 8; s++)
            {
                var frag = new string[4];
                for (int h = 0; h < 2; h++)
                {
                    frag[2 * h] = a.B("and.b32", q[2 * s + h], mask);
                    frag[2 * h + 1] = a.B("and.b32", a.B("shr.b32", q[2 * s + h], 4), mask);
                }
                for (int t = 0; t < tiles; t++)
                {
                    var b = a.Regs("b32", 2);
                    a.Op($"ld.shared.v2.b32 {Set(b)}, [{get}+{(s * tiles + t) * 256}]");
                    a.Op($"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {Set(dots[t])}, {Set(frag)}, {Set(b)}, {Set(dots[t])}");
                }
                if (lazy && g + 1 < groups && s % 2 == 1)
                {
                    int part4 = s / 2 * 4;
                    Load4(a, "b32", "global", w, (g + 1) * Layout.TileBytes + part4 * 4, 4).CopyTo(nextQ, part4);
                    if (s == 5) nextX = LoadX(g + 1);
                }
            }
            var (s0, m0) = Scale(a, sc, g * Layout.TileScaleBytes);
            var (s1, m1) = Scale(a, sc, g * Layout.TileScaleBytes + 32);
            for (int t = 0; t < tiles; t++)
            {
                var v = a.Regs("f32", 4); // (échelle, somme) de deux jetons voisins
                a.Op($"ld.global.v4.f32 {Set(v)}, [{scaleX}+{g * Layout.MaxBatch * 8 + t * 64}]");
                for (int j = 0; j < 4; j++)
                {
                    string value = a.F("cvt.rn.f32.s32", dots[t][j]), f = acc[t][j];
                    a.Op($"mul.f32 {value}, {value}, {v[j % 2 * 2]}");
                    a.Op($"fma.rn.f32 {f}, {value}, {(j < 2 ? s0 : s1)}, {f}");
                    a.Op($"fma.rn.f32 {f}, {a.F("neg.f32", v[j % 2 * 2 + 1])}, {(j < 2 ? m0 : m1)}, {f}");
                }
            }
        }
        // Sortie [jeton][tranche de colonnes][ligne] : les tranches sont additionnées par le noyau suivant.
        string row = a.Mad(slab, rows, a.Mad(tile, 16, r));
        for (int t = 0; t < tiles; t++)
        for (int j = 0; j < 2; j++)
        {
            string dst = a.At(y, a.Mad(a.U("add.u32", token, a.Mad(c, 2, 8 * t + j)), stride, row), 4);
            a.Op($"st.global.f32 [{dst}], {acc[t][j]}");
            a.Op($"st.global.f32 [{dst}+32], {acc[t][j + 2]}");
        }
        return a.Build();
    }
}
