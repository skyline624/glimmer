using static Glimmer.Asm;

namespace Glimmer;

/// <summary>Produits poids 4 bits × activations INT8 (dispositions : voir Layout). La carte est limitée en puissance :
/// ces noyaux minimisent les instructions et les déplacements autour des Tensor Cores.</summary>
public static class ProductKernels
{
    static string[] Load4(Asm a, string type, string space, string ptr, int offset, int count)
    {
        var r = a.Regs(type, count);
        for (int i = 0; i < count; i += 4) a.Op($"ld.{space}.v4.{type} {Set(r[i..(i + 4)])}, [{ptr}+{offset + i * 4}]");
        return r;
    }

    /// <summary>Échelles s des lignes r et r+8.</summary>
    static string[] Scale(Asm a, string sc, int offset)
    {
        string h0 = a.Reg("b16"), h1 = a.Reg("b16");
        a.Op($"ld.global.v2.b16 {{{h0}, {h1}}}, [{sc}+{offset}]");
        return [a.F("cvt.f32.f16", h0), a.F("cvt.f32.f16", h1)];
    }

    /// <summary>Un seul vecteur : un warp par tuile de 16 lignes, dp4a. Limité par la bande passante de la carte.
    /// Paramètres : poids, s, m, x, échelles, ratios, sommes, sortie (FP16, sans tranches). Un bloc par paquet de lignes.</summary>
    public static KernelSource Vector(int width, int warps)
    {
        int slabs = Layout.Slabs(width), all = width / Layout.Group, groups = all / slabs;
        var a = new Asm($"gemv_{width}_{warps}", warps * 32);
        string w = a.Ptr(), sc = a.Ptr(), zero = a.Ptr(), x = a.Ptr(), xs = a.Ptr(), ratios = a.Ptr(), sums = a.Ptr(), y = a.Ptr();
        string tid = a.Tid(), lane = a.And(tid, 31), c = a.And(lane, 3), r = a.Shr(lane, 2), tile = a.Mad(a.Block(), warps, a.Shr(tid, 5));
        w = a.At(a.At(w, tile, all * Layout.TileBytes), lane, 64);
        sc = a.At(a.At(sc, tile, all * Layout.TileScaleBytes), r, 4);
        zero = a.At(a.At(zero, tile, slabs * Layout.TileZeroBytes), lane, 32);
        x = a.At(x, c, 64); sums = a.At(sums, lane, 16);
        string[] total = [a.F("mov.f32", Hex(0)), a.F("mov.f32", Hex(0))];
        string mask = a.B("mov.b32", "0xF0F0F0F0");
        var next = Load4(a, "b32", "global", w, 0, 16); // lecture anticipée d'un groupe
        for (int slab = 0; slab < slabs; slab++)
        {
            string[] f = [a.F("mov.f32", Hex(0)), a.F("mov.f32", Hex(0))];
            for (int g = slab * groups; g < (slab + 1) * groups; g++)
            {
                var q = next;
                if (g + 1 < all) next = Load4(a, "b32", "global", w, (g + 1) * Layout.TileBytes, 16);
                var v = Load4(a, "b32", "global", x, g * 256, 16);
                string[] d = a.Regs("s32", 2);
                foreach (var i in d) a.Op($"mov.b32 {i}, 0");
                for (int i = 0; i < 16; i++)
                {
                    a.Op($"dp4a.s32.s32 {d[0]}, {a.B("and.b32", a.B("shl.b32", q[i], 4), mask)}, {v[i]}, {d[0]}");
                    a.Op($"dp4a.s32.s32 {d[1]}, {a.B("and.b32", q[i], mask)}, {v[i]}, {d[1]}");
                }
                var s = Scale(a, sc, g * Layout.TileScaleBytes);
                string ratio = a.Reg("f32");
                a.Op($"ld.global.f32 {ratio}, [{ratios}+{g * Layout.RatioBytes}]");
                for (int k = 0; k < 2; k++) a.Op($"fma.rn.f32 {f[k]}, {a.F("mul.f32", a.F("cvt.rn.f32.s32", d[k]), ratio)}, {s[k]}, {f[k]}");
            }
            a.Reduce("add.f32", f[0], 2, 1); a.Reduce("add.f32", f[1], 2, 1);
            var z = a.Regs("f32", 4);
            foreach (var i in z) a.Op($"mov.f32 {i}, {Hex(0)}");
            Zeros(a, zero, a.L("add.u64", sums, slab * Layout.SumBytes), groups, [z], slab * Layout.TileZeroBytes);
            string scale = a.Reg("f32");
            a.Op($"ld.global.f32 {scale}, [{xs}+{slab * Layout.ScaleBytes}]");
            for (int k = 0; k < 2; k++) a.Op($"fma.rn.f32 {total[k]}, {a.F("sub.f32", f[k], z[2 * k])}, {scale}, {total[k]}");
        }
        string dst = a.At(y, a.Mad(tile, 16, r), 2);
        string[] h = total.Select(v => a.H("cvt.rn.f16.f32", v)).ToArray();
        a.If(a.P("setp.eq.u32", c, 0), () => // la voie c=0 porte le jeton 0 (fragment C : colonnes 2c, 2c+1)
        {
            for (int k = 0; k < 2; k++) a.Op($"st.global.b16 [{dst}+{k * 16}], {h[k]}");
        });
        return a.Build();
    }

    /// <summary>z += m · sommes par Tensor Cores FP16 (colonnes = groupes).</summary>
    static void Zeros(Asm a, string zero, string sums, int groups, string[][] z, int offset)
    {
        for (int s = 0; s < (groups + 15) / 16; s++)
        {
            var m = Load4(a, "b32", "global", zero, offset + s * 16, 4);
            for (int t = 0; t < z.Length; t++)
            {
                var b = a.Regs("b32", 2);
                a.Op($"ld.global.v2.b32 {Set(b)}, [{sums}+{t * 512 + s * 8}]");
                a.Op($"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {Set(z[t])}, {Set(m)}, {Set(b)}, {Set(z[t])}");
            }
        }
    }

    /// <summary>Lot de jetons : Tensor Cores INT8. Un bloc = (tuile de `tokens` jetons, tranche, warps×stack×16 lignes).
    /// Les activations du groupe courant passent par la mémoire partagée, rangées [tranche k][huit jetons][voie] pour que
    /// chaque lecture d'un warp couvre 256 octets contigus. `stack` tuiles de lignes par warp réutilisent chaque lecture.
    /// Paramètres : poids, s, m, x, échelles, ratios, sommes, sortie, pas de x (octets), tuiles de jetons, lignes.</summary>
    public static KernelSource Matrix(int width, int tokens, int warps, int stack = 1, bool twice = false)
    {
        int slabs = Layout.Slabs(width), all = width / Layout.Group, groups = all / slabs, tiles = tokens / 8, share = warps / tiles, words = share == 0 ? 0 : 16 / share;
        if (words is not (2 or 4 or 8 or 16) || warps % tiles != 0) throw new ArgumentException("Découpage de la tuile d'activations non pris en charge.");
        var a = new Asm($"gemm_{width}_{tokens}_{warps}_{stack}", warps * 32);
        string w = a.Ptr(), sc = a.Ptr(), zero = a.Ptr(), x = a.Ptr(), xs = a.Ptr(), ratios = a.Ptr(), sums = a.Ptr(), y = a.Ptr();
        string pitch = a.Int(), columns = a.Int(), rows = a.Int();
        a.Shared("tile", (twice ? 2 : 1) * tokens * 256);
        string tid = a.Tid(), lane = a.And(tid, 31), warp = a.Shr(tid, 5), c = a.And(lane, 3), r = a.Shr(lane, 2), block = a.Block();
        string tokenTile = a.U("rem.u32", block, columns), token = a.Mul(tokenTile, tokens);
        string rest = a.U("div.u32", block, columns), slab = a.U("rem.u32", rest, slabs);
        string tile = a.Mad(a.U("div.u32", rest, slabs), warps * stack, a.Mul(warp, stack)), column = a.Mul(slab, groups);
        w = a.At(a.At(a.At(w, tile, all * Layout.TileBytes), column, Layout.TileBytes), lane, 64);
        sc = a.At(a.At(a.At(sc, tile, all * Layout.TileScaleBytes), column, Layout.TileScaleBytes), r, 4);
        zero = a.At(a.At(zero, a.Mad(tile, slabs, slab), Layout.TileZeroBytes), lane, 32);
        x = a.At(x, column, 256);
        sums = a.At(a.At(a.At(sums, slab, Layout.SumBytes), a.Mul(tokenTile, tiles), 512), lane, 16);
        ratios = a.At(a.At(ratios, column, Layout.RatioBytes), a.Mad(c, 2, token), 4);
        string part = a.U("rem.u32", warp, share), eight = a.U("div.u32", warp, share);
        string source = a.At(a.L("mad.wide.u32", a.U("add.u32", token, a.Mad(eight, 8, r)), pitch, x), a.Mad(c, 64, a.Mul(part, words * 4)), 1);
        string buffer = a.U("mov.u32", "tile"), get = a.U("add.u32", buffer, a.Mul(lane, 8));
        string put = a.U("add.u32", get, a.Mad(part, words / 2 * tiles * 256, a.Mul(eight, 256)));
        string mask = a.B("mov.b32", "0xF0F0F0F0");
        var acc = Enumerable.Range(0, stack).Select(_ => Enumerable.Range(0, tiles).Select(_ => a.Regs("f32", 4)).ToArray()).ToArray();
        foreach (var f in acc.SelectMany(v => v).SelectMany(v => v)) a.Op($"mov.f32 {f}, {Hex(0)}");
        int tilePitch = all * Layout.TileBytes;

        string[] LoadX(int g)
        {
            var v = a.Regs("b32", words);
            int n = Math.Min(words, 4);
            for (int i = 0; i < words; i += n) a.Op($"ld.global.v{n}.b32 {Set(v[i..(i + n)])}, [{source}+{g * 256 + i * 4}]");
            return v;
        }
        // Petits lots : la mémoire de la carte limite, tout est demandé d'avance. Grands lots : le calcul limite, les poids
        // suivants reprennent les registres au fur et à mesure qu'ils se libèrent.
        bool lazy = tokens * stack >= 64;
        void Deposit(string[] v, int g) { for (int i = 0; i < words; i += 2) a.Op($"st.shared.v2.b32 [{put}+{(twice ? g % 2 * tokens * 256 : 0) + i / 2 * tiles * 256}], {Set(v[i..(i + 2)])}"); }
        var nextX = groups > 1 ? LoadX(1) : [];
        var nextQ = Enumerable.Range(0, stack).Select(k => Load4(a, "b32", "global", w, k * tilePitch, 16)).ToArray();
        Deposit(LoadX(0), 0);
        // Entier → flottant sans conversion : l'accumulateur part de 1,5·2^23, |produit| < 2^22 (256·128·127).
        const double bias = 12582912;
        for (int g = 0; g < groups; g++)
        {
            var q = nextQ;
            a.Barrier();
            // Simple tampon : dépôt du groupe g entre deux barrières. Double : dépôt de g+1 pendant le calcul de g.
            if (!twice && g > 0) { Deposit(nextX, g); a.Barrier(); }
            if (twice && g + 1 < groups) Deposit(nextX, g + 1);
            if (twice ? g + 2 < groups : g > 0 && g + 1 < groups) nextX = LoadX(twice ? g + 2 : g + 1);
            nextQ = Enumerable.Range(0, stack).Select(_ => new string[16]).ToArray();
            if (g + 1 < groups && !lazy)
                for (int k = 0; k < stack; k++) nextQ[k] = Load4(a, "b32", "global", w, k * tilePitch + (g + 1) * Layout.TileBytes, 16);
            var dots = acc.Select(p => p.Select(_ => a.Regs("s32", 4)).ToArray()).ToArray();
            foreach (var d in dots.SelectMany(v => v).SelectMany(v => v)) a.Op($"mov.b32 {d}, {Hex(bias)}");
            for (int s = 0; s < 8; s++)
            {
                var frag = q.Select(v => new[]
                {
                    a.B("and.b32", a.B("shl.b32", v[2 * s], 4), mask), a.B("and.b32", v[2 * s], mask),
                    a.B("and.b32", a.B("shl.b32", v[2 * s + 1], 4), mask), a.B("and.b32", v[2 * s + 1], mask),
                }).ToArray();
                for (int t = 0; t < tiles; t++)
                {
                    var b = a.Regs("b32", 2);
                    a.Op($"ld.shared.v2.b32 {Set(b)}, [{get}+{((twice ? g % 2 * tokens : 0) + s * tiles + t) * 256}]");
                    for (int k = 0; k < stack; k++)
                        a.Op($"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {Set(dots[k][t])}, {Set(frag[k])}, {Set(b)}, {Set(dots[k][t])}");
                }
                if (lazy && g + 1 < groups && s % 2 == 1)
                {
                    for (int k = 0; k < stack; k++) Load4(a, "b32", "global", w, k * tilePitch + (g + 1) * Layout.TileBytes + s / 2 * 16, 4).CopyTo(nextQ[k], s / 2 * 4);
                }
            }
            var ratio = Enumerable.Range(0, tiles).Select(t =>
            {
                var v = a.Regs("f32", 2);
                a.Op($"ld.global.v2.f32 {Set(v)}, [{ratios}+{g * Layout.RatioBytes + t * 32}]");
                return v;
            }).ToArray();
            for (int k = 0; k < stack; k++)
            {
                var s = Scale(a, sc, k * all * Layout.TileScaleBytes + g * Layout.TileScaleBytes);
                for (int t = 0; t < tiles; t++)
                    for (int j = 0; j < 4; j++)
                    {
                        string value = a.Reg("f32");
                        a.Op($"mov.b32 {value}, {dots[k][t][j]}");
                        a.Op($"sub.f32 {value}, {value}, {Hex(bias)}");
                        a.Op($"mul.f32 {value}, {value}, {ratio[t][j % 2]}");
                        a.Op($"fma.rn.f32 {acc[k][t][j]}, {value}, {s[j / 2]}, {acc[k][t][j]}");
                    }
            }
        }
        // Zéros, échelle du jeton, puis sortie [jeton][tranche][ligne] : le noyau suivant additionne les tranches.
        string scale = a.At(a.At(xs, slab, Layout.ScaleBytes), a.Mad(c, 2, token), 4);
        for (int k = 0; k < stack; k++)
        {
            var z = Enumerable.Range(0, tiles).Select(_ => a.Regs("f32", 4)).ToArray();
            foreach (var i in z.SelectMany(v => v)) a.Op($"mov.f32 {i}, {Hex(0)}");
            Zeros(a, zero, sums, groups, z, k * slabs * Layout.TileZeroBytes);
            string row = a.Mad(slab, rows, a.Mad(a.U("add.u32", tile, k), 16, r));
            for (int t = 0; t < tiles; t++)
            {
                var v = a.Regs("f32", 2);
                a.Op($"ld.global.v2.f32 {Set(v)}, [{scale}+{t * 32}]");
                for (int j = 0; j < 4; j++) { a.Op($"sub.f32 {acc[k][t][j]}, {acc[k][t][j]}, {z[t][j]}"); a.Op($"mul.f32 {acc[k][t][j]}, {acc[k][t][j]}, {v[j % 2]}"); }
                for (int j = 0; j < 2; j++)
                {
                    string dst = a.At(y, a.Mad(a.U("add.u32", token, a.Mad(c, 2, 8 * t + j)), a.Mul(rows, slabs), row), 2);
                    a.Op($"st.global.b16 [{dst}], {a.H("cvt.rn.f16.f32", acc[k][t][j])}");
                    a.Op($"st.global.b16 [{dst}+16], {a.H("cvt.rn.f16.f32", acc[k][t][j + 2])}");
                }
            }
        }
        return a.Build();
    }
}
