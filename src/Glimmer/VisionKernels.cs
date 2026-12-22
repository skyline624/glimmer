using static Glimmer.Asm;

namespace Glimmer;

/// <summary>Noyaux de l'encodeur d'image. Activations en FP16 [patch][colonnes], résidu en FP32, produits par mma.m16n8k16.
/// Poids : tuiles de 128 lignes, tranches de 64 colonnes. Dans une tranche, 256 fils : le fil t lit 32 colonnes
/// (moitié t%2) de la ligne t/2 ; les données de tous les fils, puis leurs en-têtes FP16 (échelle, décalage).</summary>
public static class VisionKernels
{
    public const int Width = 1536, Heads = 16, HeadWidth = Width / Heads, Tile = 128, Chunk = 64;
    public enum Epilogue { Write, Rotate, Gelu, Add }

    /// <summary>Octets de poids par fil (32 colonnes), puis par tranche avec les en-têtes.</summary>
    public static int DataBytes(GgufType type) => type switch { GgufType.Q4_1 => 16, GgufType.Q8_0 => 32, _ => 64 };
    public static int ChunkBytes(GgufType type) => 256 * DataBytes(type) + (type == GgufType.F16 ? 0 : 1024);

    // Mémoire partagée dans l'ordre exact des fragments de mma.m16n8k16. A : 128 mots par (tuile de 16 lignes, pas de 16
    // colonnes), 4 par voie. B : 64 mots par (tuile de 8, pas de 16), 2 par voie. Un mot porte deux valeurs FP16 voisines.
    static string ASlot(Asm a, string row, int steps, string first) => // row : ligne ; first : premier pas de 16 colonnes
        a.Mul(a.U("add.u32", a.Mad(a.Mad(a.Shr(row, 4), steps, first), 128, a.Mul(a.And(row, 7), 16)), a.And(a.Shr(row, 3), 1)), 4);
    static int AWord(int i) => (i / 8 * 128 + i % 4 * 4 + i % 8 / 4 * 2) * 4;
    static string BSlot(Asm a, string row, int steps, string first) =>
        a.Mul(a.Mad(a.Mad(a.Shr(row, 3), steps, first), 64, a.Mul(a.And(row, 7), 8)), 4);
    static int BWord(int i) => (i / 8 * 64 + i % 4 * 2 + i % 8 / 4) * 4;

    static string[] Words(Asm a, string space, string address, int count, int offset = 0)
    {
        var r = a.Regs("b32", count);
        for (int i = 0; i < count; i += 4) a.Op($"ld.{space}.v4.b32 {Set(r[i..(i + 4)])}, [{address}+{offset + 4 * i}]");
        return r;
    }
    static string Pair(Asm a, string low, string high)
    {
        string r = a.Reg("b32");
        a.Op($"mov.b32 {r}, {{{a.H("cvt.rn.f16.f32", low)}, {a.H("cvt.rn.f16.f32", high)}}}");
        return r;
    }
    static void Mma(Asm a, string[] c, string[] left, string[] right) =>
        a.Op($"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {Set(c)}, {Set(left)}, {Set(right)}, {Set(c)}");

    /// <summary>GELU exacte : x·(1 + erf(x/√2))/2, erf selon Abramowitz et Stegun 7.1.26 (erreur 1,5e-7).</summary>
    static string Gelu(Asm a, string x)
    {
        string z = a.F("mul.f32", a.F("abs.f32", x), Hex(Math.Sqrt(0.5)));
        string t = a.F("rcp.approx.f32", a.F("fma.rn.f32", z, Hex(0.3275911), Hex(1)));
        string p = a.F("mov.f32", Hex(1.061405429));
        foreach (double c in new[] { -1.453152027, 1.421413741, -0.284496736, 0.254829592 }) p = a.F("fma.rn.f32", p, t, Hex(c));
        string tail = a.F("mul.f32", a.F("mul.f32", p, t), a.F("ex2.approx.f32", a.F("mul.f32", a.F("mul.f32", z, z), Hex(-1.4426950408889634))));
        string half = a.F("mul.f32", tail, Hex(0.5)); // (1 − erf|z|)/2
        return a.F("mul.f32", x, a.F("selp.f32", half, a.F("sub.f32", Hex(1), half), a.P("setp.lt.f32", x, Hex(0))));
    }

    /// <summary>y = poids × x + biais. Un bloc par tuile de 128 patchs × 128 lignes.
    /// Paramètres : poids, x, y, biais, angles ([patch][paire] cos, sin), nombre de patchs.
    /// Write, Rotate (rotation des paires, pour Q et K), Gelu : y FP16 ; Add : y FP32 += résultat.</summary>
    public static KernelSource Product(GgufType type, int columns, int rows, Epilogue end)
    {
        const int weights = Tile * Chunk * 2; // octets de x en mémoire partagée, suivis des poids
        int data = DataBytes(type), chunk = ChunkBytes(type), chunks = columns / Chunk, size = end == Epilogue.Add ? 4 : 2;
        var a = new Asm($"vision_{type}_{columns}_{rows}_{end}", 256);
        string w = a.Ptr(), x = a.Ptr(), y = a.Ptr(), bias = a.Ptr(), angles = a.Ptr(), count = a.Int();
        a.Shared("tiles", 2 * weights);
        string shared = a.U("mov.u32", "tiles"), tid = a.Tid(), lane = a.And(tid, 31), warp = a.Shr(tid, 5), block = a.Block();
        string patches = a.U("div.u32", block, rows / Tile), lines = a.U("rem.u32", block, rows / Tile);
        string row = a.Shr(tid, 1), half = a.And(tid, 1), first = a.Mul(half, 2);
        x = a.At(a.At(a.At(x, patches, Tile * columns * 2), row, columns * 2), half, 64);
        w = a.At(w, lines, chunks * chunk);
        string mine = a.At(w, tid, data), header = a.At(w, tid, 4);
        string xSlot = a.U("add.u32", shared, ASlot(a, row, Chunk / 16, first)), wSlot = a.U("add.u32", shared, BSlot(a, row, Chunk / 16, first));
        string aFrom = a.U("add.u32", shared, a.Mad(a.And(warp, 3), 2 * 4 * 512, a.Mul(lane, 16))), bFrom = a.U("add.u32", shared, a.Mad(a.Shr(warp, 2), 8 * 4 * 256, a.Mul(lane, 8)));
        var sums = Enumerable.Range(0, 16).Select(_ => a.Regs("f32", 4)).ToArray();
        foreach (var s in sums) foreach (var r in s) a.Op($"mov.f32 {r}, {Hex(0)}");
        // La tranche suivante est demandée à la mémoire avant le calcul de la courante : son attente est masquée.
        string[] values = a.Regs("b32", 16), read = a.Regs("b32", data / 4), h = a.Regs("b16", 2);
        void Request(string? guard)
        {
            void All()
            {
                for (int i = 0; i < 16; i += 4) a.Op($"ld.global.v4.b32 {Set(values[i..(i + 4)])}, [{x}+{4 * i}]");
                for (int i = 0; i < read.Length; i += 4) a.Op($"ld.global.v4.b32 {Set(read[i..(i + 4)])}, [{mine}+{4 * i}]");
                if (type != GgufType.F16) a.Op($"ld.global.v2.b16 {Set(h)}, [{header}+{256 * data}]");
            }
            if (guard == null) All(); else a.If(guard, All);
        }
        Request(null);
        a.Loop("0", chunks, 1, index =>
        {
            string[] word = read;
            if (type != GgufType.F16)
            {
                string scale = a.F("cvt.f32.f16", h[0]), offset = a.F("cvt.f32.f16", h[1]);
                word = Enumerable.Range(0, 16).Select(i =>
                {
                    string One(int k)
                    {
                        string n = a.Reg("s32");
                        if (type == GgufType.Q4_1) a.Op($"bfe.u32 {n}, {read[k / 8]}, {k % 8 * 4}, 4"); else a.Op($"bfe.s32 {n}, {read[k / 4]}, {k % 4 * 8}, 8");
                        return a.F("fma.rn.f32", a.F("cvt.rn.f32.s32", n), scale, offset);
                    }
                    return Pair(a, One(2 * i), One(2 * i + 1));
                }).ToArray();
            }
            for (int i = 0; i < 16; i++) { a.Op($"st.shared.b32 [{xSlot}+{AWord(i)}], {values[i]}"); a.Op($"st.shared.b32 [{wSlot}+{weights + BWord(i)}], {word[i]}"); }
            a.Op($"add.u64 {x}, {x}, {Chunk * 2}"); a.Op($"add.u64 {mine}, {mine}, {chunk}"); a.Op($"add.u64 {header}, {header}, {chunk}");
            a.Barrier();
            Request(a.P("setp.lt.u32", index, chunks - 1));
            for (int k = 0; k < Chunk / 16; k++)
            {
                var left = Enumerable.Range(0, 2).Select(i => Words(a, "shared", aFrom, 4, (i * 4 + k) * 512)).ToArray();
                for (int j = 0; j < 8; j++)
                {
                    var right = a.Regs("b32", 2);
                    a.Op($"ld.shared.v2.b32 {Set(right)}, [{bFrom}+{weights + (j * 4 + k) * 256}]");
                    for (int i = 0; i < 2; i++) Mma(a, sums[i * 8 + j], left[i], right);
                }
            }
            a.Barrier();
        });
        string line = a.Mad(lines, Tile, a.Mad(a.Shr(warp, 2), 64, a.Mul(a.And(lane, 3), 2)));
        bias = a.At(bias, line, 4);
        for (int i = 0; i < 2; i++)
            for (int half8 = 0; half8 < 2; half8++)
            {
                string patch = a.U("add.u32", a.Mad(patches, Tile, a.Mad(a.And(warp, 3), 32, a.Shr(lane, 2))), i * 16 + half8 * 8), skip = a.Label();
                a.Branch(skip, a.P("setp.ge.u32", patch, count));
                string to = a.At(a.At(y, patch, rows * size), line, size), turn = end == Epilogue.Rotate ? a.At(angles, patch, HeadWidth * 4) : "";
                for (int j = 0; j < 8; j++)
                {
                    var v = sums[i * 8 + j][(2 * half8)..(2 * half8 + 2)]; var b = a.Regs("f32", 2);
                    a.Op($"ld.global.v2.f32 {Set(b)}, [{bias}+{j * 32}]");
                    v = [a.F("add.f32", v[0], b[0]), a.F("add.f32", v[1], b[1])];
                    if (end == Epilogue.Gelu) v = [Gelu(a, v[0]), Gelu(a, v[1])];
                    if (end == Epilogue.Rotate)
                    {
                        var c = a.Regs("f32", 2);
                        a.Op($"ld.global.v2.f32 {Set(c)}, [{a.At(turn, a.U("rem.u32", a.Shr(a.U("add.u32", line, j * 8), 1), HeadWidth / 2), 8)}]");
                        v = [a.F("sub.f32", a.F("mul.f32", v[0], c[0]), a.F("mul.f32", v[1], c[1])), a.F("fma.rn.f32", v[0], c[1], a.F("mul.f32", v[1], c[0]))];
                    }
                    if (end == Epilogue.Add)
                    {
                        a.Op($"ld.global.v2.f32 {Set(b)}, [{to}+{j * 32}]");
                        a.Op($"st.global.v2.f32 [{to}+{j * 32}], {Set([a.F("add.f32", b[0], v[0]), a.F("add.f32", b[1], v[1])])}");
                    }
                    else a.Op($"st.global.b32 [{to}+{j * 16}], {Pair(a, v[0], v[1])}");
                }
                a.Mark(skip);
            }
        return a.Build() with { Registers = 128 };
    }

    /// <summary>Attention d'une tête pour au plus 128 patchs contre une plage de patchs. Bloc = tuile × 16 + tête.
    /// Paramètres : Q, K, V, sortie (FP16 [patch][largeur]), tuiles (u32 : première requête, nombre, première clé, nombre).
    /// Softmax au fil de l'eau : maximum et somme courants par requête.</summary>
    public static KernelSource Attention()
    {
        const int steps = HeadWidth / 16, keysAt = Tile * HeadWidth * 2, valuesAt = keysAt + Chunk * HeadWidth * 2;
        var a = new Asm("vision_attention", 256);
        string q = a.Ptr(), k = a.Ptr(), v = a.Ptr(), output = a.Ptr(), tiles = a.Ptr();
        a.Shared("tiles", valuesAt + Chunk * HeadWidth * 2);
        string shared = a.U("mov.u32", "tiles"), tid = a.Tid(), lane = a.And(tid, 31), warp = a.Shr(tid, 5), block = a.Block(), head = a.And(block, Heads - 1);
        var range = a.Regs("u32", 4);
        a.Op($"ld.global.v4.u32 {Set(range)}, [{a.At(tiles, a.Shr(block, 4), 16)}]");
        string Row(string p, string patch) => a.At(a.At(p, patch, Width * 2), head, HeadWidth * 2);
        q = Row(q, range[0]); k = Row(k, range[2]); v = Row(v, range[2]); output = Row(output, range[0]);

        string row = a.Shr(tid, 1), half = a.And(tid, 1);
        var words = Words(a, "global", a.At(a.At(q, row, Width * 2), half, HeadWidth), HeadWidth / 4);
        string slot = a.U("add.u32", shared, ASlot(a, row, steps, a.Mul(half, steps / 2)));
        for (int i = 0; i < words.Length; i++) a.Op($"st.shared.b32 [{slot}+{AWord(i)}], {words[i]}");

        // 192 fils chargent une tranche de 64 clés : 32 dimensions de K, puis 16 dimensions de V pour deux clés voisines.
        string loads = a.P("setp.ge.u32", tid, 192);
        string key = a.U("div.u32", tid, 3), third = a.U("rem.u32", tid, 3), kSlot = a.U("add.u32", shared, BSlot(a, key, steps, a.Mul(third, 2)));
        k = a.At(a.At(k, key, Width * 2), third, 64);
        string pair = a.Mul(a.U("div.u32", tid, 6), 2), sixth = a.U("rem.u32", tid, 6);
        string vSlot = a.U("add.u32", shared, a.Mul(a.Mad(a.Mad(sixth, 8, a.Shr(pair, 4)), 64, a.U("add.u32", a.And(pair, 6), a.And(a.Shr(pair, 3), 1))), 4));
        v = a.At(a.At(v, pair, Width * 2), sixth, 32);
        string mineQ = a.U("add.u32", shared, a.Mad(warp, steps * 512, a.Mul(lane, 16))), mineB = a.U("add.u32", shared, a.Mul(lane, 8));

        var o = Enumerable.Range(0, HeadWidth / 8).Select(_ => a.Regs("f32", 4)).ToArray();
        foreach (var t in o) foreach (var r in t) a.Op($"mov.f32 {r}, {Hex(0)}");
        string[] max = [a.F("mov.f32", Hex(-1e30)), a.F("mov.f32", Hex(-1e30))], sum = [a.F("mov.f32", Hex(0)), a.F("mov.f32", Hex(0))];
        a.Loop("0", range[3], Chunk, from =>
        {
            string idle = a.Label();
            a.Branch(idle, loads);
            var kw = Words(a, "global", k, 16);
            var v0 = Words(a, "global", v, 8); var v1 = Words(a, "global", v, 8, Width * 2);
            for (int i = 0; i < 16; i++) a.Op($"st.shared.b32 [{kSlot}+{keysAt + BWord(i)}], {kw[i]}");
            for (int i = 0; i < 16; i++)
            {
                string r = i % 2 == 0 ? a.B("bfi.b32", v1[i / 2], v0[i / 2], 16, 16) : a.B("bfi.b32", a.B("shr.u32", v0[i / 2], 16), v1[i / 2], 0, 16);
                a.Op($"st.shared.b32 [{vSlot}+{valuesAt + (i / 8 * 256 + i % 8 * 8) * 4}], {r}");
            }
            a.Op($"add.u64 {k}, {k}, {Chunk * Width * 2}"); a.Op($"add.u64 {v}, {v}, {Chunk * Width * 2}");
            a.Mark(idle);
            a.Barrier();
            var s = Enumerable.Range(0, 8).Select(_ => a.Regs("f32", 4)).ToArray();
            foreach (var t in s) foreach (var r in t) a.Op($"mov.f32 {r}, {Hex(0)}");
            for (int i = 0; i < steps; i++)
            {
                var left = Words(a, "shared", mineQ, 4, i * 512);
                for (int n = 0; n < 8; n++) { var right = a.Regs("b32", 2); a.Op($"ld.shared.v2.b32 {Set(right)}, [{mineB}+{keysAt + (n * steps + i) * 256}]"); Mma(a, s[n], left, right); }
            }
            foreach (var t in s) foreach (var r in t) a.Op($"mul.f32 {r}, {r}, {Hex(1.4426950408889634 / Math.Sqrt(HeadWidth))}");
            // Dernière tranche incomplète : les clés au-delà de la plage ne comptent pas.
            string full = a.Label(), left0 = a.U("sub.u32", range[3], from), column = a.Mul(a.And(lane, 3), 2);
            a.Branch(full, a.P("setp.ge.u32", left0, Chunk));
            for (int n = 0; n < 8; n++) for (int c = 0; c < 2; c++)
                a.If(a.P("setp.ge.u32", a.U("add.u32", column, n * 8 + c), left0), () => { a.Op($"mov.f32 {s[n][c]}, {Hex(-1e30)}"); a.Op($"mov.f32 {s[n][c + 2]}, {Hex(-1e30)}"); });
            a.Mark(full);
            for (int h = 0; h < 2; h++)
            {
                string old = a.F("mov.f32", max[h]);
                foreach (var t in s) for (int c = 0; c < 2; c++) a.Op($"max.f32 {max[h]}, {max[h]}, {t[2 * h + c]}");
                a.Reduce("max.f32", max[h], 2, 1);
                string keep = a.F("ex2.approx.f32", a.F("sub.f32", old, max[h]));
                a.Op($"mul.f32 {sum[h]}, {sum[h]}, {keep}");
                foreach (var t in o) for (int c = 0; c < 2; c++) a.Op($"mul.f32 {t[2 * h + c]}, {t[2 * h + c]}, {keep}");
                foreach (var t in s) for (int c = 0; c < 2; c++) { a.Op($"ex2.approx.f32 {t[2 * h + c]}, {a.F("sub.f32", t[2 * h + c], max[h])}"); a.Op($"add.f32 {sum[h]}, {sum[h]}, {t[2 * h + c]}"); }
            }
            for (int i = 0; i < Chunk / 16; i++)
            {
                string[] left = [Pair(a, s[2 * i][0], s[2 * i][1]), Pair(a, s[2 * i][2], s[2 * i][3]), Pair(a, s[2 * i + 1][0], s[2 * i + 1][1]), Pair(a, s[2 * i + 1][2], s[2 * i + 1][3])];
                for (int n = 0; n < o.Length; n++) { var right = a.Regs("b32", 2); a.Op($"ld.shared.v2.b32 {Set(right)}, [{mineB}+{valuesAt + (n * 4 + i) * 256}]"); Mma(a, o[n], left, right); }
            }
            a.Barrier();
        });
        for (int h = 0; h < 2; h++)
        {
            a.Reduce("add.f32", sum[h], 2, 1);
            string inverse = a.F("rcp.approx.f32", sum[h]), query = a.U("add.u32", a.Mad(warp, 16, a.Shr(lane, 2)), 8 * h);
            string to = a.At(a.At(output, query, Width * 2), a.And(lane, 3), 4), some = a.P("setp.lt.u32", query, range[1]);
            for (int n = 0; n < o.Length; n++)
            {
                string r = Pair(a, a.F("mul.f32", o[n][2 * h], inverse), a.F("mul.f32", o[n][2 * h + 1], inverse));
                a.If(some, () => a.Op($"st.global.b32 [{to}+{n * 16}], {r}"));
            }
        }
        return a.Build() with { Registers = 128 };
    }

    public enum Target { State, Input, Shuffle }

    /// <summary>Norme de couche d'un patch par bloc. Paramètres : h, gain, biais, sortie, places.
    /// State : récrit h ; Input : sortie FP16 ; Shuffle : le patch p va à la place o·4+s, soit sortie[o][colonne·4+s].</summary>
    public static KernelSource Norm(float eps, Target target)
    {
        var a = new Asm($"vision_norm_{target}", 256);
        string h = a.Ptr(), gain = a.Ptr(), bias = a.Ptr(), output = a.Ptr(), places = a.Ptr();
        a.Shared("partial", 32);
        string tid = a.Tid(), lane = a.And(tid, 31), warp = a.Shr(tid, 5), patch = a.Block();
        h = a.At(a.At(h, patch, Width * 4), tid, 4); gain = a.At(gain, tid, 4); bias = a.At(bias, tid, 4);
        string[] Read(string p) { var r = a.Regs("f32", Width / 256); for (int i = 0; i < r.Length; i++) a.Op($"ld.global.f32 {r[i]}, [{p}+{i * 1024}]"); return r; }
        string[] v = Read(h), g = Read(gain), b = Read(bias);
        string mean = a.F("mov.f32", Hex(0)), variance = a.F("mov.f32", Hex(0));
        foreach (var x in v) a.Op($"add.f32 {mean}, {mean}, {x}");
        StateKernels.BlockReduce(a, "add.f32", lane, warp, mean, "partial");
        a.Op($"mul.f32 {mean}, {mean}, {Hex(1.0 / Width)}");
        foreach (var x in v) { a.Op($"sub.f32 {x}, {x}, {mean}"); a.Op($"fma.rn.f32 {variance}, {x}, {x}, {variance}"); }
        StateKernels.BlockReduce(a, "add.f32", lane, warp, variance, "partial");
        string factor = a.F("rsqrt.approx.f32", a.F("fma.rn.f32", variance, Hex(1.0 / Width), Hex(eps)));
        if (target == Target.Input) output = a.At(a.At(output, patch, Width * 2), tid, 2);
        if (target == Target.Shuffle)
        {
            string place = a.Reg("u32");
            a.Op($"ld.global.u32 {place}, [{a.At(places, patch, 4)}]");
            output = a.At(a.At(a.At(output, a.Shr(place, 2), Width * 8), a.And(place, 3), 2), tid, 8);
        }
        for (int i = 0; i < v.Length; i++)
        {
            string r = a.F("fma.rn.f32", a.F("mul.f32", v[i], factor), g[i], b[i]);
            if (target == Target.State) a.Op($"st.global.f32 [{h}+{i * 1024}], {r}");
            else a.Op($"st.global.b16 [{output}+{i * (target == Target.Input ? 512 : 2048)}], {a.H("cvt.rn.f16.f32", r)}");
        }
        return a.Build();
    }

    /// <summary>h = plongement de position interpolé, un patch par bloc.
    /// Paramètres : table [position][largeur], voisins ([patch] : quatre positions u32 puis quatre poids f32), h.</summary>
    public static KernelSource Position()
    {
        var a = new Asm("vision_position", 256);
        string table = a.Ptr(), near = a.Ptr(), h = a.Ptr();
        string tid = a.Tid(), patch = a.Block();
        near = a.At(near, patch, 32); h = a.At(a.At(h, patch, Width * 4), tid, 4); table = a.At(table, tid, 4);
        var at = a.Regs("u32", 4); var weight = a.Regs("f32", 4);
        a.Op($"ld.global.v4.u32 {Set(at)}, [{near}]"); a.Op($"ld.global.v4.f32 {Set(weight)}, [{near}+16]");
        var from = at.Select(p => a.At(table, p, Width * 4)).ToArray();
        for (int i = 0; i < Width / 256; i++)
        {
            string sum = a.F("mov.f32", Hex(0));
            for (int n = 0; n < 4; n++) { string r = a.Reg("f32"); a.Op($"ld.global.f32 {r}, [{from[n]}+{i * 1024}]"); a.Op($"fma.rn.f32 {sum}, {r}, {weight[n]}, {sum}"); }
            a.Op($"st.global.f32 [{h}+{i * 1024}], {sum}");
        }
        return a.Build();
    }
}
