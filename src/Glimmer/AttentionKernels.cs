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

    /// <summary>Format du cache d'une classe de couches. Un code q devient un FP16 exact (Bias + q) en plaçant ses bits dans
    /// la mantisse : deux instructions pour deux valeurs ; échelle et décalage sont appliqués aux résultats des mma.</summary>
    readonly record struct Cache(bool Local)
    {
        public int Bits => Local ? Layout.LocalBits : Layout.GlobalBits;
        public int Positions => Local ? Layout.LocalPage : Layout.GlobalPage;
        public int Fragments => 16 / Bits; // paires FP16 par mot
        public int Bias => Bits == 4 ? 16 : 256;
        int Shift => Bits == 4 ? 6 : 2; // position du bit de poids 1 dans la mantisse FP16 de Bias
        public int KeyBytes => 16 * Bits; // par position
        public int Values => Positions * KeyBytes;
        public int KeyScales => 2 * Values;
        public int ValueScales => KeyScales + Positions * 16;
        public string Expand(Asm a, string word, int index)
        {
            int shift = Shift - index * Bits;
            string v = shift == 0 ? word : a.B(shift > 0 ? "shl.b32" : "shr.b32", word, Math.Abs(shift));
            uint mask = (uint)((1 << Bits) - 1) << Shift, one = BitConverter.HalfToUInt16Bits((Half)Bias);
            return a.B("or.b32", a.B("and.b32", v, $"0x{mask | mask << 16:X8}"), $"0x{one | one << 16:X8}");
        }
    }

    /// <summary>Adresse de la page d'une tête : base de la couche + table[page]·unité + tête.</summary>
    static string Page(Asm a, Cache cache, string pages, string table, string page, string head)
    {
        string index = a.Reg("u32");
        a.Op($"ld.global.u32 {index}, [{a.At(table, page, 4)}]");
        return a.L("add.u64", a.At(pages, index, Layout.UnitBytes), a.L("mul.wide.u32", head, Layout.HeadBytes(cache.Bits, cache.Positions)));
    }

    // ---- Brouillon DFlash : cinq couches, huit têtes KV, anneau de positions par emplacement ------------------------
    public const int DraftLayers = 5, DraftHeads = 8, DraftPages = 33;
    public static readonly int DraftLayerBytes = DraftHeads * Layout.HeadBytes(Layout.LocalBits, Layout.LocalPage), DraftSlotBytes = DraftPages * DraftLayers * DraftLayerBytes;

    static string DraftPage(Asm a, string layer, string slot, string page, string head) =>
        a.L("add.u64", a.L("mad.wide.u32", a.Mad(slot, DraftPages, a.U("rem.u32", page, DraftPages)), DraftLayers * DraftLayerBytes, layer), a.L("mul.wide.u32", head, Layout.HeadBytes(Layout.LocalBits, Layout.LocalPage)));

    /// <summary>Écrit K et V dans le cache du brouillon. Un bloc par (jeton, couche·8 + tête). Paramètres : y, poids de la norme K
    /// [couche][128], cache (première couche), lignes (emplacement ou -1, position), angles, pas de y, ligne du premier K,
    /// colonnes (couches × 8). Lignes d'une couche : 8 têtes K puis 8 têtes V.</summary>
    public static KernelSource DraftStore()
    {
        var a = new Asm("draft_store", 64);
        string y = a.Ptr(), kw = a.Ptr(), pages = a.Ptr(), rows = a.Ptr(), angles = a.Ptr(), stride = a.Int(), firstRow = a.Int(), columns = a.Int();
        string tid = a.Tid(), lane = a.And(tid, 31), warp = a.Shr(tid, 5), block = a.Block(), t = a.U("div.u32", block, columns), column = a.U("rem.u32", block, columns);
        string layer = a.Shr(column, 3), head = a.And(column, 7), slot = a.Reg("u32"), pos = a.Reg("u32"), stop = a.Label();
        a.Op($"ld.global.v2.u32 {{{slot}, {pos}}}, [{a.At(rows, t, 8)}]");
        a.Branch(stop, a.P("setp.eq.u32", slot, "0xffffffff"));
        string rowK = a.U("add.u32", firstRow, a.Mad(layer, 2 * DraftHeads * Dim, a.Mul(head, Dim)));
        string page = DraftPage(a, a.At(pages, layer, DraftLayerBytes), slot, a.Shr(pos, 6), head);
        StoreKeyValue(a, new(true), a.At(y, a.Mul(t, stride), 2), rowK, a.U("add.u32", rowK, DraftHeads * Dim), a.At(kw, layer, Dim * 4), a.At(angles, pos, Dim * 4), page, pos, lane, warp);
        a.Mark(stop);
        return a.Build();
    }

    /// <summary>Norme et RoPE des Q du brouillon, rangés pour Attend(draft). Un bloc par (jeton, tête KV), quatre têtes Q.
    /// Paramètres : y, poids de la norme Q, q, lignes, angles, pas de y.</summary>
    public static KernelSource DraftQuery()
    {
        var a = new Asm("draft_query", 128);
        string y = a.Ptr(), qw = a.Ptr(), q = a.Ptr(), rows = a.Ptr(), angles = a.Ptr(), stride = a.Int();
        string tid = a.Tid(), lane = a.And(tid, 31), warp = a.Shr(tid, 5), block = a.Block(), t = a.Shr(block, 3), head = a.And(block, 7), pos = a.Reg("u32");
        a.Op($"ld.global.u32 {pos}, [{a.At(rows, t, 8)}+4]");
        string d = a.Mul(lane, 4);
        var v = StateKernels.Halves(a, a.At(a.At(y, a.Mul(t, stride), 2), a.Mad(a.Mad(head, 4, warp), Dim, d), 2), 0);
        string sum = a.F("mov.f32", Hex(0));
        foreach (var f in v) a.Op($"fma.rn.f32 {sum}, {f}, {f}, {sum}");
        a.Reduce("add.f32", sum);
        string inverse = a.F("rsqrt.approx.f32", a.F("fma.rn.f32", sum, Hex(1.0 / Dim), Hex(1e-5)));
        var w = a.Regs("f32", 4); var turn = a.Regs("f32", 4);
        a.Op($"ld.global.v4.f32 {Set(w)}, [{a.At(qw, d, 4)}]"); a.Op($"ld.global.v4.f32 {Set(turn)}, [{a.At(a.At(angles, pos, Dim * 4), d, 4)}]");
        q = a.At(q, a.Mad(a.Shr(t, 2), 8, head), QueryBytes);
        string row = a.Mad(a.And(t, 3), 4, warp);
        for (int i = 0; i < 2; i++)
        {
            string re = a.F("mul.f32", a.F("mul.f32", v[2 * i], inverse), w[2 * i]), im = a.F("mul.f32", a.F("mul.f32", v[2 * i + 1], inverse), w[2 * i + 1]);
            string x = a.F("fma.rn.f32", a.F("neg.f32", im), turn[2 * i + 1], a.F("mul.f32", re, turn[2 * i])), z = a.F("fma.rn.f32", im, turn[2 * i], a.F("mul.f32", re, turn[2 * i + 1]));
            string dim = a.U("add.u32", d, 2 * i), kk = a.And(dim, 15);
            string word = a.Mad(a.Mad(a.And(row, 7), 4, a.And(a.Shr(kk, 1), 3)), 32, a.Mad(a.Shr(dim, 4), 4, a.U("add.u32", a.Shr(row, 3), a.Mul(a.Shr(kk, 3), 2))));
            a.Op($"st.global.b32 [{a.At(q, word, 4)}], {Pack(a, x, z)}");
        }
        return a.Build();
    }

    /// <summary>Quantifie les valeurs v d'une voie avec le groupe de 32 formé par ses voisines, écrit (s, o) et rend les codes.</summary>
    static string[] Encode(Asm a, Cache cache, string[] v, int[] neighbours, string first, string scales)
    {
        string low = a.F("mov.f32", v[0]), high = a.F("mov.f32", v[0]);
        foreach (var f in v.Skip(1)) { a.Op($"min.f32 {low}, {low}, {f}"); a.Op($"max.f32 {high}, {high}, {f}"); }
        a.Reduce("min.f32", low, neighbours); a.Reduce("max.f32", high, neighbours);
        int top = (1 << cache.Bits) - 1;
        string span = a.F("mul.f32", a.F("sub.f32", high, low), Hex(1.0 / top)), hs = a.H("cvt.rn.f16.f32", a.F("max.f32", span, Hex(Math.Pow(2, -24))));
        string scale = a.F("cvt.f32.f16", hs), inverse = a.F("rcp.approx.f32", scale), ho = a.H("cvt.rn.f16.f32", a.F("mul.f32", low, inverse)), offset = a.F("cvt.f32.f16", ho);
        a.If(first, () => a.Op($"st.global.v2.b16 [{scales}], {{{hs}, {ho}}}"));
        return v.Select(f =>
        {
            string q = a.Reg("s32");
            a.Op($"cvt.rni.s32.f32 {q}, {a.F("sub.f32", a.F("mul.f32", f, inverse), offset)}");
            a.Op($"max.s32 {q}, {q}, 0"); a.Op($"min.s32 {q}, {q}, {top}");
            return q;
        }).ToArray();
    }

    /// <summary>Normes Q/K, RoPE (couches locales) et écriture de K et V dans le cache. Un bloc par (jeton, tête KV).
    /// Paramètres : y, qw, kw, q (sortie), pages de la couche, table des pages (par emplacement), pas de table (u32),
    /// lignes (emplacement, position), table cos/sin.</summary>
    public static KernelSource Project(bool rope)
    {
        var cache = new Cache(rope);
        var a = new Asm(rope ? "project_local" : "project_global", 256);
        string y = a.Ptr(), qw = a.Ptr(), kw = a.Ptr(), q = a.Ptr(), pages = a.Ptr(), table = a.Ptr(), tableStride = a.Int(), rows = a.Ptr(), angles = a.Ptr();
        string tid = a.Tid(), lane = a.And(tid, 31), warp = a.Shr(tid, 5), block = a.Block();
        string t = a.Shr(block, 1), head = a.And(block, 1), slot = a.Reg("u32"), pos = a.Reg("u32");
        a.Op($"ld.global.v2.u32 {{{slot}, {pos}}}, [{a.At(rows, t, 8)}]");
        table = a.At(table, a.Mul(slot, tableStride), 4);
        y = a.At(y, t, Rows * 2);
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
            return StateKernels.Halves(a, a.At(y, a.U("add.u32", row, d), 2), 0);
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
        string page = Page(a, cache, pages, table, a.U("div.u32", pos, cache.Positions), head);
        StoreKeyValue(a, cache, y, a.Mad(head, Dim, RowK), a.Mad(head, Dim, RowV), kw, rope ? a.At(angles, pos, Dim * 4) : null, page, pos, lane, warp);
        return a.Build();
    }

    /// <summary>Le warp 0 normalise, tourne (angle : cos/sin de la position), quantifie et écrit K ; le warp 1 écrit V.</summary>
    static void StoreKeyValue(Asm a, Cache cache, string y, string rowK, string rowV, string kw, string? turnAt, string page, string pos, string lane, string warp)
    {
        bool rope = turnAt != null;
        string local = a.And(pos, cache.Positions - 1);
        string end = a.Label(), notK = a.Label();
        a.Branch(notK, a.P("setp.ne.u32", warp, 0));
        a.Branch(end, a.P("setp.ge.u32", lane, 16));
        {
            // Voie = groupe·4 + c : huit dimensions 32·groupe + 8·i + 2·c + {0, 1}, qui remplissent des mots entiers.
            string c = a.And(lane, 3), group = a.Shr(lane, 2), start = a.Mad(group, 32, a.Mul(c, 2)), from = a.U("add.u32", rowK, start);
            var v = new string[8]; var w = a.Regs("f32", 8); string sum = a.F("mov.f32", Hex(0));
            string at = a.At(y, from, 2), weights = a.At(kw, start, 4), angle = rope ? a.At(turnAt!, start, 4) : "";
            var turn = a.Regs("f32", 8);
            for (int i = 0; i < 4; i++)
            {
                var h = a.Regs("b16", 2);
                a.Op($"ld.global.v2.b16 {Set(h)}, [{at}+{i * 16}]"); a.Op($"ld.global.v2.f32 {Set(w[(2 * i)..(2 * i + 2)])}, [{weights}+{i * 32}]");
                if (rope) a.Op($"ld.global.v2.f32 {Set(turn[(2 * i)..(2 * i + 2)])}, [{angle}+{i * 32}]");
                for (int j = 0; j < 2; j++) { v[2 * i + j] = a.F("cvt.f32.f16", h[j]); a.Op($"fma.rn.f32 {sum}, {v[2 * i + j]}, {v[2 * i + j]}, {sum}"); }
            }
            // Somme sur les 16 premières voies seulement (les autres ont quitté le bloc).
            foreach (int x in new[] { 8, 4, 2, 1 }) { string o = a.B("mov.b32", 0); a.Op($"shfl.sync.bfly.b32 {o}, {sum}, {x}, 31, 0x0000ffff"); a.Op($"add.f32 {sum}, {sum}, {o}"); }
            string inverse = a.F("rsqrt.approx.f32", a.F("fma.rn.f32", sum, Hex(1.0 / Dim), Hex(1e-5)));
            for (int i = 0; i < 4; i++)
            {
                string re = a.F("mul.f32", a.F("mul.f32", v[2 * i], inverse), w[2 * i]), im = a.F("mul.f32", a.F("mul.f32", v[2 * i + 1], inverse), w[2 * i + 1]);
                if (rope)
                {
                    v[2 * i] = a.F("fma.rn.f32", a.F("neg.f32", im), turn[2 * i + 1], a.F("mul.f32", re, turn[2 * i]));
                    v[2 * i + 1] = a.F("fma.rn.f32", im, turn[2 * i], a.F("mul.f32", re, turn[2 * i + 1]));
                }
                else { v[2 * i] = re; v[2 * i + 1] = im; }
            }
            a.Lanes = 0x0000ffff;
            var codes = Encode(a, cache, v, [2, 1], a.P("setp.eq.u32", c, 0), a.At(page, a.Mad(local, 4, group), 4) + $"+{cache.KeyScales}");
            a.Lanes = 0xffffffff;
            // Paire i du groupe g = fragment 4·g + i ; mot = fragment / Fragments.
            string words = a.At(a.At(page, local, cache.KeyBytes), a.Mad(c, 16 / cache.Fragments, a.Mul(group, 4 / cache.Fragments)), 4);
            for (int m = 0; m < 4 / cache.Fragments; m++)
            {
                string word = a.U("mov.u32", 0);
                for (int i = 0; i < cache.Fragments; i++)
                    for (int j = 0; j < 2; j++) a.Op($"bfi.b32 {word}, {codes[2 * (m * cache.Fragments + i) + j]}, {word}, {i * cache.Bits + 16 * j}, {cache.Bits}");
                a.Op($"st.global.b32 [{words}+{m * 4}], {word}");
            }
        }
        a.Branch(end);
        a.Mark(notK);
        a.Branch(end, a.P("setp.ne.u32", warp, 1));
        {
            // Voie = groupe·8 + e : dimensions 32·groupe + 8·i + e. Chaque position remplit des demi-mots entiers.
            string e = a.And(lane, 7), group = a.Shr(lane, 3), at = a.At(y, a.U("add.u32", rowV, a.Mad(group, 32, e)), 2);
            var v = new string[4];
            for (int i = 0; i < 4; i++) { string h = a.Reg("b16"); a.Op($"ld.global.b16 {h}, [{at}+{i * 16}]"); v[i] = a.F("cvt.f32.f16", h); }
            var codes = Encode(a, cache, v, [4, 2, 1], a.P("setp.eq.u32", e, 0), a.At(page, a.Mad(local, 4, group), 4) + $"+{cache.ValueScales}");
            string basis = a.At(a.L("add.u64", page, cache.Values), a.Shr(local, 4), 16 * cache.KeyBytes);
            string voice = a.Mad(e, 4, a.And(a.Shr(pos, 1), 3)), half = a.And(a.Shr(pos, 3), 1), odd = a.And(pos, 1);
            int perHalf = 16 / cache.Fragments;
            for (int m = 0; m < 4 / cache.Fragments; m++)
            {
                string part = a.U("mov.u32", 0);
                for (int i = 0; i < cache.Fragments; i++) a.Op($"bfi.b32 {part}, {codes[m * cache.Fragments + i]}, {part}, {i * cache.Bits}, {cache.Bits}");
                string word = a.Mad(voice, 2 * perHalf, a.Mad(half, perHalf, a.Mad(group, 4 / cache.Fragments, m)));
                string bits = a.H("cvt.u16.u32", part);
                a.Op($"st.global.b16 [{a.At(basis, a.Mad(word, 2, odd), 2)}], {bits}");
            }
        }
        a.Mark(end);
    }

    /// <summary>Produit scalaire, softmax en ligne, combinaison des V, porte sigmoïde et quantification pour la projection O.
    /// Les huit warps se partagent les positions par tranches de 16 puis fusionnent leurs résultats partiels.
    /// Paramètres : q, pages de la couche, table, pas de table, lignes, y (porte), x, échelles, ratios, sommes, fenêtre (positions visibles).</summary>
    /// <remarks>Mode brouillon (draft) : les 16 lignes sont quatre jetons d'un même bloc × quatre têtes Q ; elles voient toutes
    /// les positions [début, fin). Paramètres : q, pages de la couche, plages (emplacement, début, fin, -), sortie FP16
    /// [jeton][32 têtes × 128].</remarks>
    /// <remarks>Mode réparti (split) : les positions d'un long contexte sont partagées entre `parts` blocs, réunis par Join.
    /// Paramètres : q, pages, table, pas de table, lignes, fenêtre, parts, résultats partiels.</remarks>
    public static KernelSource Attend(bool isLocal, bool draft = false, bool split = false)
    {
        var cache = new Cache(isLocal);
        var a = new Asm(draft ? "attend_draft" : split ? "attend_split" : isLocal ? "attend_local" : "attend_global", 256);
        string q = a.Ptr(), pages = a.Ptr(), table = "", tableStride = "", rows = "", y = "", x = "", xs = "", ratios = "", sums = "", window = "", output = "";
        string parts = "", part = "";
        if (draft) { rows = a.Ptr(); output = a.Ptr(); }
        else if (split) { table = a.Ptr(); tableStride = a.Int(); rows = a.Ptr(); window = a.Int(); parts = a.Int(); output = a.Ptr(); }
        else { table = a.Ptr(); tableStride = a.Int(); rows = a.Ptr(); y = a.Ptr(); x = a.Ptr(); xs = a.Ptr(); ratios = a.Ptr(); sums = a.Ptr(); window = a.Int(); }
        a.Shared("merge", 4 * 8192);
        string tid = a.Tid(), lane = a.And(tid, 31), warp = a.Shr(tid, 5), block = a.Block();
        if (split) { output = a.At(output, block, PartBytes); part = a.U("rem.u32", block, parts); block = a.U("div.u32", block, parts); }
        string c = a.And(lane, 3), r = a.Shr(lane, 2), t, head, slot = a.Reg("u32"), pos, end, low;
        if (draft)
        {
            t = a.Shr(block, 3); head = a.And(block, 7);
            low = a.Reg("u32"); end = a.Reg("u32");
            a.Op($"ld.global.v4.u32 {Set([slot, low, end, a.Reg("u32")])}, [{a.At(rows, t, 16)}]");
            pos = a.U("sub.u32", end, 1);
        }
        else
        {
            t = a.Shr(block, 1); head = a.And(block, 1); pos = a.Reg("u32");
            a.Op($"ld.global.v2.u32 {{{slot}, {pos}}}, [{a.At(rows, t, 8)}]");
            table = a.At(table, a.Mul(slot, tableStride), 4);
            end = a.U("add.u32", pos, 1); low = a.U("sub.u32", a.U("max.u32", end, window), window);
        }
        q = a.At(a.At(q, block, QueryBytes), lane, 128);
        var query = a.Regs("b32", 32);
        for (int i = 0; i < 32; i += 4) a.Op($"ld.global.v4.b32 {Set(query[i..(i + 4)])}, [{q}+{i * 4}]");
        var acc = Enumerable.Range(0, 16).Select(_ => a.Regs("f32", 4)).ToArray();
        foreach (var f in acc.SelectMany(v => v)) a.Op($"mov.f32 {f}, {Hex(0)}");
        const double none = -1e30;
        string[] max = [a.F("mov.f32", Hex(none)), a.F("mov.f32", Hex(none))], mass = [a.F("mov.f32", Hex(0)), a.F("mov.f32", Hex(0))];
        string scale = Hex(1.4426950408889634 / Math.Sqrt(Dim)); // scores en log2
        int perVoice = 4 * cache.Bits, stepsPerPage = cache.Positions / 16; // octets de K par (position, c)
        string kLane = a.Mad(r, cache.KeyBytes, a.Mul(c, perVoice)), vLane = a.Mad(lane, 2 * perVoice, cache.Values), scaleLane = a.Mul(c, 32);
        // Somme de Q par groupe de 32 dimensions, pour le décalage des K ; correction des V par groupe.
        var qsum = new[] { new string[4], new string[4] }; var fix = new[] { a.Regs("f32", 4), a.Regs("f32", 4) };
        for (int i = 0; i < 2; i++)
            for (int g = 0; g < 4; g++)
            {
                a.Op($"mov.f32 {fix[i][g]}, {Hex(0)}");
                qsum[i][g] = a.F("mov.f32", Hex(0));
                foreach (int f in new[] { 0, 2, 4, 6 })
                {
                    var h = a.Regs("b16", 2);
                    a.Op($"mov.b32 {Set(h)}, {query[g * 8 + f + i]}");
                    foreach (var v in h) a.Op($"add.f32 {qsum[i][g]}, {qsum[i][g]}, {a.F("cvt.f32.f16", v)}");
                }
                a.Reduce("add.f32", qsum[i][g], 2, 1);
            }

        string firstStep = a.U("add.u32", a.Shr(low, 4), warp);
        if (split) firstStep = a.Mad(part, 8, firstStep);
        a.Loop(firstStep, a.U("add.u32", a.Shr(pos, 4), 1), split ? a.Mul(parts, 8) : 8, step =>
        {
            string index = a.U("div.u32", step, stepsPerPage), page = draft ? DraftPage(a, pages, slot, index, head) : Page(a, cache, pages, table, index, head), inner = a.And(step, stepsPerPage - 1);
            string inside = a.At(page, inner, 16 * cache.KeyBytes), keys = a.At(inside, kLane, 1), values = a.At(inside, vLane, 1), scales = a.At(a.At(page, inner, 256), scaleLane, 1);
            int half = perVoice / 4; // mots par demi-tranche de huit positions
            var k = a.Regs("b32", 2 * half); var packed = a.Regs("b32", 2 * half);
            for (int h = 0; h < 2; h++)
                for (int i = 0; i < half; i += 4) a.Op($"ld.global.v4.b32 {Set(k[(h * half + i)..(h * half + i + 4)])}, [{keys}+{h * 8 * cache.KeyBytes + i * 4}]");
            for (int i = 0; i < 2 * half; i += 4) a.Op($"ld.global.v4.b32 {Set(packed[i..(i + 4)])}, [{values}+{i * 4}]");
            var s = new[] { a.Regs("f32", 4), a.Regs("f32", 4) };
            string first = a.Mad(step, 16, a.Mul(c, 2));
            // (échelle, décalage) par [moitié][position paire/impaire][groupe] ; nuls hors de la zone visible.
            var vs = new string[2, 2, 4]; var vo = new string[2, 2, 4];
            for (int h = 0; h < 2; h++)
            {
                foreach (var f in s[h]) a.Op($"mov.f32 {f}, {Hex(0)}");
                string[] masked = new string[2]; var ks = new string[2, 4]; var ko = new string[2, 4];
                for (int o = 0; o < 2; o++)
                {
                    string p = a.U("add.u32", first, h * 8 + o);
                    masked[o] = a.P("setp.lt.u32", p, low);
                    a.Op($"setp.ge.or.u32 {masked[o]}, {p}, {end}, {masked[o]}");
                    var pk = StateKernels.Halves(a, scales, cache.KeyScales + (h * 8 + o) * 16, 8); var pv = StateKernels.Halves(a, scales, cache.ValueScales + (h * 8 + o) * 16, 8);
                    for (int g = 0; g < 4; g++)
                    {
                        ks[o, g] = pk[2 * g]; ko[o, g] = a.F("sub.f32", pk[2 * g + 1], Hex(cache.Bias));
                        vs[h, o, g] = a.F("selp.f32", Hex(0), pv[2 * g], masked[o]); vo[h, o, g] = a.F("selp.f32", Hex(0), a.F("sub.f32", pv[2 * g + 1], Hex(cache.Bias)), masked[o]);
                    }
                }
                for (int g = 0; g < 4; g++)
                {
                    var part = a.Regs("f32", 4);
                    foreach (var f in part) a.Op($"mov.f32 {f}, {Hex(0)}");
                    for (int j = 2 * g; j < 2 * g + 2; j++)
                    {
                        string[] pair = Enumerable.Range(2 * j, 2).Select(f => cache.Expand(a, k[h * half + f / cache.Fragments], f % cache.Fragments)).ToArray();
                        a.Op($"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {Set(part)}, {Set(query[(j * 4)..(j * 4 + 4)])}, {Set(pair)}, {Set(part)}");
                    }
                    for (int i = 0; i < 4; i++) a.Op($"fma.rn.f32 {s[h][i]}, {a.F("fma.rn.f32", ko[i % 2, g], qsum[i / 2][g], part[i])}, {ks[i % 2, g]}, {s[h][i]}");
                }
                for (int o = 0; o < 2; o++)
                    foreach (int i in new[] { o, o + 2 })
                    {
                        a.Op($"mul.f32 {s[h][i]}, {s[h][i]}, {scale}");
                        a.Op($"selp.f32 {s[h][i]}, {Hex(2 * none)}, {s[h][i]}, {masked[o]}");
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
            for (int i = 0; i < 2; i++) foreach (var f in fix[i]) a.Op($"mul.f32 {f}, {f}, {decay[i]}");
            a.Mark(skip);
            for (int g = 0; g < 4; g++)
            {
                var pf = new string[4];
                for (int h = 0; h < 2; h++)
                    for (int i = 0; i < 2; i++)
                    {
                        string p0 = a.F("mul.f32", probability[h][2 * i], vs[h, 0, g]), p1 = a.F("mul.f32", probability[h][2 * i + 1], vs[h, 1, g]);
                        a.Op($"fma.rn.f32 {fix[i][g]}, {p0}, {vo[h, 0, g]}, {fix[i][g]}"); a.Op($"fma.rn.f32 {fix[i][g]}, {p1}, {vo[h, 1, g]}, {fix[i][g]}");
                        pf[2 * h + i] = Pack(a, p0, p1);
                    }
                for (int j = 4 * g; j < 4 * g + 4; j++)
                {
                    string[] pair = Enumerable.Range(0, 2).Select(h => cache.Expand(a, packed[h * half + j / cache.Fragments], j % cache.Fragments)).ToArray();
                    a.Op($"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {Set(acc[j])}, {Set(pf)}, {Set(pair)}, {Set(acc[j])}");
                }
            }
        });

        for (int i = 0; i < 2; i++)
            for (int g = 0; g < 4; g++)
            {
                a.Reduce("add.f32", fix[i][g], 2, 1);
                for (int j = 4 * g; j < 4 * g + 4; j++) for (int o = 0; o < 2; o++) a.Op($"add.f32 {acc[j][2 * i + o]}, {acc[j][2 * i + o]}, {fix[i][g]}");
            }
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
            a.Op($"max.f32 {total[k]}, {total[k]}, {Hex(1e-30)}"); // aucune position visible : résultat nul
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
        if (draft)
        {
            string stop = a.Label();
            a.Branch(stop, a.P("setp.ne.u32", warp, 0));
            // Ligne r = jeton·4 + tête du groupe ; r et r+8 : jetons r/4 et r/4 + 2.
            string token = a.Mad(t, 4, a.Shr(r, 2)), into = a.Mad(a.Mad(head, 4, a.And(r, 3)), Dim, a.Mul(c, 2)), target = a.At(output, a.Mad(token, 32 * Dim, into), 2);
            for (int j = 0; j < 16; j++)
                for (int i = 0; i < 2; i++) a.Op($"st.global.b32 [{target}+{i * 2 * 32 * Dim * 2 + j * 16}], {Pack(a, acc[j][2 * i], acc[j][2 * i + 1])}");
            a.Mark(stop);
            return a.Build();
        }
        if (split)
        {
            string stop = a.Label();
            a.Branch(stop, a.P("setp.ne.u32", warp, 0));
            string target = a.At(output, a.Mad(r, Dim, a.Mul(c, 2)), 4), summary = a.At(output, r, 4);
            for (int i = 0; i < 2; i++)
            {
                for (int j = 0; j < 16; j++) a.Op($"st.global.v2.f32 [{target}+{i * 8 * Dim * 4 + j * 32}], {{{acc[j][2 * i]}, {acc[j][2 * i + 1]}}}");
                a.Op($"st.global.f32 [{summary}+{8192 + i * 32}], {top[i]}"); a.Op($"st.global.f32 [{summary}+{8256 + i * 32}], {total[i]}");
            }
            a.Mark(stop);
            return a.Build();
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
        string from = a.U("add.u32", buffer, a.Mul(firstColumn, 4));
        var z = a.Regs("f32", 8);
        for (int i = 0; i < 2; i++) a.Op($"ld.shared.v4.f32 {Set(z[(i * 4)..(i * 4 + 4)])}, [{from}+{i * 64}]");
        Gate(a, z, firstColumn, tid, lane, warp, t, head, y, x, xs, ratios, sums, "merge");
        return a.Build();
    }

    /// <summary>Porte sigmoïde puis quantification : une tranche de la projection O par tête KV, un groupe (deux têtes Q) par warp.</summary>
    static void Gate(Asm a, string[] z, string firstColumn, string tid, string lane, string warp, string t, string head, string y, string x, string xs, string ratios, string sums, string symbol)
    {
        string gate = a.At(a.At(y, t, Rows * 2), a.U("add.u32", a.Mad(head, 2048, RowGate), firstColumn), 2);
        string[] g8 = [.. StateKernels.Halves(a, gate, 0), .. StateKernels.Halves(a, gate, 32)];
        for (int i = 0; i < 8; i++) a.Op($"mul.f32 {z[i]}, {z[i]}, {StateKernels.Sigmoid(a, g8[i])}");
        string peak = StateKernels.Peak(a), group = a.Mad(head, 8, warp);
        StateKernels.Peak(a, peak, z);
        StateKernels.BlockReduce(a, "max.f32", lane, warp, peak, symbol);
        StateKernels.Scale(a, tid, peak, null, a.At(xs, head, Layout.ScaleBytes), t);
        StateKernels.Quantize(a, lane, z, peak, a.At(a.At(x, t, 4096), group, 256), a.At(ratios, group, Layout.RatioBytes), a.At(sums, head, Layout.SumBytes), t, warp);
    }

    /// <summary>Résultat partiel d'un bloc : 16 têtes × 128 valeurs FP32, puis maximum et masse de chaque tête.</summary>
    public const int PartBytes = 8192 + 128;

    /// <summary>Réunit les résultats partiels d'une attention répartie. Un bloc par (jeton, tête KV).
    /// Paramètres : résultats partiels, parts, y (porte), x, échelles, ratios, sommes.</summary>
    public static KernelSource Join()
    {
        var a = new Asm("attend_join", 256);
        string from = a.Ptr(), parts = a.Int(), y = a.Ptr(), x = a.Ptr(), xs = a.Ptr(), ratios = a.Ptr(), sums = a.Ptr();
        a.Shared("partial", 32);
        string tid = a.Tid(), lane = a.And(tid, 31), warp = a.Shr(tid, 5), block = a.Block(), t = a.Shr(block, 1), head = a.And(block, 1);
        from = a.At(from, a.Mul(block, parts), PartBytes);
        string column = a.Mad(warp, 256, a.Mad(a.And(lane, 7), 32, a.Mul(a.Shr(lane, 3), 4))), query = a.Shr(column, 7);
        string max = a.F("mov.f32", Hex(-2e30)), mass = a.F("mov.f32", Hex(0));
        string[] Summary(string p) { var v = a.Regs("f32", 2); string s = a.At(a.At(from, p, PartBytes), query, 4); a.Op($"ld.global.f32 {v[0]}, [{s}+8192]"); a.Op($"ld.global.f32 {v[1]}, [{s}+8256]"); return v; }
        a.Loop("0", parts, 1, p => a.Op($"max.f32 {max}, {max}, {Summary(p)[0]}"));
        var z = a.Regs("f32", 8);
        foreach (var f in z) a.Op($"mov.f32 {f}, {Hex(0)}");
        a.Loop("0", parts, 1, p =>
        {
            var v = Summary(p); string w = a.F("mul.f32", v[1], a.F("ex2.approx.f32", a.F("sub.f32", v[0], max))), s = a.At(a.At(from, p, PartBytes), column, 4);
            a.Op($"add.f32 {mass}, {mass}, {w}");
            var o = a.Regs("f32", 8);
            a.Op($"ld.global.v4.f32 {Set(o[..4])}, [{s}]"); a.Op($"ld.global.v4.f32 {Set(o[4..])}, [{s}+64]");
            for (int i = 0; i < 8; i++) a.Op($"fma.rn.f32 {z[i]}, {o[i]}, {w}, {z[i]}");
        });
        string inverse = a.F("rcp.approx.f32", mass);
        foreach (var f in z) a.Op($"mul.f32 {f}, {f}, {inverse}");
        Gate(a, z, column, tid, lane, warp, t, head, y, x, xs, ratios, sums, "partial");
        return a.Build();
    }
}
