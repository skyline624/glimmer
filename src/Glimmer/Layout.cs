namespace Glimmer;

/// <summary>Dispositions mémoire partagées par l'hôte et les noyaux.
/// Une matrice est découpée en tuiles de 16 lignes, et sa largeur en tranches (au plus 32 groupes de 256 colonnes).
/// valeur = s·16·q' − m, avec q' = q − 8 signé sur 4 bits, donc y = Σ s·(16·q'·x) − Σ m·Σx.
/// Poids : 2048 octets par (tuile, groupe), 64 par voie du warp, dans l'ordre des fragments A de mma.m16n8k32
/// (nibble bas = ligne r, nibble haut = ligne r+8).
/// s : FP16 [tuile][groupe][r mod 8][r/8]. m : FP16 [tuile][tranche], fragments A de mma.m16n8k16 (groupes = colonnes).
/// Activations : INT8, 256 octets par groupe dans l'ordre des fragments B ; échelle du groupe = échelle de la tranche ×
/// ratio ≤ 1 du groupe ; sommes par groupe (entières × ratio) en FP16, fragments B de mma.m16n8k16.</summary>
public static class Layout
{
    public const int Group = 256, Tile = 16, TileBytes = 2048, TileScaleBytes = 32, TileZeroBytes = 1024;
    /// <summary>Jetons maximum par passe.</summary>
    public const int MaxBatch = 512;
    /// <summary>Octets de sommes par tranche (MaxBatch jetons × 32 groupes FP16), et d'échelles par tranche.</summary>
    public const int SumBytes = MaxBatch * 64, ScaleBytes = MaxBatch * 4;
    /// <summary>Octets de ratios par groupe : FP32 [groupe][jeton].</summary>
    public const int RatioBytes = MaxBatch * 4;

    public static int Slabs(int width) => width switch { 33280 => 5, 19968 => 3, 4096 => 2, _ => 1 };

    /// <summary>Position (octet) de la colonne k (0..255) dans un groupe d'activations ou une paire de lignes de poids.</summary>
    public static int Column(int k) => (k % 16 / 4) * 64 + (k / 32 * 2 + k % 32 / 16) * 4 + k % 4;
    /// <summary>Octet de m[ligne, groupe] dans une tuile-tranche.</summary>
    public static int Zero(int r, int g) => (r % 8 * 4 + g % 8 / 2) * 32 + (g / 16 * 4 + g % 16 / 8 * 2 + r / 8) * 4 + (g & 1) * 2;
    /// <summary>Octet de somme[jeton, groupe] dans une tranche.</summary>
    public static int Sum(int t, int g) => t / 8 * 512 + (t % 8 * 4 + g % 8 / 2) * 16 + (g / 16 * 2 + g % 16 / 8) * 4 + (g & 1) * 2;

    // Cache d'attention quantifié par groupes de 32 dimensions (échelle s et décalage o FP16) : valeur = (q + o)·s.
    // Couches globales : 4 bits, comme dans l'entraînement de Muse. Couches locales : 8 bits.
    // Page d'une couche : deux têtes KV, chacune K, V, puis échelles de K et de V ([position][groupe](s, o)).
    public const int GlobalBits = 4, LocalBits = 8, GlobalPage = 128, LocalPage = 64;
    public static int HeadBytes(int bits, int positions) => positions * (2 * 16 * bits + 2 * 16);
    public static int LayerBytes(bool local) => 2 * (local ? HeadBytes(LocalBits, LocalPage) : HeadBytes(GlobalBits, GlobalPage));
    /// <summary>Une unité mémoire couvre une page de 13 couches : une classe globale et trois classes locales.</summary>
    public const int UnitLayers = 13;
    public static readonly int UnitBytes = UnitLayers * Math.Max(LayerBytes(true), LayerBytes(false));
}
