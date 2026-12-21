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

    public static int Slabs(int width) => width switch { 19968 => 3, 4096 => 2, _ => 1 };

    /// <summary>Position (octet) de la colonne k (0..255) dans un groupe d'activations ou une paire de lignes de poids.</summary>
    public static int Column(int k) => (k % 16 / 4) * 64 + (k / 32 * 2 + k % 32 / 16) * 4 + k % 4;
    /// <summary>Octet de m[ligne, groupe] dans une tuile-tranche.</summary>
    public static int Zero(int r, int g) => (r % 8 * 4 + g % 8 / 2) * 32 + (g / 16 * 4 + g % 16 / 8 * 2 + r / 8) * 4 + (g & 1) * 2;
    /// <summary>Octet de somme[jeton, groupe] dans une tranche.</summary>
    public static int Sum(int t, int g) => t / 8 * 512 + (t % 8 * 4 + g % 8 / 2) * 16 + (g / 16 * 2 + g % 16 / 8) * 4 + (g & 1) * 2;

    // Cache d'attention : pages de 64 positions, 64 Kio par couche (deux têtes KV, K puis V en FP16).
    public const int PagePositions = 64, PageHeadBytes = 32768, PageLayerBytes = 65536;
    /// <summary>Une unité couvre 64 positions de 13 couches : les 52 couches forment quatre classes (13 globales, 3×13 locales).</summary>
    public const int UnitLayers = 13, UnitBytes = UnitLayers * PageLayerBytes;
}
