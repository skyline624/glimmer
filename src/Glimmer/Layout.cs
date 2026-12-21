namespace Glimmer;

/// <summary>Dispositions mémoire partagées par l'hôte et les noyaux.
/// Poids : tuile de 16 lignes × groupe de 256 colonnes = 2048 octets, soit 64 octets par voie du warp, dans l'ordre exact
/// des fragments mma.m16n8k32 (nibble bas = ligne r, nibble haut = ligne r+8). Échelles : (s, m) FP16 par ligne et groupe,
/// valeur = s·q − m.
/// Activations INT8 : 256 octets par groupe, dans l'ordre des fragments B ; échelle et somme par groupe et par jeton.</summary>
public static class Layout
{
    public const int Group = 256, Tile = 16, TileBytes = 2048, TileScaleBytes = 64;
    /// <summary>Jetons maximum par passe ; pas des tables d'échelles d'activation.</summary>
    public const int MaxBatch = 512;

    /// <summary>Position (octet) de la colonne k (0..255) dans un groupe d'activations, ou dans le bloc de 256 octets
    /// d'une paire de lignes de poids.</summary>
    public static int Column(int k) => (k % 16 / 4) * 64 + (k / 32 * 2 + k % 32 / 16) * 4 + k % 4;

    // Cache d'attention : pages de 64 positions, 64 Kio par couche (deux têtes KV, K puis V en FP16).
    public const int PagePositions = 64, PageHeadBytes = 32768, PageLayerBytes = 65536;
    /// <summary>Une unité couvre 64 positions de 13 couches : les 52 couches forment quatre classes (13 globales, 3×13 locales).</summary>
    public const int UnitLayers = 13, UnitBytes = UnitLayers * PageLayerBytes;
    /// <summary>Octet de K[pos, d] dans la page d'une tête.</summary>
    public static int Key(int pos, int d) => pos % 64 * 256 + (d % 8 / 2) * 64 + (d / 16 * 2 + d % 16 / 8) * 4 + (d & 1) * 2;
    /// <summary>Octet de V[pos, d] dans la page d'une tête.</summary>
    public static int Value(int pos, int d) => 16384 + pos % 64 / 16 * 4096 + ((d % 8) * 4 + pos % 8 / 2) * 128 + (d / 8 * 2 + pos % 16 / 8) * 4 + (pos & 1) * 2;
}
