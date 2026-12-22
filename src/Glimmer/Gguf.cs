using System.IO.MemoryMappedFiles;
using System.Text;

namespace Glimmer;

public enum GgufType { F32 = 0, F16 = 1, Q4_1 = 3, Q8_0 = 8, Q4K = 12, BF16 = 30 }
public sealed record GgufTensor(string Name, long[] Shape, GgufType Type, long Offset)
{
    public int Columns => (int)Shape[0];
    public int Rows => Shape.Length > 1 ? (int)Shape[1] : 1;
}

/// <summary>Fichier GGUF v3 projeté en mémoire.</summary>
public sealed unsafe class Gguf : IDisposable
{
    readonly MemoryMappedFile map;
    readonly MemoryMappedViewAccessor view;
    readonly byte* data;
    readonly long length;
    public Dictionary<string, object> Metadata { get; } = [];
    public Dictionary<string, GgufTensor> Tensors { get; } = [];

    public Gguf(string path)
    {
        length = new FileInfo(path).Length;
        using (var r = new BinaryReader(new BufferedStream(File.OpenRead(path), 1 << 20), Encoding.UTF8))
        {
            if (r.ReadUInt32() != 0x46554747 || r.ReadUInt32() != 3) throw new InvalidDataException("GGUF v3 attendu.");
            long tensors = r.ReadInt64(), entries = r.ReadInt64();
            string Text() => Encoding.UTF8.GetString(r.ReadBytes(checked((int)r.ReadInt64())));
            object Value(uint type) => type switch
            {
                0 => r.ReadByte(), 1 => r.ReadSByte(), 2 => r.ReadUInt16(), 3 => r.ReadInt16(), 4 => r.ReadUInt32(), 5 => r.ReadInt32(),
                6 => r.ReadSingle(), 7 => r.ReadByte() != 0, 8 => Text(), 10 => r.ReadUInt64(), 11 => r.ReadInt64(), 12 => r.ReadDouble(),
                9 => Array(r.ReadUInt32(), r.ReadInt64()),
                _ => throw new InvalidDataException($"Type de métadonnée {type} inconnu."),
            };
            object Array(uint type, long n)
            {
                if (type == 8) { var s = new string[n]; for (long i = 0; i < n; i++) s[i] = Text(); return s; }
                var v = new object[n]; for (long i = 0; i < n; i++) v[i] = Value(type); return v;
            }
            for (long i = 0; i < entries; i++) { var key = Text(); Metadata[key] = Value(r.ReadUInt32()); }
            for (long i = 0; i < tensors; i++)
            {
                string name = Text();
                var shape = new long[r.ReadUInt32()];
                for (int d = 0; d < shape.Length; d++) shape[d] = r.ReadInt64();
                Tensors[name] = new(name, shape, (GgufType)r.ReadUInt32(), r.ReadInt64());
            }
            long start = (r.BaseStream.Position + 31) / 32 * 32;
            foreach (var t in Tensors.Values.ToArray()) Tensors[t.Name] = t with { Offset = start + t.Offset };
        }
        map = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        view = map.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref data);
    }

    public GgufTensor this[string name] => Tensors.TryGetValue(name, out var t) ? t : throw new KeyNotFoundException($"Tenseur absent : {name}");

    public byte* Pointer(GgufTensor t)
    {
        long n = 1; foreach (long d in t.Shape) n *= d;
        long bytes = t.Type switch { GgufType.F32 => n * 4, GgufType.F16 or GgufType.BF16 => n * 2, GgufType.Q4K => n / 256 * 144, GgufType.Q4_1 => n / 32 * 20, GgufType.Q8_0 => n / 32 * 34, _ => throw new NotSupportedException($"{t.Name} : type {t.Type}") };
        if (t.Offset < 0 || t.Offset + bytes > length) throw new InvalidDataException($"{t.Name} dépasse la fin du fichier.");
        return data + t.Offset;
    }

    public float[] Floats(string name)
    {
        var t = this[name];
        if (t.Type != GgufType.F32) throw new NotSupportedException($"{name} : FP32 attendu.");
        return new ReadOnlySpan<float>(Pointer(t), checked((int)t.Shape.Aggregate(1L, (a, b) => a * b))).ToArray();
    }

    public float Number(string key, float missing = float.NaN) => Metadata.TryGetValue(key, out var v) ? Convert.ToSingle(v) : float.IsNaN(missing) ? throw new KeyNotFoundException(key) : missing;

    public void Dispose() { view.SafeMemoryMappedViewHandle.ReleasePointer(); view.Dispose(); map.Dispose(); }
}

/// <summary>Bloc Q4_K du GGUF officiel : l'INT4 d'origine a une échelle et un zéro par groupe de 256,
/// donc les huit sous-échelles du bloc sont identiques. On le vérifie à la lecture.</summary>
public static unsafe class Q4K
{
    public const int Bytes = 144;

    public static (float Scale, float Min) Scales(byte* b)
    {
        int s = b[4] & 63, m = b[8] & 63;
        for (int j = 0; j < 4; j++)
        {
            int x = b[4 + j], y = b[8 + j], z = b[12 + j];
            if ((x & 63) != s || (y & 63) != m || ((z & 15) | (x >> 6 << 4)) != s || ((z >> 4) | (y >> 6 << 4)) != m)
                throw new InvalidDataException("Bloc Q4_K à sous-échelles différentes : seul l'INT4 à groupes de 256 est pris en charge.");
        }
        return ((float)*(Half*)b * s, (float)*(Half*)(b + 2) * m);
    }

    public static int Quant(byte* b, int k) => b[16 + k / 64 * 32 + k % 32] >> (k % 64 / 32 * 4) & 15;

    public static void Row(byte* source, Span<float> output)
    {
        for (int g = 0; g < output.Length / 256; g++, source += Bytes)
        {
            var (s, m) = Scales(source);
            for (int k = 0; k < 256; k++) output[g * 256 + k] = s * Quant(source, k) - m;
        }
    }
}
