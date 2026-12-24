using System.IO.Compression;

namespace SilentCorridor;

// Pure C# copy of the game's Terrain elevation math (TheaterMap.cs) without WPF/UI dependencies.
internal static class Terrain
{
    public const int Tiles = 5;
    public const int TileSamples = 2000;
    public const int TileKm = 40;
    private static readonly object Sync = new();
    private static readonly Dictionary<(int Column, int Row), byte[]?> Elevations = new();

    private static byte[]? ElevationTile(int column, int row)
    {
        lock (Sync)
        {
            if (Elevations.TryGetValue((column, row), out var cached)) return cached;
        }
        byte[]? loaded = null;
        try
        {
            using var stream = File.OpenRead(GameFiles.Elevation(column, row));
            using var compressed = new GZipStream(stream, CompressionMode.Decompress);
            var buffer = new byte[TileSamples * TileSamples * 2];
            compressed.ReadExactly(buffer);
            loaded = buffer;
        }
        catch (Exception error) when (error is IOException or InvalidDataException or UnauthorizedAccessException)
        {
        }
        lock (Sync)
        {
            if (Elevations.Count > 32) Elevations.Clear();
            Elevations[(column, row)] = loaded;
        }
        return loaded;
    }

    public static bool Detailed(Km at) => at.X is >= 0 and < 200 && at.Y is >= 0 and < 200;

    public static int Elevation(Km at)
    {
        if (!Detailed(at)) return CoarseHeight(at);
        int x = Math.Clamp((int)(at.X * TileSamples / TileKm), 0, Tiles * TileSamples - 1);
        int y = Math.Clamp((int)(at.Y * TileSamples / TileKm), 0, Tiles * TileSamples - 1);
        return Sample(x, y);
    }

    private static int Sample(int x, int y)
    {
        var heights = ElevationTile(x / TileSamples, y / TileSamples);
        return heights is null ? CoarseHeight(new Km(x * (double)TileKm / TileSamples, y * (double)TileKm / TileSamples)) :
            SampleTile(heights, x % TileSamples, y % TileSamples);
    }

    private static int SampleTile(byte[] heights, int x, int y)
    {
        int index = (y * TileSamples + x) * 2;
        return heights[index] | heights[index + 1] << 8;
    }

    private static int CoarseHeight(Km at) =>
        180 + (int)(65 * Math.Sin(at.X / 63 + at.Y / 90) + 40 * Math.Sin(at.Y / 38 - at.X / 129));

    public static double InterpolatedElevation(Km at)
    {
        if (!Detailed(at)) return CoarseHeight(at);
        const int last = Tiles * TileSamples - 1;
        double px = Math.Min(last, at.X * TileSamples / TileKm), py = Math.Min(last, at.Y * TileSamples / TileKm);
        int x = (int)px, y = (int)py;
        int right = Math.Min(last, x + 1), bottom = Math.Min(last, y + 1);
        double tx = px - x, ty = py - y;
        return (Sample(x, y) * (1 - tx) + Sample(right, y) * tx) * (1 - ty) +
            (Sample(x, bottom) * (1 - tx) + Sample(right, bottom) * tx) * ty;
    }

    public static double Slope(Km at)
    {
        double sample = Detailed(at) ? .08 : 1.0;
        double minX = Detailed(at) ? Math.Max(0, at.X - sample) : at.X - sample;
        double maxX = Detailed(at) ? Math.Min(199.999, at.X + sample) : at.X + sample;
        double minY = Detailed(at) ? Math.Max(0, at.Y - sample) : at.Y - sample;
        double maxY = Detailed(at) ? Math.Min(199.999, at.Y + sample) : at.Y + sample;
        double dx = (Elevation(at with { X = maxX }) - Elevation(at with { X = minX })) / Math.Max(1, (maxX - minX) * 1000);
        double dy = (Elevation(at with { Y = maxY }) - Elevation(at with { Y = minY })) / Math.Max(1, (maxY - minY) * 1000);
        return Math.Atan(Math.Sqrt(dx * dx + dy * dy)) * 180 / Math.PI;
    }
}
