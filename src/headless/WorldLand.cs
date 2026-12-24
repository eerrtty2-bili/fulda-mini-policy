using System.Buffers.Binary;
using System.IO.Compression;

namespace SilentCorridor;

// Headless replacement for the game's WorldLand.cs (identical sea-color & raster math, pure C# PNG decode).
internal static class WorldLand
{
    private const uint SeaRgb = 0x142227;
    private sealed record LandRaster(int Width, int Height, int Stride, int BitsPerPixel, int Water, byte[] Pixels)
    {
        internal bool Contains(int x, int y)
        {
            int bit = x * BitsPerPixel;
            int index = (Pixels[y * Stride + bit / 8] >> (8 - BitsPerPixel - bit % 8)) & ((1 << BitsPerPixel) - 1);
            return index != Water;
        }
    }

    private static readonly Lazy<LandRaster> Raster = new(LoadRaster);

    private static LandRaster LoadRaster()
    {
        using var file = File.OpenRead(GameFiles.BaseMap("world.png"));
        byte[] bytes = new byte[file.Length];
        file.ReadExactly(bytes);
        ReadOnlySpan<byte> sig = [137, 80, 78, 71, 13, 10, 26, 10];
        if (!bytes.AsSpan(0, 8).SequenceEqual(sig)) throw new InvalidDataException("world.png 不是有效 PNG。");
        int pos = 8, width = 0, height = 0, bitDepth = 0, colorType = 0;
        byte[]? palette = null;
        using var idat = new MemoryStream();
        while (pos + 12 <= bytes.Length)
        {
            int length = BinaryPrimitives.ReadInt32BigEndian(bytes.AsSpan(pos, 4));
            string type = System.Text.Encoding.ASCII.GetString(bytes, pos + 4, 4);
            int dataStart = pos + 8;
            if (type == "IHDR")
            {
                width = BinaryPrimitives.ReadInt32BigEndian(bytes.AsSpan(dataStart, 4));
                height = BinaryPrimitives.ReadInt32BigEndian(bytes.AsSpan(dataStart + 4, 4));
                bitDepth = bytes[dataStart + 8];
                colorType = bytes[dataStart + 9];
                byte interlace = bytes[dataStart + 12];
                if (colorType != 3 || interlace != 0)
                    throw new InvalidDataException($"无头陆海栅格仅支持非隔行索引 PNG，实际 colorType={colorType}, interlace={interlace}");
            }
            else if (type == "PLTE")
            {
                palette = bytes.AsSpan(dataStart, length).ToArray();
            }
            else if (type == "IDAT")
            {
                idat.Write(bytes, dataStart, length);
            }
            else if (type == "IEND") break;
            pos = dataStart + length + 4;
        }
        if (palette is null || bitDepth is not (1 or 2 or 4 or 8))
            throw new InvalidDataException("world.png 缺少调色板或位深不受支持。");
        int waterIndex = -1;
        for (int i = 0; i + 2 < palette.Length / 3 * 3 && i / 3 < palette.Length / 3; i += 3)
        {
            uint rgb = (uint)(palette[i] << 16 | palette[i + 1] << 8 | palette[i + 2]);
            if (rgb == SeaRgb) { waterIndex = i / 3; break; }
        }
        if (waterIndex < 0) throw new InvalidDataException("world.png 缺少海域调色板颜色。");
        idat.Position = 0;
        using var z = new ZLibStream(idat, CompressionMode.Decompress);
        int rowBytes = (width * bitDepth + 7) / 8;
        byte[] raw = new byte[(rowBytes + 1) * height];
        z.ReadExactly(raw);
        byte[] pixels = new byte[rowBytes * height];
        int bpp = Math.Max(1, (bitDepth + 7) / 8);
        for (int y = 0; y < height; y++)
        {
            int filter = raw[y * (rowBytes + 1)];
            for (int x = 0; x < rowBytes; x++)
            {
                byte cur = raw[y * (rowBytes + 1) + 1 + x];
                byte left = x >= bpp ? pixels[y * rowBytes + x - bpp] : (byte)0;
                byte up = y > 0 ? pixels[(y - 1) * rowBytes + x] : (byte)0;
                byte upLeft = (y > 0 && x >= bpp) ? pixels[(y - 1) * rowBytes + x - bpp] : (byte)0;
                int value = filter switch
                {
                    0 => cur,
                    1 => cur + left,
                    2 => cur + up,
                    3 => cur + ((left + up) >> 1),
                    4 => cur + Paeth(left, up, upLeft),
                    _ => throw new InvalidDataException($"未知 PNG 过滤器 {filter}")
                };
                pixels[y * rowBytes + x] = (byte)(value & 0xFF);
            }
        }
        return new LandRaster(width, height, rowBytes, bitDepth, waterIndex, pixels);
    }

    private static int Paeth(int a, int b, int c)
    {
        int p = a + b - c, pa = Math.Abs(p - a), pb = Math.Abs(p - b), pc = Math.Abs(p - c);
        return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
    }

    internal static bool Contains(Km point)
    {
        if (Terrain.Detailed(point)) return true;
        var top = MapDistance.WorldTopLeft;
        var bottom = MapDistance.WorldBottomRight;
        if (point.Y < top.Y || point.Y > bottom.Y) return false;
        var raster = Raster.Value;
        double x = (MapDistance.Wrap(point).X - top.X) / MapDistance.WorldWidth * raster.Width;
        double y = (point.Y - top.Y) / (bottom.Y - top.Y) * raster.Height;
        return raster.Contains(Math.Clamp((int)x, 0, raster.Width - 1), Math.Clamp((int)y, 0, raster.Height - 1));
    }
}
