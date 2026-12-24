using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace SilentCorridor;

internal static class WorldLand
{
    private static readonly Lazy<BitmapImage> Image = new(() => TheaterMap.Bitmap(GameFiles.BaseMap("world.png")));
    private static readonly Lazy<LandRaster> Raster = new(() =>
    {
        BitmapSource image = Map;
        int bits = image.Format.BitsPerPixel;
        const int seaRgb = 0x142227;
        int water = image.Palette?.Colors.ToList().FindIndex(color =>
            (color.R << 16 | color.G << 8 | color.B) == seaRgb) ?? -1;
        if (bits is not (1 or 2 or 4 or 8) || water < 0)
            throw new InvalidOperationException("世界地图缺少陆海调色板。");
        int stride = (image.PixelWidth * bits + 7) / 8;
        byte[] pixels = new byte[stride * image.PixelHeight];
        image.CopyPixels(pixels, stride, 0);
        return new(image.PixelWidth, image.PixelHeight, stride, bits, water, pixels);
    });

    internal static BitmapImage Map => Image.Value;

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

    private sealed record LandRaster(int Width, int Height, int Stride, int BitsPerPixel, int Water, byte[] Pixels)
    {
        internal bool Contains(int x, int y)
        {
            int bit = x * BitsPerPixel;
            int index = (Pixels[y * Stride + bit / 8] >> (8 - BitsPerPixel - bit % 8)) & ((1 << BitsPerPixel) - 1);
            return index != Water;
        }
    }
}
