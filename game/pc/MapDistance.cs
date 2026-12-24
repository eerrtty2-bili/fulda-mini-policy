namespace SilentCorridor;

internal static class MapDistance
{
    private const double OriginLatitude = 50.5;
    private const double OriginLongitude = 9.7;
    private const double KmPerLatitude = 111.195;
    private const double Radians = Math.PI / 180;
    public static readonly double KmPerLongitude = KmPerLatitude * Math.Cos(OriginLatitude * Radians);
    public static readonly double WorldWidth = 360 * KmPerLongitude;
    public static readonly Km WorldTopLeft = Project(-180, 90);
    public static readonly Km WorldBottomRight = Project(180, -90);

    public static Km Project(double longitude, double latitude) =>
        new(100 + (longitude - OriginLongitude) * KmPerLongitude, 100 + (OriginLatitude - latitude) * KmPerLatitude);

    public static (double Latitude, double Longitude) Coordinates(Km position) =>
        (OriginLatitude - (position.Y - 100) / KmPerLatitude, OriginLongitude + (Wrap(position).X - 100) / KmPerLongitude);

    public static Km Wrap(Km position)
    {
        if (position.X >= WorldTopLeft.X && position.X < WorldBottomRight.X) return position;
        double offset = position.X - WorldTopLeft.X;
        return position with { X = WorldTopLeft.X + offset - Math.Floor(offset / WorldWidth) * WorldWidth };
    }

    public static double NearestCopy(double x, double reference) =>
        x + Math.Round((reference - x) / WorldWidth) * WorldWidth;

    public static Km NearestCopy(Km point, Km reference) => point with { X = NearestCopy(point.X, reference.X) };

    public static double HorizontalFactor(Km center, bool theater)
    {
        if (theater) return 1;
        double latitude = Math.Clamp(Coordinates(center).Latitude, -89.9, 89.9);
        return Math.Cos(latitude * Radians) / Math.Cos(OriginLatitude * Radians);
    }

    public static double Between(Km a, Km b)
    {
        if (Terrain.Detailed(a) && Terrain.Detailed(b)) return a.Distance(b);
        var (latA, lonA) = Coordinates(a);
        var (latB, lonB) = Coordinates(b);
        double halfLat = Math.Sin((latB - latA) * Radians / 2);
        double halfLon = Math.Sin((lonB - lonA) * Radians / 2);
        double chord = halfLat * halfLat + Math.Cos(latA * Radians) * Math.Cos(latB * Radians) * halfLon * halfLon;
        return 12_742 * Math.Asin(Math.Sqrt(Math.Clamp(chord, 0, 1)));
    }

    public static (double Kilometers, double Pixels) Ruler(Km center, double pixelsPerKm, bool theater, double maxWidth)
    {
        double factor = HorizontalFactor(center, theater);
        double limit = maxWidth * factor / pixelsPerKm;
        double power = Math.Pow(10, Math.Floor(Math.Log10(limit)));
        double km = power * new[] { 5d, 2d, 1d }.First(value => value <= limit / power + 1e-10);
        return (km, km * pixelsPerKm / factor);
    }

    public static string Caption(double km) => km < 1 ? $"{km * 1000:0} 米" : $"{km:0.##} 公里";
    public static string PreciseCaption(double km) => km < 1 ? $"{km * 1000:0.0} 米" : Caption(km);
}
