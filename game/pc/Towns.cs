namespace SilentCorridor;

internal sealed record TownBuilding(Km Position, double WidthMeters, double LengthMeters, int Color);
internal sealed record TownStreet(Km Start, Km End, double WidthMeters);

internal sealed record TownLayout(string Id, string Name, Km Center, double Axis, int LengthMeters, int WidthMeters)
{
    public Km At(double alongMeters, double acrossMeters) =>
        new(Center.X + (alongMeters * Math.Cos(Axis) - acrossMeters * Math.Sin(Axis)) / 1000,
            Center.Y + (alongMeters * Math.Sin(Axis) + acrossMeters * Math.Cos(Axis)) / 1000);

    public Km Objective => At(32, 0);

    public (double Along, double Across) LocalMeters(Km point)
    {
        double east = (point.X - Center.X) * 1000, south = (point.Y - Center.Y) * 1000;
        double cos = Math.Cos(Axis), sin = Math.Sin(Axis);
        return (east * cos + south * sin, -east * sin + south * cos);
    }
}

internal static class TownLayouts
{
    public static readonly TownLayout[] All =
    [
        new("bridge", "灰桥镇", new(102, 96), .18, 410, 234),
        new("north", "北岭驿", new(82, 61), -.54, 346, 208),
        new("white", "白石集", new(137, 65), -.26, 385, 222),
        new("bell", "南钟村", new(142, 135), .20, 365, 214),
        new("pine", "赤松埠", new(90, 125), -.27, 355, 216),
        new("bay", "长湾", new(134, 159), .57, 382, 224),
        new("east", "东钟店", new(147, 95), -.18, 395, 221),
        new("ford", "南河驿", new(105, 137), .51, 354, 201)
    ];

    public static TownLayout? Find(string? id) => Array.Find(All, town => town.Id == id);
    public static TownLayout Nearest(Km point) => All.MinBy(town => town.Center.Distance(point))!;

    public static (TownBuilding[] Buildings, TownStreet[] Streets) Drawables(TownLayout town)
    {
        var rng = new Random(491 + town.LengthMeters);
        var buildings = new List<TownBuilding>();
        for (int row = -2; row <= 2; row++)
        for (int column = -4; column <= 4; column++)
        {
            if (row == 0 || column == 1 || rng.NextDouble() < .21) continue;
            double across = row * (town.WidthMeters / 5.5) + rng.NextDouble() * 5;
            double along = column * (town.LengthMeters / 10.4) + rng.NextDouble() * 7;
            buildings.Add(new(town.At(along, across), 8 + rng.NextDouble() * 10, 11 + rng.NextDouble() * 12, rng.Next(3)));
        }
        double end = town.LengthMeters / 2.0;
        double side = town.WidthMeters / 2.0;
        return (buildings.ToArray(),
        [
            new(town.At(-end, 0), town.At(end, 0), 6),
            new(town.At(35, -side), town.At(35, side), 4),
            new(town.At(-end * .68, -side * .55), town.At(end * .70, -side * .55), 3),
            new(town.At(-end * .57, side * .55), town.At(end * .82, side * .55), 3)
        ]);
    }
}

internal sealed class TownPerson
{
    public int Seat { get; set; }
    public Km Position { get; set; }
    public Km? Destination { get; set; }
    public List<Km> Route { get; set; } = [];
    public int Resolve { get; set; } = 5;
    public TownOrder Order { get; set; }
    public int? Target { get; set; }
    public bool Opposing => Seat < 0;
}

internal enum TownOrder { Idle, Move, Attack, Guard }

internal sealed class TownSection
{
    public string Sector { get; set; } = "";
    public List<TownPerson> People { get; set; } = [];
    public bool Deployed { get; set; }
    public int Elapsed { get; set; }
    public int HeldSeconds { get; set; }
}
