namespace SilentCorridor;

internal enum TownSurface { Yard, Meadow, Field, Grove }

internal readonly record struct ContourSegment(Km Start, Km End, int Elevation);

internal sealed class TownGround
{
    public const double SampleKm = .005;
    public const double CellKm = .010;
    private const double RoadFactor = .82;
    private const int PathSide = 91;
    private static readonly Dictionary<string, TownGround> maps = [];
    private readonly TownLayout town;
    private readonly double baseHeight;
    private readonly double eastGradient;
    private readonly double southGradient;
    private readonly bool[] clear = new bool[PathSide * PathSide];
    private readonly double[] heights = new double[PathSide * PathSide];
    private readonly byte[] knownEdges = new byte[PathSide * PathSide];
    private readonly byte[] openEdges = new byte[PathSide * PathSide];
    private readonly byte[] roadEdges = new byte[PathSide * PathSide];
    private readonly TownBuilding[] buildings;
    private readonly TownStreet[] streets;
    private readonly (double Along, double Across)[] footprints;
    private ContourSegment[]? contours;
    public Km[] Zone { get; }
    public int ZoneElevation { get; }
    public ContourSegment[] Contours => contours ??= BuildContours(
        new(town.Center.X - .5, town.Center.Y - .5), 200, SampleKm, 2, Height);

    public static TownGround For(TownLayout layout)
    {
        if (!maps.TryGetValue(layout.Id, out var map)) maps.Add(layout.Id, map = new(layout));
        return map;
    }

    private TownGround(TownLayout town)
    {
        this.town = town;
        baseHeight = Terrain.Elevation(town.Center);
        eastGradient = Math.Clamp((Terrain.Elevation(town.Center with { X = town.Center.X + .15 }) -
            Terrain.Elevation(town.Center with { X = town.Center.X - .15 })) / .3, -20, 20);
        southGradient = Math.Clamp((Terrain.Elevation(town.Center with { Y = town.Center.Y + .15 }) -
            Terrain.Elevation(town.Center with { Y = town.Center.Y - .15 })) / .3, -20, 20);
        (buildings, streets) = TownLayouts.Drawables(town);
        footprints = buildings.Select(building => town.LocalMeters(building.Position)).ToArray();
        for (int i = 0; i < clear.Length; i++)
        {
            Km at = Position(i);
            clear[i] = Walkable(at);
            heights[i] = Height(at);
        }
        ZoneElevation = (int)Math.Floor((Height(town.Objective) - 9) / 2) * 2;
        Zone = Enumerable.Range(0, 56).Select(index =>
        {
            double angle = 2 * Math.PI * index / 56;
            double extend = 0;
            for (; extend < .21; extend += SampleKm)
                if (Height(new(town.Objective.X + extend * Math.Cos(angle),
                    town.Objective.Y + extend * Math.Sin(angle))) < ZoneElevation) break;
            return new Km(town.Objective.X + extend * Math.Cos(angle), town.Objective.Y + extend * Math.Sin(angle));
        }).ToArray();
    }

    public double Height(Km point)
    {
        double x = point.X - town.Objective.X;
        double y = point.Y - town.Objective.Y;
        double ridge = 19 * Math.Exp(-Math.Pow((x + .32 * y) / .116, 2) - Math.Pow((y - .18 * x) / .087, 2));
        double undulation = 1.6 * Math.Sin(x * 39 + y * 18) + 1.1 * Math.Sin(y * 51 - x * 15);
        return baseHeight + x * eastGradient + y * southGradient + ridge + undulation;
    }

    public static bool Contains(IReadOnlyList<Km> polygon, Km point)
    {
        bool inside = false;
        for (int i = 0, previous = polygon.Count - 1; i < polygon.Count; previous = i++)
        {
            var a = polygon[i];
            var b = polygon[previous];
            if ((a.Y > point.Y) != (b.Y > point.Y) &&
                point.X < (b.X - a.X) * (point.Y - a.Y) / (b.Y - a.Y) + a.X)
                inside = !inside;
        }
        return inside;
    }

    public bool InZone(Km point) => Math.Abs(point.X - town.Center.X) <= .25 &&
        Math.Abs(point.Y - town.Center.Y) <= .25 && Contains(Zone, point);

    public bool Covers(Km point) => Math.Abs(point.X - town.Center.X) <= .45 && Math.Abs(point.Y - town.Center.Y) <= .45;

    public TownBuilding? BuildingAt(Km point, double padding = 0)
    {
        var (along, across) = town.LocalMeters(point);
        for (int i = 0; i < buildings.Length; i++)
        {
            var shape = footprints[i];
            var building = buildings[i];
            if (Math.Abs(along - shape.Along) <= building.WidthMeters / 2 + padding &&
                Math.Abs(across - shape.Across) <= building.LengthMeters / 2 + padding) return building;
        }
        return null;
    }

    public bool Walkable(Km point) => BuildingAt(point, 1) is null;
    public bool Walkable(Km point, double padding) => BuildingAt(point, padding) is null;

    public Km NearestWalkable(Km point, double maxKm = .03, double padding = 1.5)
    {
        if (BuildingAt(point, padding) is null) return point;
        Km best = point;
        double found = double.PositiveInfinity;
        for (double radius = .002; radius <= maxKm; radius += .002)
        {
            for (int step = 0; step < 24; step++)
            {
                double angle = Math.Tau * step / 24 + radius * 31;
                var candidate = new Km(point.X + radius * Math.Cos(angle), point.Y + radius * Math.Sin(angle));
                if (BuildingAt(candidate, padding) is not null) continue;
                double distance = candidate.Distance(point);
                if (distance < found)
                {
                    best = candidate;
                    found = distance;
                }
            }
            if (double.IsFinite(found)) return best;
        }
        return best;
    }

    public double NearestWallGap(TownBuilding building)
    {
        var center = town.LocalMeters(building.Position);
        double minimum = double.PositiveInfinity;
        for (int i = 0; i < buildings.Length; i++)
        {
            var other = buildings[i];
            if (other == building) continue;
            var shape = footprints[i];
            double along = Math.Max(0, Math.Abs(center.Along - shape.Along) - (building.WidthMeters + other.WidthMeters) / 2);
            double across = Math.Max(0, Math.Abs(center.Across - shape.Across) - (building.LengthMeters + other.LengthMeters) / 2);
            minimum = Math.Min(minimum, Math.Sqrt(along * along + across * across));
        }
        return minimum;
    }

    public bool WalkableSegment(Km from, Km to)
    {
        var a = town.LocalMeters(from);
        var b = town.LocalMeters(to);
        for (int i = 0; i < buildings.Length; i++)
        {
            var shape = footprints[i];
            var building = buildings[i];
            double halfWidth = building.WidthMeters / 2 + 1, halfLength = building.LengthMeters / 2 + 1;
            double enter = 0, leave = 1;
            if (Clip(a.Along, b.Along, shape.Along - halfWidth, shape.Along + halfWidth, ref enter, ref leave) &&
                Clip(a.Across, b.Across, shape.Across - halfLength, shape.Across + halfLength, ref enter, ref leave))
                return false;
        }
        return true;
    }

    private static bool Clip(double a, double b, double minimum, double maximum, ref double enter, ref double leave)
    {
        double delta = b - a;
        if (Math.Abs(delta) < 1e-9) return a >= minimum && a <= maximum;
        double first = (minimum - a) / delta, last = (maximum - a) / delta;
        enter = Math.Max(enter, Math.Min(first, last));
        leave = Math.Min(leave, Math.Max(first, last));
        return enter <= leave;
    }

    public Km EntryFrom(Km outside, Km inside)
    {
        double enter = 0, leave = 1;
        const double innerEdge = .449;
        Clip(outside.X, inside.X, town.Center.X - innerEdge, town.Center.X + innerEdge, ref enter, ref leave);
        Clip(outside.Y, inside.Y, town.Center.Y - innerEdge, town.Center.Y + innerEdge, ref enter, ref leave);
        return outside.Approach(inside, Math.Clamp(enter, 0, 1));
    }

    public TownSurface SurfaceAt(Km point)
    {
        var (east, south) = town.LocalMeters(point);
        if (Math.Abs(east) <= town.LengthMeters * .52 && Math.Abs(south) <= town.WidthMeters * .58)
            return TownSurface.Yard;

        double edge = Math.Sin(east * .014 + south * .009) + Math.Sin(south * .019 - east * .006);
        if (edge >= .94) return TownSurface.Grove;
        double parcel = Math.Floor((east + 11 * Math.Sin(south * .018)) / 68) +
            Math.Floor((south + 7 * Math.Sin(east * .012)) / 47);
        return Math.Abs(parcel % 3) == 0 ? TownSurface.Meadow : TownSurface.Field;
    }

    public bool IsStreet(Km point) => RoadAt(point);

    public double InteriorWeight(Km point)
    {
        double offset = Math.Max(Math.Abs(point.X - town.Center.X), Math.Abs(point.Y - town.Center.Y));
        return Math.Clamp((.45 - offset) / .14, 0, 1);
    }

    private bool RoadAt(Km point)
    {
        foreach (var street in streets)
        {
            double dx = street.End.X - street.Start.X, dy = street.End.Y - street.Start.Y;
            double t = ((point.X - street.Start.X) * dx + (point.Y - street.Start.Y) * dy) / (dx * dx + dy * dy);
            if (point.Distance(street.Start.Approach(street.End, Math.Clamp(t, 0, 1))) <= street.WidthMeters / 2000) return true;
        }
        return false;
    }

    private static double TravelCost(double lengthKm, double rise, bool road) =>
        lengthKm * (road ? RoadFactor : 1) + Math.Abs(rise) * .0007;

    public double SegmentCost(Km start, Km end) =>
        TravelCost(start.Distance(end), Height(end) - Height(start), RoadAt(start.Approach(end, .5)));

    private Km Position(int index) => new(town.Center.X + (index % PathSide - PathSide / 2) * CellKm,
        town.Center.Y + (index / PathSide - PathSide / 2) * CellKm);

    private int Index(Km point)
    {
        int x = Math.Clamp((int)Math.Round((point.X - town.Center.X) / CellKm) + PathSide / 2, 0, PathSide - 1);
        int y = Math.Clamp((int)Math.Round((point.Y - town.Center.Y) / CellKm) + PathSide / 2, 0, PathSide - 1);
        int index = x + y * PathSide;
        if (clear[index]) return index;
        int closest = index;
        double best = double.PositiveInfinity;
        for (int row = Math.Max(0, y - 5); row <= Math.Min(PathSide - 1, y + 5); row++)
        for (int column = Math.Max(0, x - 5); column <= Math.Min(PathSide - 1, x + 5); column++)
        {
            int candidate = column + row * PathSide;
            if (!clear[candidate]) continue;
            double distance = Position(candidate).Distance(point);
            if (distance < best) { best = distance; closest = candidate; }
        }
        return closest;
    }

    private static readonly (int X, int Y)[] neighbors = [(1,0), (-1,0), (0,1), (0,-1), (1,1), (-1,1), (1,-1), (-1,-1)];

    public List<Km> Route(Km from, Km destination, Func<Km, Km, bool>? canPass = null)
    {
        if (from.Distance(destination) < .025 && WalkableSegment(from, destination) &&
            (canPass is null || canPass(from, destination))) return [destination];
        int start = Index(from), goal = Index(destination);
        var predecessor = new int[clear.Length];
        Array.Fill(predecessor, -1);
        var costs = new double[clear.Length];
        Array.Fill(costs, double.PositiveInfinity);
        costs[start] = 0;
        var open = new PriorityQueue<int, double>();
        open.Enqueue(start, 0);
        while (open.TryDequeue(out int current, out double rank))
        {
            Km here = Position(current);
            if (rank > costs[current] + here.Distance(Position(goal)) * RoadFactor + .000001) continue;
            if (current == goal) break;
            int x = current % PathSide, y = current / PathSide;
            for (int step = 0; step < neighbors.Length; step++)
            {
                var (dx, dy) = neighbors[step];
                int east = x + dx, south = y + dy;
                if (east < 0 || south < 0 || east >= PathSide || south >= PathSide) continue;
                int next = east + south * PathSide;
                if (!clear[next]) continue;
                if (dx != 0 && dy != 0 && (!clear[east + y * PathSide] || !clear[x + south * PathSide])) continue;
                Km there = Position(next);
                int bit = 1 << step;
                if ((knownEdges[current] & bit) == 0)
                {
                    knownEdges[current] |= (byte)bit;
                    if (WalkableSegment(here, there)) openEdges[current] |= (byte)bit;
                    if (RoadAt(here.Approach(there, .5))) roadEdges[current] |= (byte)bit;
                }
                if ((openEdges[current] & bit) == 0 || canPass is not null && !canPass(here, there)) continue;
                double term = costs[current] + TravelCost(here.Distance(there), heights[next] - heights[current], (roadEdges[current] & bit) != 0);
                if (term >= costs[next]) continue;
                predecessor[next] = current;
                costs[next] = term;
                open.Enqueue(next, term + there.Distance(Position(goal)) * RoadFactor);
            }
        }
        if (start != goal && predecessor[goal] < 0) return [];
        var route = new List<Km>();
        for (int at = goal; at != start; at = predecessor[at]) route.Add(Position(at));
        route.Reverse();
        if (route.Count > 0 && !WalkableSegment(from, route[0])) route.Insert(0, Position(start));
        if (Walkable(destination) && (route.Count == 0 ? from : route[^1]).Distance(destination) <= CellKm * 1.6 &&
            WalkableSegment(route.Count == 0 ? from : route[^1], destination) &&
            (canPass is null || canPass(route.Count == 0 ? from : route[^1], destination)))
            route.Add(destination);
        if (route.Count == 0) route.Add(Position(goal));
        return route;
    }

    internal static ContourSegment[] BuildContours(Km origin, int side, double spacing, int interval, Func<Km, double> sample)
    {
        var heights = new double[side + 1, side + 1];
        Km P(int x, int y) => new(origin.X + x * spacing, origin.Y + y * spacing);
        for (int y = 0; y <= side; y++)
        for (int x = 0; x <= side; x++) heights[x, y] = sample(P(x, y));

        var result = new List<ContourSegment>();
        Span<Km> points = stackalloc Km[4];
        for (int y = 0; y < side; y++)
        for (int x = 0; x < side; x++)
        {
            double a = heights[x, y], b = heights[x + 1, y], c = heights[x + 1, y + 1], d = heights[x, y + 1];
            int low = (int)Math.Ceiling(Math.Min(Math.Min(a, b), Math.Min(c, d)) / interval) * interval;
            double high = Math.Max(Math.Max(a, b), Math.Max(c, d));
            for (int level = low; level <= high; level += interval)
            {
                int count = 0;
                Edge(P(x, y), P(x + 1, y), a, b, level, points, ref count);
                Edge(P(x + 1, y), P(x + 1, y + 1), b, c, level, points, ref count);
                Edge(P(x + 1, y + 1), P(x, y + 1), c, d, level, points, ref count);
                Edge(P(x, y + 1), P(x, y), d, a, level, points, ref count);
                if (count == 4 && ((a + b + c + d) * .25 < level) != (a < level))
                {
                    result.Add(new(points[0], points[3], level));
                    result.Add(new(points[1], points[2], level));
                }
                else for (int n = 0; n + 1 < count; n += 2)
                    result.Add(new(points[n], points[n + 1], level));
            }
        }
        return result.ToArray();

        static void Edge(Km u, Km v, double first, double second, int level, Span<Km> hits, ref int count)
        {
            if ((first < level) == (second < level)) return;
            hits[count++] = u.Approach(v, (level - first) / (second - first));
        }
    }
}
