namespace SilentCorridor;

// Map markers use a living member of the main body as their anchor so detached
// elements cannot pull a symbol into empty space. This cache is independent of
// the viewport and is rebuilt lazily when simulated positions change.
internal sealed class MassFormationLocations(MassRoster roster, MassFieldSimulation battle)
{
    private readonly Dictionary<int, MassFormationLocation> locations = [];
    private readonly List<MassFormationLocation> members = new(MassFieldSimulation.BattalionSize);
    private const double BattalionWidth = .7;
    private int cachedTick = -1;

    public MassFormationLocation Find(int id)
    {
        if (cachedTick != battle.Ticks)
        {
            locations.Clear();
            cachedTick = battle.Ticks;
        }

        if (locations.TryGetValue(id, out var existing)) return existing;
        var (start, end) = roster.EntityRange(id);
        MassFormationLocation result;
        if (end - start == 1)
        {
            var unit = battle.Units[start];
            result = unit.Strength > 0 ? new(unit.Position, 1) : default;
        }
        else if (end - start == MassFieldSimulation.BattalionSize &&
                 battle.Battalions[start / MassFieldSimulation.BattalionSize] is { Count: > 0 } group &&
                 group.East - group.West <= BattalionWidth && group.South - group.North <= BattalionWidth)
        {
            // A compact group uses the same centre Recount already calculated.
            // Pick the closest living member, preserving aggregate tie order.
            double best = double.PositiveInfinity;
            var anchor = group.Position;
            double x = MapDistance.NearestCopy(group.Position.X, group.West);
            for (int index = start; index < end; index++)
            {
                var unit = battle.Units[index];
                if (unit.Strength <= 0) continue;
                double dx = unit.Position.X - x, dy = unit.Position.Y - group.Position.Y;
                if (Math.Abs(dx) > MapDistance.WorldWidth / 2)
                    dx = MapDistance.NearestCopy(unit.Position.X, x) - x;
                double squared = dx * dx + dy * dy;
                if (squared >= best) continue;
                best = squared;
                anchor = unit.Position;
            }
            result = new(anchor, group.Count);
        }
        else
        {
            List<MassFormationLocation> points;
            if (end - start > MassFieldSimulation.BattalionSize)
            {
                points = new();
                for (int slot = start / MassFieldSimulation.BattalionSize; slot * MassFieldSimulation.BattalionSize < end; slot++)
                {
                    if (battle.Battalions[slot].Count > 0)
                        points.Add(Find(roster.BattalionId(slot)));
                }
            }
            else
            {
                points = members;
                points.Clear();
                for (int index = start; index < end; index++)
                {
                    var unit = battle.Units[index];
                    if (unit.Strength > 0) points.Add(new(unit.Position, 1));
                }
            }
            result = Aggregate(roster.Grade[id], points);
        }
        locations[id] = result;
        return result;
    }

    internal static MassFormationLocation Aggregate(int grade, IReadOnlyList<MassFormationLocation> points)
    {
        if (points.Count == 0) return default;
        if (points.Count == 1) return points[0];

        // The cell widths describe visual grouping on the game map.
        double width = grade switch
        {
            MassRoster.GroupGrade => 14, MassRoster.ArmyGrade => 8, 0 => 4.5, 1 => 2,
            2 => BattalionWidth, 3 => .27, 4 => .09, _ => .035
        };
        double reference = points[0].Position.X;
        double halfWorld = MapDistance.WorldWidth / 2;
        double west = double.PositiveInfinity, east = double.NegativeInfinity;
        double north = double.PositiveInfinity, south = double.NegativeInfinity;
        var total = new Area();
        for (int i = 0; i < points.Count; i++)
        {
            var point = points[i];
            Km at = Unwrap(point.Position);
            total = total.Add(at, point.Count);
            west = Math.Min(west, at.X);
            east = Math.Max(east, at.X);
            north = Math.Min(north, at.Y);
            south = Math.Max(south, at.Y);
        }

        Area main = total;
        (int X, int Y)? core = null;
        if (east - west > width || south - north > width)
        {
            var cells = new Dictionary<(int X, int Y), Area>();
            for (int i = 0; i < points.Count; i++)
            {
                var point = points[i];
                var at = Unwrap(point.Position);
                var cell = Cell(at);
                cells[cell] = cells.GetValueOrDefault(cell).Add(at, point.Count);
            }

            int most = 0, cellCount = 0;
            foreach (var (cell, area) in cells)
            {
                Area nearby = default;
                for (int y = cell.Y - 1; y <= cell.Y + 1; y++)
                for (int x = cell.X - 1; x <= cell.X + 1; x++)
                    nearby = nearby.Combine(cells.GetValueOrDefault((x, y)));

                if (nearby.Count < most || nearby.Count == most && area.Count <= cellCount) continue;
                most = nearby.Count;
                cellCount = area.Count;
                core = cell;
                main = nearby;
            }
        }

        Km center = new(main.X / main.Count, main.Y / main.Count);
        double nearest = double.PositiveInfinity;
        Km representative = points[0].Position;
        for (int i = 0; i < points.Count; i++)
        {
            var at = Unwrap(points[i].Position);
            if (core is { } group)
            {
                var cell = Cell(at);
                if (Math.Abs(cell.X - group.X) > 1 || Math.Abs(cell.Y - group.Y) > 1) continue;
            }

            double dx = at.X - center.X, dy = at.Y - center.Y;
            double squared = dx * dx + dy * dy;
            if (squared >= nearest) continue;
            nearest = squared;
            representative = points[i].Position;
        }
        return new(representative, total.Count);

        Km Unwrap(Km at) => Math.Abs(at.X - reference) <= halfWorld ? at : at with { X = MapDistance.NearestCopy(at.X, reference) };
        (int X, int Y) Cell(Km at) => ((int)Math.Floor((at.X - reference) / width), (int)Math.Floor(at.Y / width));
    }

    private readonly record struct Area(double X, double Y, int Count)
    {
        public Area Add(Km at, int count) => new(X + at.X * count, Y + at.Y * count, Count + count);
        public Area Combine(Area area) => new(X + area.X, Y + area.Y, Count + area.Count);
    }
}

internal readonly record struct MassFormationLocation(Km Position, int Count);
