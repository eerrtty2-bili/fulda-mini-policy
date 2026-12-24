namespace SilentCorridor;

// Continuous spacing for the pieces on the fictional board.
internal sealed class FieldTraffic
{
    private const double BucketSize = .005;
    internal const double Separation = .0024;
    private readonly Dictionary<(int X, int Y), List<FieldUnit>> buckets = [];

    public FieldTraffic(IEnumerable<FieldUnit> active)
    {
        foreach (var unit in active) Insert(unit);
    }

    private static (int X, int Y) Bucket(Km point) =>
        ((int)Math.Floor(point.X / BucketSize), (int)Math.Floor(point.Y / BucketSize));

    private void Insert(FieldUnit unit)
    {
        var cell = Bucket(unit.Position);
        if (!buckets.TryGetValue(cell, out var entries)) buckets[cell] = entries = [];
        entries.Add(unit);
    }

    public void Relocate(FieldUnit unit, Km next)
    {
        var current = Bucket(unit.Position);
        if (current == Bucket(next))
        {
            unit.Position = next;
            return;
        }
        var entries = buckets[current];
        entries.Remove(unit);
        unit.Position = next;
        Insert(unit);
    }

    public bool CanMove(FieldUnit unit, Km end, double separation = Separation) => CanPass(unit, unit.Position, end, separation);

    public bool CanPass(FieldUnit unit, Km start, Km end, double separation = Separation)
    {
        Km finish = MapDistance.NearestCopy(end, start);
        double dx = finish.X - start.X, dy = finish.Y - start.Y;
        double squared = dx * dx + dy * dy;
        if (squared < 1e-14) return false;
        var first = Bucket(new(Math.Min(start.X, finish.X) - separation, Math.Min(start.Y, finish.Y) - separation));
        var last = Bucket(new(Math.Max(start.X, finish.X) + separation, Math.Max(start.Y, finish.Y) + separation));
        for (int y = first.Y; y <= last.Y; y++)
        for (int x = first.X; x <= last.X; x++)
        {
            int wrapped = Bucket(MapDistance.Wrap(new((x + .5) * BucketSize, 0))).X;
            if (!buckets.TryGetValue((wrapped, y), out var entries)) continue;
            foreach (var other in entries)
            {
                if (other == unit) continue;
                Km copy = MapDistance.NearestCopy(other.Position, start);
                double t = Math.Clamp(((copy.X - start.X) * dx + (copy.Y - start.Y) * dy) / squared, 0, 1);
                double initial = copy.Distance(start);
                double limit = other.Route.Count == 0 && unit.BlockedTicks >= 6 ? separation * .6 : separation;
                if (copy.Distance(start.Approach(finish, t)) >= limit) continue;
                // Previously overlapping pieces may separate without moving closer.
                if (start == unit.Position && initial < limit && t < 1e-6 && copy.Distance(finish) > initial + 1e-6) continue;
                return false;
            }
        }
        return true;
    }
}
