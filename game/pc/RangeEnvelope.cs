namespace SilentCorridor;

internal readonly record struct RangeArc(Km Center, double Start, double End);

internal static class RangeEnvelope
{
    public static RangeArc[] Boundary(IReadOnlyList<Km> centers, double radius)
    {
        var result = new List<RangeArc>();
        var points = centers.Distinct().ToArray();
        var hidden = new List<(double Start, double End)>();
        foreach (Km point in points)
        {
            hidden.Clear();
            foreach (Km other in points)
            {
                if (other == point) continue;
                Km copy = MapDistance.NearestCopy(other, point);
                double distance = point.Distance(copy);
                if (distance >= 2 * radius || distance <= 0) continue;
                double angle = Math.Atan2(copy.Y - point.Y, copy.X - point.X);
                double width = Math.Acos(distance / (2 * radius));
                double start = (angle - width + Math.Tau) % Math.Tau;
                double end = start + width * 2;
                hidden.Add((start, Math.Min(end, Math.Tau)));
                if (end > Math.Tau) hidden.Add((0, end - Math.Tau));
            }
            hidden.Sort((a, b) => a.Start.CompareTo(b.Start));
            double cursor = 0;
            foreach (var arc in hidden)
            {
                if (arc.Start > cursor + 1e-7) result.Add(new(point, cursor, arc.Start));
                cursor = Math.Max(cursor, arc.End);
            }
            if (cursor < Math.Tau - 1e-7) result.Add(new(point, cursor, Math.Tau));
        }
        return result.ToArray();
    }
}
