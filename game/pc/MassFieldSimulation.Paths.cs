namespace SilentCorridor;

internal sealed partial class MassFieldSimulation
{
    // A movement order carries player pins. Each platoon shares an automatic path between pins.
    private sealed record BranchPath(Km CenterOffset, Km[] Bends, int Members)
    {
        internal Km Offset(MassEntity unit)
        {
            var local = LocalOffset(unit, Members);
            return new(CenterOffset.X + local.X, CenterOffset.Y + local.Y);
        }
    }

    private static Km LocalOffset(MassEntity unit, int count) => count switch
    {
        1 => default,
        <= MassRoster.SoldiersPerSquad => SquadPoints[unit.Id % SquadPoints.Length],
        _ => PlatoonPoints[unit.Id % PlatoonPoints.Length]
    };

    private Dictionary<int, BranchPath> PlanBranches(int[] ids, Km destination, bool append)
    {
        var groups = ids.Where(id => units[id].Strength > 0)
            .GroupBy(id => id / MassRoster.SlotsPerPlatoon).OrderBy(g => g.Key).ToArray();
        var result = new Dictionary<int, BranchPath>(groups.Length);
        int width = (int)Math.Ceiling(Math.Sqrt(groups.Length));
        for (int index = 0; index < groups.Length; index++)
        {
            var group = groups[index];
            double sx = 0, sy = 0;
            foreach (int id in group)
            {
                var unit = units[id];
                var origin = append && unit.Manual && unit.Order != MassOrder.Rally ? unit.Destination : unit.Position;
                var local = LocalOffset(unit, group.Count());
                sx += MapDistance.NearestCopy(origin.X, destination.X) - local.X;
                sy += origin.Y - local.Y;
            }
            var start = new Km(sx / group.Count(), sy / group.Count());
            // Fill outward from the pin. Even an army-wide move leaves a group at its center.
            int x = index % width, y = index / width;
            static int Offset(int i) => (i % 2 == 0 ? -1 : 1) * ((i + 1) / 2);
            Km shift = new(Offset(x) * .11, Offset(y) * .085);
            Km end = new(destination.X + shift.X, destination.Y + shift.Y);
            if (!WorldLand.Contains(MapDistance.Wrap(end))) { shift = default; end = destination; }
            result.Add(group.Key, new(shift, FindBends(start, end, group.Key), group.Count()));
        }
        return result;
    }

    private Km[] FindBends(Km start, Km end, int key)
    {
        double length = start.Distance(end);
        if (length <= 1.2 && GroundAt(start) is { } town && town.Covers(end) &&
            !town.WalkableSegment(start, end))
        {
            var local = town.Route(town.NearestWalkable(start), town.NearestWalkable(end));
            if (local.Count > 0) return local.Where(p => p.Distance(end) > .003).ToArray();
        }

        if (length < .06) return [];
        // Fixed sample budget per branch. Reuse the simulation's terrain speed cache.
        double dx = (end.X - start.X) / length, dy = (end.Y - start.Y) / length;
        double span = Math.Min(length * .16, 1.5);
        double bias = ((key % 7) - 3) * Math.Min(span / 6, .04);
        Km middle = start.Approach(end, .5);
        Km? best = null;
        double min = double.PositiveInfinity;
        for (int lane = -2; lane <= 2; lane++)
        {
            double offset = lane * span / 2 + bias;
            Km bend = new(middle.X - dy * offset, middle.Y + dx * offset);
            double cost = Cost(start, bend) + Cost(bend, end);
            if (cost >= min) continue;
            best = bend;
            min = cost;
        }
        return best is Km via ? [MapDistance.Wrap(via)] : [];

        double Cost(Km a, Km b)
        {
            double sum = 0;
            for (int i = 1; i <= 4; i++)
            {
                Km p = MapDistance.Wrap(a.Approach(b, i * .25));
                if (!WorldLand.Contains(p)) return double.PositiveInfinity;
                var local = GroundAt(p);
                double speed = terrain?.Rate(p, local, FormationRole.Mechanized) ?? 1;
                sum += local is not null && !local.Walkable(p) ? 12 : 1 / Math.Max(.01, speed);
            }
            return sum * a.Distance(b);
        }
    }

    internal void EditPath(IEnumerable<int> ids, bool trim)
    {
        foreach (int id in ids)
        {
            var unit = units[id];
            if (unit.Strength <= 0 || trim && (!unit.Manual || unit.Pins.Count == 0 || unit.RemoveLastPin())) continue;
            if (unit.Position == unit.Destination && unit.Route.Count == 0 && unit.Pins.Count == 0) continue;
            ClearRoute(unit, MassOrder.Stop);
            unit.Manual = true;
        }
    }
}
