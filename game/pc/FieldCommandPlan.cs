namespace SilentCorridor;

internal enum FieldPhaseStatus { Draft, Running, Complete, Interrupted }

internal sealed class FieldPlanBranch
{
    public int Recipient { get; set; }
    public List<Km> Waypoints { get; set; } = [];
    public bool GuardOnArrival { get; set; }
    public Dictionary<int, int> Pending { get; set; } = [];
    public int Arrived { get; set; }
    public int Interrupted { get; set; }
}

internal sealed class FieldPlanPhase
{
    public FieldPhaseStatus Status { get; set; }
    public List<FieldPlanBranch> Branches { get; set; } = [];
}

internal sealed class FieldCommandPlan
{
    public int Owner { get; set; }
    public List<FieldPlanPhase> Phases { get; set; } = [];
}

internal sealed partial class FieldBattle
{
    public static bool CanPlan(int seat) => (uint)seat < Campaign.Seats.Length && Campaign.Seats[seat].Grade is "军" or "师";

    public FieldCommandPlan? FindPlan(int owner) => State.CommandPlans.FirstOrDefault(plan => plan.Owner == owner);

    public FieldCommandPlan OpenPlan(int owner)
    {
        if (!CanPlan(owner)) throw new ArgumentOutOfRangeException(nameof(owner));
        if (FindPlan(owner) is { } plan) return plan;
        plan = new() { Owner = owner, Phases = [new()] };
        State.CommandPlans.Add(plan);
        return plan;
    }

    private static bool MapPoint(Km point) => double.IsFinite(point.X) && double.IsFinite(point.Y) &&
        point.Y >= MapDistance.WorldTopLeft.Y && point.Y <= MapDistance.WorldBottomRight.Y;

    private static bool MayAssign(FieldCommandPlan plan, int recipient) =>
        (uint)recipient < Campaign.Seats.Length && Campaign.Seats[recipient].Parent == plan.Owner;

    private void ValidateCommandPlans()
    {
        if (State.CommandPlans is null || State.CommandPlans.Select(plan => plan.Owner).Distinct().Count() != State.CommandPlans.Count ||
            State.CommandPlans.Any(plan => !CanPlan(plan.Owner) || plan.Phases is not { Count: > 0 } ||
                plan.Phases.Any(phase => phase.Branches is null ||
                    phase.Branches.Select(branch => branch.Recipient).Distinct().Count() != phase.Branches.Count ||
                    phase.Branches.Any(branch => !MayAssign(plan, branch.Recipient) ||
                        branch.Waypoints is null || !branch.Waypoints.All(MapPoint) || branch.Pending is null ||
                        branch.Pending.Keys.Any(id => !units.ContainsKey(id) || !Campaign.IsWithin(branch.Recipient, id))))))
            throw new System.IO.InvalidDataException("指挥方案存档数据无效。");
    }

    public bool CanStartPhase(FieldCommandPlan plan, int index) =>
        !Finished && (uint)index < plan.Phases.Count && plan.Phases[index] is { Status: FieldPhaseStatus.Draft } step &&
        step.Branches.Any(branch => branch.Waypoints.Count > 0) &&
        !plan.Phases.Take(index).Any(phase => phase.Status is FieldPhaseStatus.Draft or FieldPhaseStatus.Running);

    public bool StartPhase(FieldCommandPlan plan, int index)
    {
        if (!CanStartPhase(plan, index)) return false;
        var phase = plan.Phases[index];
        var busy = State.CommandPlans.SelectMany(item => item.Phases).Where(item => item.Status == FieldPhaseStatus.Running)
            .SelectMany(item => item.Branches).SelectMany(branch => branch.Pending)
            .Where(entry => units[entry.Key].Active && units[entry.Key].OrderRevision == entry.Value)
            .Select(entry => entry.Key).ToHashSet();
        var prepared = new List<(FieldPlanBranch Branch, FieldUnit Unit, List<Km> Route)>();
        var failures = new Dictionary<FieldPlanBranch, int>();
        foreach (var branch in phase.Branches.Where(branch => branch.Waypoints.Count > 0))
        {
            if (!MayAssign(plan, branch.Recipient) || !branch.Waypoints.All(MapPoint)) return false;
            var group = Group(branch.Recipient).ToArray();
            if (group.Any(unit => busy.Contains(unit.Id))) return false;
            int width = (int)Math.Ceiling(Math.Sqrt(group.Length));
            for (int member = 0; member < group.Length; member++)
            {
                var unit = group[member];
                var route = new List<Km>();
                Km start = unit.Position;
                foreach (Km point in branch.Waypoints)
                {
                    var segment = Plan(start, FormationSlot(point, member, width));
                    if (segment.Count == 0) { route.Clear(); break; }
                    route.AddRange(segment);
                    start = segment[^1];
                }
                if (route.Count != 0) prepared.Add((branch, unit, route));
                else failures[branch] = failures.GetValueOrDefault(branch) + 1;
            }
            if (group.Length == 0) failures[branch] = 1;
        }
        if (prepared.Count == 0) return false;
        foreach (var entry in prepared)
        {
            InstallMove(entry.Unit, entry.Route, entry.Branch.Waypoints, false);
            entry.Branch.Pending.Add(entry.Unit.Id, entry.Unit.OrderRevision);
        }
        foreach (var (branch, count) in failures) branch.Interrupted += count;
        phase.Status = FieldPhaseStatus.Running;
        return true;
    }

    public void CancelPhase(FieldPlanPhase phase)
    {
        if (phase.Status != FieldPhaseStatus.Running) return;
        foreach (var branch in phase.Branches)
        {
            foreach (var (id, revision) in branch.Pending)
            {
                var unit = units[id];
                if (unit.Active && unit.OrderRevision == revision) Set(unit, FieldOrder.Idle);
            }
            branch.Interrupted += branch.Pending.Count;
            branch.Pending.Clear();
        }
        phase.Status = FieldPhaseStatus.Interrupted;
    }

    private void UpdateCommandPlans()
    {
        foreach (var phase in State.CommandPlans.SelectMany(plan => plan.Phases).Where(phase => phase.Status == FieldPhaseStatus.Running))
        {
            foreach (var branch in phase.Branches)
            foreach (var (id, revision) in branch.Pending.ToArray())
            {
                var unit = units[id];
                if (!unit.Active || unit.OrderRevision != revision) branch.Interrupted++;
                else if (unit.Route.Count > 0) continue;
                else
                {
                    branch.Arrived++;
                    if (branch.GuardOnArrival) Set(unit, FieldOrder.Guard);
                }
                branch.Pending.Remove(id);
            }
            if (phase.Branches.All(branch => branch.Pending.Count == 0))
                phase.Status = phase.Branches.Any(branch => branch.Interrupted > 0)
                    ? FieldPhaseStatus.Interrupted : FieldPhaseStatus.Complete;
        }
    }
}
