namespace SilentCorridor;

internal enum FieldOrder { Idle, Move, Guard, Target, ClearArea, Assemble }
internal enum FieldReaction { ReturnFire, HoldFire, EngageNearby }
internal enum FieldLoss { Unrecorded, Evacuated, Fallen }
internal readonly record struct FieldRouteEstimate(double Km, double Gain, double Loss, int Seconds);

internal sealed class FieldUnit
{
    public int Id { get; set; }
    public int Sector { get; set; } = -1;
    public Km Position { get; set; }
    public Km Station { get; set; }
    public List<Km> Route { get; set; } = [];
    public List<Km> Waypoints { get; set; } = [];
    public List<Km> PatrolTrack { get; set; } = [];
    public FieldOrder Order { get; set; }
    public int? Target { get; set; }
    public int? TaskSector { get; set; }
    public int Readiness { get; set; } = 6;
    public int BlockedTicks { get; set; }
    public bool Stalled { get; set; }
    public FieldReaction Reaction { get; set; }
    public int? LastContactSecond { get; set; }
    public int? LastContactWith { get; set; }
    public FieldLoss Loss { get; set; }
    public int OrderRevision { get; set; }
    public bool Opposing => Id < 0;
    public bool Active => Readiness > 0;
    public bool Wounded => Readiness is > 0 and <= 2;
}

internal sealed class FieldBattleState
{
    public int Seconds { get; set; }
    public List<FieldUnit> Units { get; set; } = [];
    public int[] Held { get; set; } = [];
    public bool[] Captured { get; set; } = [];
    public List<FieldCommandPlan> CommandPlans { get; set; } = [];
}

internal readonly record struct FieldAreaStatus(int Friendly, int Opposing, int Remaining, int Held);

// These are board-game movement and contact rules on the fictional map.
internal sealed partial class FieldBattle
{
    private const double SlotSpacing = .014;
    private const double TheaterMoveRate = .012;
    private const double LocalMoveRate = .0024;
    internal const double ContactReach = .053;
    private const int HoldGoal = 20;
    private static readonly int[] Members = Enumerable.Range(0, Campaign.Seats.Length)
        .Where(id => Campaign.Seats[id].Field).ToArray();
    private static readonly int[][] Under = Enumerable.Range(0, Campaign.Seats.Length)
        .Select(leader => Members.Where(id => Campaign.IsWithin(leader, id)).ToArray()).ToArray();
    private readonly OperationScenario scenario;
    private readonly Dictionary<int, FieldUnit> units;
    private readonly TownGround[] ground;
    private readonly TownLayout[] layouts;
    private readonly FieldAreaStatus[] areas;
    private readonly Dictionary<int, Km> centers = [];
    public FieldBattleState State { get; }
    public bool AutoCommand { get; set; }
    private readonly Dictionary<int, int> manualUntil = [];
    private readonly Dictionary<int, int> autoNext = [];
    public int Deadline => scenario.Turns * Operations.SecondsPerTurn;
    public bool Won => Enumerable.Range(0, areas.Length).All(Complete);
    public bool Finished => Won || State.Seconds >= Deadline || !units.Values.Any(unit => !unit.Opposing && unit.Active);
    public IEnumerable<FieldUnit> Enemies => State.Units.Where(unit => unit.Opposing && unit.Active);

    public FieldBattle(OperationScenario scenario, FieldBattleState? saved = null)
    {
        this.scenario = scenario;
        layouts = scenario.Sectors.Select(area => area.Layout).ToArray();
        ground = layouts.Select(TownGround.For).ToArray();
        areas = new FieldAreaStatus[layouts.Length];
        State = saved ?? Create();
        if (State.Captured is null || State.Captured.Length != areas.Length) State.Captured = new bool[areas.Length];
        if (State.Units is null || State.Held?.Length != areas.Length ||
            State.Units.Select(unit => unit.Id).Distinct().Count() != State.Units.Count ||
            !Members.ToHashSet().SetEquals(State.Units.Where(unit => !unit.Opposing).Select(unit => unit.Id)) ||
            State.Units.Any(unit => unit.Opposing && (uint)unit.Sector >= areas.Length ||
                !double.IsFinite(unit.Position.X) || !double.IsFinite(unit.Position.Y) || unit.Route is null ||
                unit.Waypoints is null || unit.PatrolTrack is null))
            throw new System.IO.InvalidDataException("指挥模式的存档单位或区域数据无效。");
        units = State.Units.ToDictionary(unit => unit.Id);
        ValidateCommandPlans();
        RefreshAreas();
    }

    private FieldBattleState Create()
    {
        var state = new FieldBattleState { Held = new int[layouts.Length], Captured = new bool[layouts.Length] };
        var groups = Members.GroupBy(id => scenario.Sectors
            .Select((area, index) => (area, index))
            .Where(item => item.area.DefaultCommand >= 0 && Campaign.IsWithin(item.area.DefaultCommand, id))
            .Select(item => item.index).FirstOrDefault(-1));
        foreach (var group in groups)
        {
            int index = 0;
            foreach (int id in group)
            {
                var home = group.Key < 0 ? Campaign.Seats[id].Home :
                    layouts[group.Key].At(-425 - 40 * (index / 12), (index % 12 - 5.5) * 23);
                state.Units.Add(new() { Id = id, Position = home, Station = home });
                index++;
            }
        }
        int enemy = -1;
        for (int sector = 0; sector < layouts.Length; sector++)
        {
            if (scenario.Sectors[sector].Opponent is not { } opponent) continue;
            int columns = (int)Math.Ceiling(Math.Sqrt(opponent.Units));
            for (int i = 0; i < opponent.Units; i++)
            {
                var town = layouts[sector];
                Km place = ground[sector].NearestWalkable(
                    town.At(20 + 18 * (i / columns), (i % columns - (columns - 1) / 2.0) * 22), .05);
                state.Units.Add(new()
                {
                    Id = enemy--, Sector = sector, Position = place, Station = place,
                    Order = FieldOrder.Guard, Readiness = 3 + i % 2
                });
            }
        }
        return state;
    }

    public FieldUnit? Unit(int id) => units.GetValueOrDefault(id);
    public IEnumerable<FieldUnit> Roster(int id) => (uint)id < Under.Length
        ? Under[id].Select(member => units[member]) : [];

    public IEnumerable<FieldUnit> Group(int id) => Roster(id).Where(unit => unit.Active);

    public Km Position(int id)
    {
        if (centers.TryGetValue(id, out Km known)) return known;
        var group = Group(id).ToArray();
        if (group.Length == 0) group = Roster(id).ToArray();
        if (group.Length == 0) return Campaign.Seats[id].Home;
        Km anchor = group[0].Position;
        Km center = MapDistance.Wrap(new(group.Average(unit => MapDistance.NearestCopy(unit.Position.X, anchor.X)),
            group.Average(unit => unit.Position.Y)));
        return centers[id] = group.MinBy(unit => center.Distance(MapDistance.NearestCopy(unit.Position, center)))!.Position;
    }

    public IEnumerable<(Km Start, Km End)> ContactFront()
    {
        var seen = new HashSet<(int, int)>();
        var marked = new HashSet<(int, int)>();
        foreach (var unit in State.Units)
        {
            if (!unit.Active || !InContact(unit) || unit.LastContactWith is not int id ||
                !units.TryGetValue(id, out var other) || !other.Active || other.Opposing == unit.Opposing ||
                !seen.Add((Math.Min(unit.Id, id), Math.Max(unit.Id, id)))) continue;
            Km opposite = MapDistance.NearestCopy(other.Position, unit.Position);
            double distance = unit.Position.Distance(opposite);
            if (distance < .0001 || distance > ContactReach * 1.2) continue;
            Km center = MapDistance.Wrap(unit.Position.Approach(opposite, .5));
            if (!marked.Add(((int)Math.Floor(center.X / .018), (int)Math.Floor(center.Y / .018)))) continue;
            double tangentX = -(opposite.Y - unit.Position.Y) / distance * .012;
            double tangentY = (opposite.X - unit.Position.X) / distance * .012;
            yield return (new(center.X - tangentX, center.Y - tangentY), new(center.X + tangentX, center.Y + tangentY));
        }
    }

    public FieldAreaStatus Area(int sector) => areas[sector];
    public bool Complete(int sector)
    {
        var area = areas[sector];
        return State.Captured[sector] || Condition(sector);
    }

    private bool Condition(int sector)
    {
        var area = areas[sector];
        return scenario.Sectors[sector].Objective == OperationOrder.Defend
            ? area.Friendly > 0 && area.Opposing == 0 && area.Held >= HoldGoal
            : area.Friendly > 0 && area.Opposing == 0 && area.Remaining == 0;
    }

    public double Progress(int sector) => scenario.Sectors[sector].Objective == OperationOrder.Defend
        ? Math.Clamp(areas[sector].Held / (double)HoldGoal, 0, 1)
        : Math.Clamp(1 - areas[sector].Remaining / (double)(scenario.Sectors[sector].Opponent?.Units ?? 1), 0,
            Complete(sector) ? 1 : .95);

    public string Goal(int sector) => scenario.Sectors[sector].Objective == OperationOrder.Defend
        ? $"区内守备 {areas[sector].Held} / {HoldGoal} 秒"
        : $"区内北约 {areas[sector].Friendly} · 关联守军剩余 {areas[sector].Remaining}";

    public bool Present(int leader, int sector) => Group(leader).Any(unit => ground[sector].InZone(unit.Position));

    private TownGround? LocalSegment(Km from, Km to) =>
        ground.FirstOrDefault(tile => tile.Covers(from) && tile.Covers(to));

    private double TravelSeconds(Km from, Km to)
    {
        var local = LocalSegment(from, to);
        return local is not null ? local.SegmentCost(from, to) / LocalMoveRate : from.Distance(to) / TheaterMoveRate;
    }

    public FieldRouteEstimate Estimate(FieldUnit unit)
    {
        double length = 0, gain = 0, loss = 0, cost = 0;
        Km from = unit.Position;
        foreach (Km stop in unit.Route)
        {
            Km to = MapDistance.NearestCopy(stop, from);
            var local = LocalSegment(from, to);
            double part = from.Distance(to), rise = local is null ? 0 : local.Height(to) - local.Height(from);
            length += part;
            gain += Math.Max(0, rise);
            loss += Math.Max(0, -rise);
            cost += local is null ? part / TheaterMoveRate : local.SegmentCost(from, to) / LocalMoveRate;
            from = to;
        }
        return new(length, gain, loss, (int)Math.Ceiling(cost));
    }

    private Km RepairPoint(Km point)
    {
        var local = ground.FirstOrDefault(tile => tile.Covers(point));
        return local is null ? point : local.NearestWalkable(point, .05);
    }

    public Km FormationCenter(int leader)
    {
        var group = Group(leader).ToArray();
        if (group.Length == 0) group = Roster(leader).ToArray();
        if (group.Length == 0) return Campaign.Seats[leader].Home;
        Km anchor = group[0].Position;
        return MapDistance.Wrap(new(group.Average(unit => MapDistance.NearestCopy(unit.Position.X, anchor.X)),
            group.Average(unit => unit.Position.Y)));
    }

    private List<Km> Plan(Km start, Km destination)
    {
        Km end = RepairPoint(MapDistance.Wrap(destination));
        var local = ground.FirstOrDefault(tile => tile.Covers(end));
        if (local is not null)
        {
            Km entry = local.Covers(start) ? start : local.EntryFrom(MapDistance.NearestCopy(start, end), end);
            var path = local.Route(entry, end);
            if (path.Count > 0 && entry != start) path.Insert(0, entry);
            return path;
        }
        local = ground.FirstOrDefault(tile => tile.Covers(start));
        if (local is null) return [end];
        var departure = local.Route(start, local.EntryFrom(MapDistance.NearestCopy(end, start), start));
        if (departure.Count > 0) departure.Add(end);
        return departure;
    }

    public bool Move(int leader, Km point, bool append)
    {
        if (Finished || !double.IsFinite(point.X) || !double.IsFinite(point.Y) ||
            point.Y < MapDistance.WorldTopLeft.Y || point.Y > MapDistance.WorldBottomRight.Y) return false;
        var members = Group(leader).ToArray();
        int width = (int)Math.Ceiling(Math.Sqrt(members.Length));
        Km center = RepairPoint(point);
        int issued = 0;
        for (int i = 0; i < members.Length; i++)
        {
            var unit = members[i];
            Km slot = FormationSlot(center, i, width);
            Km start = append && unit.Route.Count > 0 ? unit.Route[^1] : unit.Position;
            var route = Plan(start, slot);
            if (route.Count == 0) continue;
            InstallMove(unit, route, [point], append);
            issued++;
        }
        return issued > 0;
    }

    private Km FormationSlot(Km point, int index, int width, double spacing = SlotSpacing) =>
        RepairPoint(new(point.X + (index % width - (width - 1) / 2.0) * spacing,
            Math.Clamp(point.Y + (index / width - (width - 1) / 2.0) * spacing,
                MapDistance.WorldTopLeft.Y, MapDistance.WorldBottomRight.Y)));

    private static void InstallMove(FieldUnit unit, IEnumerable<Km> path, IEnumerable<Km> points, bool append)
    {
        unit.Stalled = false;
        if (!append)
        {
            unit.Route.Clear();
            unit.Waypoints.Clear();
        }
        unit.Route.AddRange(path);
        unit.Waypoints.AddRange(points.Select(MapDistance.Wrap));
        unit.PatrolTrack.Clear();
        unit.Order = FieldOrder.Move;
        unit.Target = null;
        unit.TaskSector = null;
        unit.BlockedTicks = 0;
        unit.OrderRevision++;
    }

    public bool Assemble(int leader, Km point)
    {
        if (Finished) return false;
        var members = Group(leader).ToArray();
        if (members.Length == 0) return false;
        int width = (int)Math.Ceiling(Math.Sqrt(members.Length));
        Km center = RepairPoint(point);
        int issued = 0;
        for (int i = 0; i < members.Length; i++)
        {
            var unit = members[i];
            Km slot = FormationSlot(center, i, width, SlotSpacing * .8);
            var route = Plan(unit.Position, slot);
            if (route.Count == 0) continue;
            InstallMove(unit, route, [slot], false);
            unit.Order = FieldOrder.Assemble;
            issued++;
        }
        return issued > 0;
    }

    public bool SetPatrol(int leader, bool enabled)
    {
        if (Finished) return false;
        var members = Group(leader).Where(unit => enabled
            ? unit.Order == FieldOrder.Move && unit.Waypoints.Count >= 2 && unit.Route.Count > 0
            : unit.PatrolTrack.Count > 0).ToArray();
        foreach (var unit in members)
        {
            unit.PatrolTrack.Clear();
            unit.OrderRevision++;
            if (!enabled) continue;
            for (int i = unit.Route.Count - 2; i >= 0; i--) unit.PatrolTrack.Add(unit.Route[i]);
            unit.PatrolTrack.Add(unit.Position);
            unit.PatrolTrack.AddRange(unit.Route);
        }
        return members.Length > 0;
    }

    public bool Stop(int leader)
    {
        var members = Group(leader).ToArray();
        foreach (var unit in members)
        {
            unit.OrderRevision++;
            Set(unit, FieldOrder.Idle);
        }
        return members.Length > 0;
    }

    public bool Guard(int leader)
    {
        var members = Group(leader).ToArray();
        foreach (var unit in members)
        {
            unit.OrderRevision++;
            Set(unit, FieldOrder.Guard);
        }
        return members.Length > 0;
    }

    public void NoteManualOrder(int leader)
    {
        if (leader >= 0) manualUntil[leader] = State.Seconds + 20;
    }

    private bool ManualBlocked(int leader)
    {
        foreach (var entry in manualUntil)
        {
            if (entry.Value <= State.Seconds) continue;
            if (Campaign.IsWithin(leader, entry.Key) || Campaign.IsWithin(entry.Key, leader)) return true;
        }
        return false;
    }

    private void AutoCommandTick()
    {
        if (!AutoCommand || Finished) return;
        for (int sector = 0; sector < scenario.Sectors.Length; sector++)
        {
            if (Complete(sector)) continue;
            int leader = scenario.Sectors[sector].DefaultCommand;
            if (leader < 0 || ManualBlocked(leader)) continue;
            var group = Group(leader).ToArray();
            if (group.Length == 0) continue;
            var area = scenario.Sectors[sector];
            bool enemies = Enemies.Any(enemy => enemy.Sector == sector);
            if (area.Objective == OperationOrder.Defend && !enemies)
            {
                int holding = group.Count(unit => ground[sector].InZone(unit.Position));
                if (holding >= Math.Max(1, group.Length / 4))
                {
                    Guard(leader);
                    continue;
                }
            }
            if (group.Any(unit => unit.Order != FieldOrder.Idle || unit.Route.Count > 0)) continue;
            if (autoNext.TryGetValue(leader, out int next) && State.Seconds < next) continue;
            autoNext[leader] = State.Seconds + 8;
            if (area.Objective == OperationOrder.Defend)
            {
                int inside = group.Count(unit => ground[sector].InZone(unit.Position));
                if (inside >= Math.Max(1, group.Length / 4)) Guard(leader);
                else Move(leader, area.Layout.Objective, false);
            }
            else if (enemies) ClearArea(leader, sector);
            else if (!Present(leader, sector)) Move(leader, area.Layout.Objective, false);
            else Guard(leader);
        }
    }

    public bool SetReaction(int leader, FieldReaction reaction)
    {
        if (Finished) return false;
        var members = Group(leader).ToArray();
        foreach (var unit in members) unit.Reaction = reaction;
        return members.Length > 0;
    }

    public bool InContact(FieldUnit unit) =>
        unit.LastContactSecond is int second && State.Seconds - second <= 5;

    private static double ContactDistance(FieldUnit first, FieldUnit second) =>
        first.Position.Distance(MapDistance.NearestCopy(second.Position, first.Position));

    private static bool InRange(FieldUnit unit, FieldUnit contact) => ContactDistance(unit, contact) <= ContactReach;

    public double NearestDefender(int leader, int sector)
    {
        var defenders = Enemies.Where(enemy => enemy.Sector == sector).ToArray();
        if (defenders.Length == 0) return double.PositiveInfinity;
        return Group(leader).SelectMany(unit => defenders.Select(defender => ContactDistance(unit, defender)))
            .DefaultIfEmpty(double.PositiveInfinity).Min();
    }

    public double DistanceTo(int leader, int target) => units.TryGetValue(target, out var contact) && contact.Opposing && contact.Active
        ? Group(leader).Select(unit => ContactDistance(unit, contact)).DefaultIfEmpty(double.PositiveInfinity).Min()
        : double.PositiveInfinity;

    public int SectorAt(Km position)
    {
        for (int index = 0; index < ground.Length; index++)
            if (ground[index].InZone(position)) return index;
        return -1;
    }

    public bool SectorInContact(int sector) => Enemies.Any(enemy => enemy.Sector == sector && InContact(enemy));
    public int EngagedCount(int leader) => Group(leader).Count(InContact);
    public int TotalEngaged => State.Units.Count(InContact);

    public int AttackersInRange(int leader, int target) => units.TryGetValue(target, out var contact) &&
        contact.Opposing && contact.Active ? Group(leader).Count(unit => InRange(unit, contact)) : 0;

    public bool CanAttack(int leader, int target) => !Finished && AttackersInRange(leader, target) > 0;

    public bool Attack(int leader, int target)
    {
        if (Finished || !units.TryGetValue(target, out var contact) || !contact.Opposing || !contact.Active) return false;
        foreach (var unit in Group(leader))
        {
            unit.OrderRevision++;
            Set(unit, FieldOrder.Target, contact.Sector);
            unit.Target = target;
        }
        return true;
    }

    public bool CanAttackArea(int leader, int sector) => !Finished &&
        Enemies.Where(enemy => enemy.Sector == sector).Any(enemy => Group(leader).Any(unit => InRange(unit, enemy)));

    public bool ClearArea(int leader, int sector)
    {
        if (Finished || (uint)sector >= areas.Length || !Enemies.Any(enemy => enemy.Sector == sector)) return false;
        foreach (var unit in Group(leader))
        {
            unit.OrderRevision++;
            Set(unit, FieldOrder.ClearArea, sector);
        }
        return true;
    }

    private void Seek(FieldUnit unit, FieldUnit contact)
    {
        double distance = ContactDistance(unit, contact);
        if (distance <= ContactReach * 1.05) return;
        double standoff = ContactReach * .78;
        Km toward = contact.Position.Approach(unit.Position, Math.Clamp(standoff / Math.Max(distance, .001), 0, .95));
        double angle = unit.Id * 2.399963;
        double spread = ContactReach * .15;
        Km goal = RepairPoint(new Km(toward.X + Math.Cos(angle) * spread, toward.Y + Math.Sin(angle) * spread));
        var route = Plan(unit.Position, goal);
        if (route.Count == 0) return;
        unit.Route.Clear();
        unit.Route.AddRange(route);
        unit.BlockedTicks = 0;
    }

    private static void Set(FieldUnit unit, FieldOrder order, int? sector = null)
    {
        unit.Stalled = false;
        unit.Order = order;
        unit.Route.Clear();
        unit.Waypoints.Clear();
        unit.PatrolTrack.Clear();
        unit.Target = null;
        unit.TaskSector = sector;
        unit.Station = unit.Position;
        unit.BlockedTicks = 0;
    }

    public void Advance(int steps)
    {
        for (int i = 0; i < steps && !Finished; i++) Tick();
    }

    private void Tick()
    {
        State.Seconds++;
        bool pulse = State.Seconds % 3 == 0;
        if (pulse) AutoCommandTick();
        var friendly = State.Units.Where(unit => !unit.Opposing && unit.Active).ToArray();
        var enemies = Enemies.ToArray();
        var enemySectors = enemies.Select(unit => unit.Sector).ToHashSet();
        var enemyIds = enemies.Select(unit => unit.Id).ToHashSet();
        var movingOrder = friendly.Concat(enemies).ToArray();
        var traffic = new FieldTraffic(movingOrder);
        var contacts = pulse ? new Dictionary<FieldUnit, FieldUnit>() : null;
        for (int index = 0; index < movingOrder.Length; index++)
        {
            var unit = movingOrder[(index + State.Seconds) % movingOrder.Length];
            if (unit.Order == FieldOrder.ClearArea && !enemySectors.Contains(unit.TaskSector ?? -1))
            {
                Set(unit, FieldOrder.Idle);
                continue;
            }
            if (unit.Order == FieldOrder.Target && (unit.Target is not int targetId || !enemyIds.Contains(targetId)))
            {
                Set(unit, FieldOrder.Idle);
                continue;
            }
            if (unit.Route.Count > 0)
            {
                AdvanceRoute(unit, traffic);
                continue;
            }

            if (unit.Order == FieldOrder.Idle) continue;
            var opposition = unit.Opposing ? friendly : enemies;
            FieldUnit? contact = unit.Order == FieldOrder.Target && unit.Target is int id
                ? units.GetValueOrDefault(id) : opposition.Where(other => unit.TaskSector is null || other.Sector == unit.TaskSector)
                    .MinBy(other => ContactDistance(unit, other));
            if (contact is { Active: false })
            {
                Set(unit, FieldOrder.Idle);
                continue;
            }
            if (contact is null)
            {
                if (unit.Order is FieldOrder.ClearArea or FieldOrder.Target) Set(unit, FieldOrder.Idle);
                continue;
            }
            double distance = ContactDistance(unit, contact);
            if (distance <= ContactReach && pulse) contacts!.Add(unit, contact);
            else if (distance > ContactReach && unit.Opposing && distance < .19 && unit.Position.Distance(unit.Station) < .10)
                MoveToward(unit, contact.Position, traffic, 1, out _);
            else if (distance > ContactReach && !unit.Opposing && unit.Order is FieldOrder.Target or FieldOrder.ClearArea && pulse)
                Seek(unit, contact);
        }
        if (contacts is not null) ResolveContacts(friendly, enemies, contacts);
        centers.Clear();
        RefreshAreas(true);
        UpdateCommandPlans();
    }

    private void ResolveContacts(FieldUnit[] friendly, FieldUnit[] enemies, Dictionary<FieldUnit, FieldUnit> contacts)
    {
        foreach (var unit in friendly)
        {
            if (unit.Reaction != FieldReaction.EngageNearby || contacts.ContainsKey(unit)) continue;
            var nearby = enemies.MinBy(other => ContactDistance(unit, other));
            if (nearby is not null && InRange(unit, nearby))
                contacts.Add(unit, nearby);
        }
        foreach (var (source, target) in contacts.ToArray())
        {
            if (target.Reaction == FieldReaction.HoldFire || contacts.ContainsKey(target) ||
                !InRange(target, source)) continue;
            contacts.Add(target, source);
        }
        foreach (var (source, target) in contacts)
        {
            source.LastContactSecond = target.LastContactSecond = State.Seconds;
            source.LastContactWith = target.Id;
            target.LastContactWith = source.Id;
        }
        foreach (var effect in contacts.Values.GroupBy(unit => unit))
            ApplyContactLoss(effect.Key, effect.Count());
    }

    internal static void ApplyContactLoss(FieldUnit unit, int points)
    {
        if (!unit.Active || points <= 0) return;
        int remaining = unit.Readiness - points;
        unit.Readiness = Math.Max(0, remaining);
        if (remaining > 0) return;
        unit.Loss = remaining == 0 ? FieldLoss.Evacuated : FieldLoss.Fallen;
        Set(unit, FieldOrder.Idle);
    }

    private bool SnapWalkable(FieldUnit unit, FieldTraffic traffic)
    {
        var local = ground.FirstOrDefault(tile => tile.Covers(unit.Position));
        if (local is null || local.Walkable(unit.Position)) return false;
        Km safe = local.NearestWalkable(unit.Position, .02, 1.0);
        if (safe.Distance(unit.Position) < .0005) return false;
        traffic.Relocate(unit, safe);
        unit.BlockedTicks = 0;
        return true;
    }

    private bool Nudge(FieldUnit unit, Km target, FieldTraffic traffic)
    {
        target = MapDistance.NearestCopy(target, unit.Position);
        double distance = unit.Position.Distance(target);
        if (distance < .0002) return false;
        Km step = unit.Position.Approach(target, Math.Min(.004, distance * .5));
        var local = ground.FirstOrDefault(tile => tile.Covers(step)) ?? ground.FirstOrDefault(tile => tile.Covers(unit.Position));
        if (local is not null)
        {
            step = local.NearestWalkable(step, .008, 1.0);
            if (!local.WalkableSegment(unit.Position, step))
            {
                Km escape = local.NearestWalkable(unit.Position, .01, 1.0);
                if (escape.Distance(unit.Position) < .0005) return false;
                traffic.Relocate(unit, escape);
                unit.BlockedTicks = 0;
                return true;
            }
        }
        if (step.Distance(unit.Position) < .0003) return false;
        traffic.Relocate(unit, step);
        unit.BlockedTicks = 0;
        return true;
    }

    private void AdvanceRoute(FieldUnit unit, FieldTraffic traffic)
    {
        double budget = 1;
        while (budget > .00001 && unit.Route.Count > 0)
        {
            if (unit.BlockedTicks >= 2) SnapWalkable(unit, traffic);
            Km target = unit.Route[0];
            if (MoveToward(unit, target, traffic, budget, out double spent))
            {
                unit.Route.RemoveAt(0);
                budget -= spent;
                continue;
            }
            if (unit.BlockedTicks >= 6 && (unit.BlockedTicks - 6) % 6 == 0)
            {
                int lookAhead = Math.Min(3, unit.Route.Count - 1);
                Km rejoin = unit.Route[lookAhead];
                var local = LocalSegment(unit.Position, rejoin);
                if (local is not null && unit.Position.Distance(rejoin) >= .006)
                {
                    var detour = local.Route(unit.Position, rejoin, (a, b) => traffic.CanPass(unit, a, b));
                    if (detour.Count == 0) detour = local.Route(unit.Position, rejoin);
                    if (detour.Count > 0 && detour[^1].Distance(rejoin) < .000001 && detour[0] != target)
                    {
                        unit.Route.RemoveRange(0, lookAhead + 1);
                        unit.Route.InsertRange(0, detour);
                    }
                }
            }
            double settle = unit.Order == FieldOrder.Assemble ? .02 : .006;
            if (unit.Route.Count == 1 && unit.BlockedTicks >= 8 &&
                unit.Position.Distance(MapDistance.NearestCopy(target, unit.Position)) <= settle)
            {
                unit.Route.Clear();
                if (unit.Order == FieldOrder.Assemble) Set(unit, FieldOrder.Guard);
                else if (unit.Order is not (FieldOrder.Target or FieldOrder.ClearArea)) Set(unit, FieldOrder.Idle);
                return;
            }
            if (unit.BlockedTicks >= 8 && Nudge(unit, target, traffic)) return;
            if (unit.BlockedTicks >= 16 && SnapWalkable(unit, traffic)) return;
            break;
        }
        if (unit.Route.Count > 0) return;
        if (unit.Order == FieldOrder.Assemble)
        {
            Set(unit, FieldOrder.Guard);
            return;
        }
        if (unit.Order is FieldOrder.Target or FieldOrder.ClearArea) return;
        if (unit.PatrolTrack.Count == 0) Set(unit, FieldOrder.Idle);
        else unit.Route.AddRange(unit.PatrolTrack);
    }

    private bool MoveToward(FieldUnit unit, Km target, FieldTraffic traffic, double budget, out double spent)
    {
        spent = 0;
        target = MapDistance.NearestCopy(target, unit.Position);
        double distance = unit.Position.Distance(target);
        if (distance < .000001) return true;
        double cost = TravelSeconds(unit.Position, target);
        Km desired = unit.Position.Approach(target, Math.Min(1, budget / cost));
        int direction = unit.Id % 2 == 0 ? 1 : -1;
        Km delta = new(desired.X - unit.Position.X, desired.Y - unit.Position.Y);
        double sideways = distance < .006 && unit.Route.Count == 1 ? 0 : distance < .006 ? .45 : 1;
        bool finalLeg = unit.Route.Count == 1;
        double separation = finalLeg && distance <= .02 ? FieldTraffic.Separation * .55 : FieldTraffic.Separation;
        Km[] candidates =
        [
            desired,
            new(desired.X - direction * delta.Y * sideways, desired.Y + direction * delta.X * sideways),
            new(desired.X + direction * delta.Y * sideways, desired.Y - direction * delta.X * sideways),
            new(desired.X - direction * delta.Y, desired.Y + direction * delta.X),
            new(desired.X + direction * delta.Y, desired.Y - direction * delta.X)
        ];
        for (int attempt = 0; attempt < 2; attempt++)
        {
            if (attempt == 1 && unit.BlockedTicks < 3) break;
            double limit = attempt == 0 ? separation : separation * .6;
            foreach (var candidate in candidates)
            {
                double stepCost = TravelSeconds(unit.Position, candidate);
                Km next = MapDistance.Wrap(stepCost > budget + 1e-8 ? unit.Position.Approach(candidate, budget / stepCost) : candidate);
                if (!traffic.CanMove(unit, next, limit)) continue;
                var local = ground.FirstOrDefault(tile => tile.Covers(next));
                if (local is not null && (!local.Walkable(next) ||
                    local.Walkable(unit.Position) && !local.WalkableSegment(unit.Position, next))) continue;
                spent = Math.Min(stepCost, budget);
                traffic.Relocate(unit, next);
                unit.BlockedTicks = 0;
                return next.Distance(MapDistance.Wrap(target)) < .000001;
            }
        }
        unit.BlockedTicks++;
        return false;
    }

    private void RefreshAreas(bool tick = false)
    {
        for (int index = 0; index < areas.Length; index++)
        {
            int friendly = 0, opposing = 0, remaining = 0, guards = 0;
            foreach (var unit in State.Units)
            {
                if (!unit.Active) continue;
                if (unit.Opposing && unit.Sector == index) remaining++;
                if (!ground[index].InZone(unit.Position)) continue;
                if (unit.Opposing) opposing++;
                else
                {
                    friendly++;
                    if (unit.Order == FieldOrder.Guard) guards++;
                }
            }
            if (tick)
                State.Held[index] = guards > 0 && opposing == 0 ? Math.Min(HoldGoal, State.Held[index] + 1) : 0;
            areas[index] = new(friendly, opposing, remaining, State.Held[index]);
            if (!State.Captured[index] && Condition(index)) State.Captured[index] = true;
        }
    }
}
