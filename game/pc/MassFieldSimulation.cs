using System.Diagnostics;
using System.IO;

namespace SilentCorridor;

internal sealed partial class MassFieldSimulation
{
    public const int PerSide = MassRoster.SoldiersPerSide;
    public const int BattalionSize = 500;
    public const int BattalionsPerSide = PerSide / BattalionSize;
    public const int CurrentReportSeconds = 5;
    private const int ReportMemorySeconds = 180;
    private const int Slots = 2 * BattalionsPerSide;
    private const int AutoStagingRows = 6;
    private const double MoveKmPerSecond = .0018;
    private const double FireCellKm = FieldBattle.ContactReach;
    private const double Spacing = FieldTraffic.Separation;
    private const double RallySpacing = .004;
    private static readonly Km[] SquadPoints = Scatter(MassRoster.SoldiersPerSquad, .032, .023, 141);
    private static readonly Km[] PlatoonPoints = Scatter(BattalionSize / 10, .093, .061, 327);
    private static readonly Km[] Neighborhoods =
    [
        new(-.032, -.159), new(.076, -.099), new(-.151, -.069), new(.179, -.032), new(-.087, .035),
        new(.021, .087), new(.122, .149), new(-.181, .161), new(.207, .212), new(-.083, .242)
    ];

    private readonly MassEntity[] units = new MassEntity[PerSide * 2];
    private readonly TownGround[] grounds = TownLayouts.All.Select(TownGround.For).ToArray();
    private readonly Dictionary<(byte Side, int X, int Y), List<MassEntity>> engagement = [];
    private readonly bool[] engagedBattalions = new bool[Slots];
    private readonly Dictionary<(int X, int Y), List<MassEntity>> townTraffic = [];
    private readonly Stack<List<MassEntity>> engagementBuckets = [];
    private readonly Stack<List<MassEntity>> trafficBuckets = [];
    private readonly MassBattalion[] battalions = new MassBattalion[Slots];
    private readonly bool[] manualMovement = new bool[Slots];
    private readonly bool[] nearTown = new bool[Slots];
    private readonly MassContact?[] reports = new MassContact?[Slots];
    private readonly HashSet<(int Slot, int X, int Y)> scoutCells = [];
    private readonly HashSet<(int Target, int Source)> reportedContacts = [];
    private int reroutes;
    private readonly Dictionary<(int X, int Y), (Km Start, Km End)> contactFront = [];
    public IEnumerable<(Km Start, Km End)> ContactFront => contactFront.Values;

    private readonly CampaignFormationProfile[] divisionProfiles;
    private readonly Km[,,] automaticDestinations;
    private readonly CampaignTerrain? terrain;

    public CampaignFormationProfile? FormationProfile(int side, int battalion) => terrain is null ? null :
        divisionProfiles[side * MassRoster.Divisions + battalion /
            (MassRoster.BrigadesPerDivision * MassRoster.BattalionsPerBrigade)];

    public (string Surface, double Height, double? Exposure) InspectTerrain(Km position) =>
        terrain?.Inspect(position, GroundAt(MapDistance.Wrap(position))) ?? ("开阔地", Terrain.Elevation(position), 1d);

    internal CampaignDispatch? Dispatches { get; private set; }

    internal CampaignDispatch Connect(MassRoster roster, int seat, bool initialReport = true)
    {
        if (Dispatches is null)
        {
            Dispatches = new(roster, this);
            if (initialReport) Observe();
        }
        Dispatches.Seat = seat;
        return Dispatches;
    }

    public int Ticks { get; private set; }
    public int Seconds => Ticks;
    public int Contacts { get; private set; }
    private readonly int[] losses = new int[2];
    internal int EnemyLosses => losses[1 - (int)PlayerSide];
    public int FullDetail { get; private set; }
    public int ShoreStops { get; private set; }
    public IReadOnlyList<MassEntity> Units => units;
    public IReadOnlyList<MassBattalion> Battalions => battalions;
    public MassObjective[] Objectives { get; }
    public MassSide PlayerSide { get; set; }
    public bool AutoCommand { get; set; }
    public MassSide? Winner { get; private set; }

    public MassFieldSimulation(OperationScenario? scenario = null, bool freePlay = false)
    {
        FreePlay = freePlay;
        if (scenario is not null)
        {
            var catalog = CampaignCatalog.Instance;
            terrain = new(catalog);
            divisionProfiles = Enum.GetValues<MassSide>().SelectMany(side => Enumerable.Range(0, MassRoster.Divisions)
                .Select(division => catalog.Formation(side, division))).ToArray();
        }
        else divisionProfiles = [];
        Objectives = scenario?.Sectors.Select(area => new MassObjective
        {
            Name = area.Name,
            Position = area.Layout.Center,
            Outline = TownGround.For(area.Layout).Zone.ToArray()
        }).ToArray() ?? [];
        automaticDestinations = FreePlay ? new Km[0,0,0] : BuildAutomaticDestinations();
        for (int id = 0; id < units.Length; id++)
        {
            byte side = (byte)(id / PerSide);
            int slot = id / BattalionSize, battalion = slot % BattalionsPerSide, local = id % BattalionSize;
            Km formation = Deployment(side, battalion);
            var offset = NeighborhoodPoint(local);
            if (side == (byte)MassSide.Nato) offset = offset with { X = -offset.X };
            var position = new Km(formation.X + offset.X, formation.Y + offset.Y);
            var town = GroundAt(position);
            if (town is not null) position = town.NearestWalkable(position);
            int company = local / MassRoster.SlotsPerCompany;
            int slotInPlatoon = local % MassRoster.SlotsPerPlatoon;
            var layout = CampaignSlot.For(FormationProfile(side, battalion)?.CompanyDuties[company] ?? PersonnelDuty.Infantry,
                slotInPlatoon);
            units[id] = new MassEntity
            {
                Id = id, Side = side, Battalion = battalion,
                Company = company, Platoon = local % MassRoster.SlotsPerCompany / MassRoster.SlotsPerPlatoon,
                Squad = slotInPlatoon / MassRoster.SoldiersPerSquad,
                Duty = layout.Duty, Personnel = layout.Personnel, CrewOffset = layout.CrewOffset,
                Strength = layout.Personnel > 0 ? 1 : 0,
                Scouting = layout.Duty == PersonnelDuty.Recon && local % MassRoster.SlotsPerCompany == 0,
                Position = position, Destination = position
            };
        }
        Recount();
        Observe();
        ResolveObjectives(0);
    }

    private Km Deployment(byte side, int battalion)
    {
        if (FreePlay)
        {
            // Distribute the ten groups across the fictional map independently of mission sites.
            int group = battalion / 20, local = battalion % 20;
            double x = 100 + Math.Sin(group * 1.7) * 14;
            return new(x + (side == 0 ? -1 : 1) * (.55 + local % 5 * 1.35),
                24 + group * 16.5 + (local / 5 - 1.5) * 1.25);
        }
        if (Objectives.Length == 0)
            return new(86 + side * 32 + (battalion % 10) * .45, 10 + battalion * .9);

        int sector = battalion % Objectives.Length;
        int rank = battalion / Objectives.Length;
        var town = Objectives[sector].Position;
        int stagger = (rank + 1) / 2 * (rank % 2 == 0 ? -1 : 1);
        double depth = rank < 4 ? .36 + rank * .55 : 3.1 + (rank % 9) * 1.2;
        double lateral = rank < 4 ? stagger * .19 : stagger * .37;
        return new(town.X + (side == 0 ? -depth : depth), town.Y + lateral);
    }

    public void Run(int ticks)
    {
        for (int i = 0; i < ticks; i++)
        {
            Ticks++;
            Dispatches?.Step();
            ShoreStops = 0;
            if (FreePlay) FreeMovement();
            else if (Ticks % 30 == 1) Command();
            bool pulse = Ticks % 5 == 0;
            RecycleBuckets(townTraffic, trafficBuckets);
            FullDetail = 0;
            reroutes = 0;
            for (int slot = 0; slot < Slots; slot++)
            {
                var battalion = battalions[slot];
                nearTown[slot] = false;
                foreach (var town in TownLayouts.All)
                {
                    // The margin covers the longest movement step before the next recount.
                    if (!battalion.Intersects(town.Center, .46, .46)) continue;
                    nearTown[slot] = true;
                    break;
                }
                if (!nearTown[slot]) continue;
                for (int id = slot * BattalionSize; id < (slot + 1) * BattalionSize; id++)
                {
                    var unit = units[id];
                    if (unit.Strength <= 0) continue;
                    unit.Ground = GroundAt(unit.Position);
                    if (unit.Ground is null) continue;
                    FullDetail++;
                    AddToTownTraffic(unit);
                }
            }

            // Alternate the update order so the same side does not always move through a gap first.
            bool forward = (Ticks & 1) == 0;
            for (int index = 0; index < Slots; index++)
            {
                int slot = forward ? index : Slots - 1 - index;
                if (battalions[slot].Count == 0) continue;
                bool town = nearTown[slot], scanAll = town || manualMovement[slot];
                int start = slot * BattalionSize, end = start + BattalionSize;
                int first = forward ? start : end - 1;
                int step = forward ? 1 : -1;
                if (!scanAll)
                {
                    // Jump directly to this second's quarter of the remote units.
                    first += step * ((-step * (first + Ticks)) & 3);
                    step *= 4;
                }
                for (int id = first; id >= start && id < end; id += step)
                {
                    var unit = units[id];
                    if (unit.Strength <= 0) continue;
                    bool detailed = town && unit.Ground is not null || unit.Manual;
                    if (scanAll && !detailed && ((Ticks + id) & 3) != 0) continue;
                    Move(unit, detailed ? 1 : 4, town);
                }
            }

            Recount();
            if (pulse)
            {
                Observe();
                BuildEngagement();
                int before = EnemyLosses;
                if (ResolveContacts()) Recount();
                if (EnemyLosses > before && Dispatches is { Seat: >= 0 } desk)
                    desk.Record(desk.Seat, $"敌军减员 +{EnemyLosses - before:N0} 人 · 累计 {EnemyLosses:N0} 人");
                ResolveObjectives(5);
            }
        }
    }

    private TownGround? GroundAt(Km position)
    {
        foreach (var ground in grounds)
            if (ground.Covers(position)) return ground;
        return null;
    }

    private void Move(MassEntity unit, int seconds, bool mayEnterTown)
    {
        if (unit.Position == unit.Destination && unit.Route.Count == 0) return;
        Km end = unit.Route.Count == 0 ? unit.Destination : unit.Route[0];
        Km target = MapDistance.NearestCopy(end, unit.Position);
        double distance = unit.Position.Distance(target);
        var town = mayEnterTown ? unit.Ground : null;
        double speed = terrain?.Rate(unit.Position, town, unit.IsTank ? FormationRole.Armor : FormationRole.Mechanized) ?? 1;
        double stride = MoveKmPerSecond * seconds * speed;
        Km next = distance <= stride ? target : unit.Position.Approach(target, stride / distance);
        if (!WorldLand.Contains(next))
        {
            ClearRoute(unit, MassOrder.Stop);
            if (unit.Side == (byte)PlayerSide) ShoreStops++;
            return;
        }
        if (distance < .0001)
        {
            if (unit.Route.Count > 0) unit.PassNode();
            else unit.Position = end;
            return;
        }

        var ground = mayEnterTown ? town ?? GroundAt(next) : null;
        if (ground is not null)
        {
            if (!MoveInTown(unit, ground, next, Math.Min(stride, distance))) return;
        }
        else unit.Position = MapDistance.Wrap(next);

        if (unit.Route.Count > 0 && unit.Position.Distance(end) < .001)
            unit.PassNode();
    }

    private bool MoveInTown(MassEntity unit, TownGround ground, Km next, double stride)
    {
        Km start = unit.Position;
        if (Passes(next)) { Relocate(next); return true; }
        if (unit.Route.Count == 0 && start.Distance(unit.Destination) <= Spacing &&
            ground.WalkableSegment(start, next))
        {
            unit.Destination = start;
            return false;
        }
        if (reroutes < 30 && (Ticks + unit.Id) % 11 == 0 &&
            !ground.WalkableSegment(start, next))
        {
            reroutes++;
            Km goal = unit.Route.Count > 0 ? unit.Route[0] : unit.Destination;
            Km entry = ground.Covers(goal) ? goal : ground.EntryFrom(goal, start);
            var detour = ground.Route(start, entry);
            if (detour.Count > 0 && detour[^1] == goal) detour.RemoveAt(detour.Count - 1);
            if (detour.Count > 0)
            {
                unit.EditRoute.InsertRange(0, detour);
                return false;
            }
        }
        double angle = Math.Atan2(next.Y - start.Y, next.X - start.X);
        int direction = unit.Id % 2 == 0 ? -1 : 1;
        for (int offset = 1; offset <= 4; offset++)
        {
            double rotated = angle + direction * ((offset + 1) / 2) * (Math.PI / 4);
            direction = -direction;
            var candidate = new Km(start.X + Math.Cos(rotated) * stride, start.Y + Math.Sin(rotated) * stride);
            if (!Passes(candidate)) continue;
            Relocate(candidate);
            return true;
        }
        return false;

        bool Passes(Km candidate) => ground.WalkableSegment(start, candidate) &&
            SpaceAvailable(unit, start, candidate);

        void Relocate(Km at)
        {
            if (unit.Ground is not null) townTraffic[Cell(unit.Position, Spacing)].Remove(unit);
            unit.Position = at;
            unit.Ground = ground.Covers(at) ? ground : null;
            if (unit.Ground is not null) AddToTownTraffic(unit);
        }
    }

    private void AddToTownTraffic(MassEntity unit)
    {
        var key = Cell(unit.Position, Spacing);
        if (!townTraffic.TryGetValue(key, out var group))
            townTraffic[key] = group = trafficBuckets.TryPop(out var reused) ? reused : [];
        group.Add(unit);
    }

    private bool SpaceAvailable(MassEntity unit, Km from, Km candidate)
    {
        var first = Cell(new(Math.Min(from.X, candidate.X) - Spacing, Math.Min(from.Y, candidate.Y) - Spacing), Spacing);
        var last = Cell(new(Math.Max(from.X, candidate.X) + Spacing, Math.Max(from.Y, candidate.Y) + Spacing), Spacing);
        for (int y = first.Y; y <= last.Y; y++)
        for (int x = first.X; x <= last.X; x++)
        {
            if (!townTraffic.TryGetValue((x, y), out var bucket)) continue;
            foreach (var other in bucket)
            {
                if (other == unit || other.Strength <= 0) continue;
                double initial = other.Position.Distance(from);
                if (other.Position.Distance(candidate) < Math.Min(Spacing, initial) - .00001 ||
                    other.Position.Distance(from.Approach(candidate, .5)) < Math.Min(Spacing, initial) - .00001)
                    return false;
            }
        }
        return true;
    }

    private void Command()
    {
        if (Objectives.Length == 0) return;
        var (occupiedStart, occupiedEnd) = Dispatches?.Occupied ?? (0, 0);
        foreach (var unit in units)
        {
            if (unit.Strength <= 0 || unit.Manual || unit.Duty == PersonnelDuty.Support ||
                unit.Side == (byte)PlayerSide && (!AutoCommand || unit.Id >= occupiedStart && unit.Id < occupiedEnd)) continue;
            int column = unit.Battalion / Objectives.Length % AutoStagingRows * Objectives.Length + unit.Battalion % Objectives.Length;
            Km destination = automaticDestinations[unit.Side, column, unit.Id % BattalionSize];
            if (unit.Destination == destination) continue;
            SetRoute(unit, destination, false, MassOrder.Move, manual: false);
        }
    }

    private Km[,,] BuildAutomaticDestinations()
    {
        var points = new Km[2, Objectives.Length * AutoStagingRows, BattalionSize];
        for (int side = 0; side < 2; side++)
        for (int row = 0; row < AutoStagingRows; row++)
        for (int sector = 0; sector < Objectives.Length; sector++)
        for (int local = 0; local < BattalionSize; local++)
        {
            Km center = Objectives[sector].Position;
            Km offset = NeighborhoodPoint(local);
            Km destination = new(center.X + (side == 0 ? -.03 : .03) + offset.X,
                center.Y + offset.Y + (row - (AutoStagingRows - 1) / 2d) * .11);
            points[side, row * Objectives.Length + sector, local] = GroundAt(destination)?.NearestWalkable(destination) ?? destination;
        }
        return points;
    }

    public bool SetEntitiesDestination(IEnumerable<int> ids, Km destination, bool append = false, bool manual = true)
    {
        destination = MapDistance.Wrap(destination);
        if (!WorldLand.Contains(destination)) return false;
        var members = ids as int[] ?? ids.ToArray();
        var plans = PlanBranches(members, destination, append);
        foreach (int id in members)
        {
            var unit = units[id];
            if (unit.Strength <= 0) continue;
            var branch = plans[id / MassRoster.SlotsPerPlatoon];
            var offset = branch.Offset(unit);
            Km position = MapDistance.Wrap(new(destination.X + offset.X, destination.Y + offset.Y));
            while (!WorldLand.Contains(position) && offset.Distance(default) > .002)
            {
                offset = new(offset.X / 2, offset.Y / 2);
                position = MapDistance.Wrap(new(destination.X + offset.X, destination.Y + offset.Y));
            }
            if (!WorldLand.Contains(position)) position = destination;
            var ground = GroundAt(position);
            if (ground is not null)
            {
                position = ground.NearestWalkable(position);
                if (!ground.Walkable(position)) position = unit.Position;
            }
            // A first Shift-click starts a manual route even while auto-command is moving.
            bool extend = append && unit.Manual && unit.Order != MassOrder.Rally &&
                (unit.Route.Count != 0 || unit.Position != unit.Destination);
            if (extend && unit.Pins.Count == 0) unit.AddPin(unit.Destination, unit.Destination);
            SetRoute(unit, position, extend, MassOrder.Move, manual, plotLocal: false, branch: branch);
            if (manual) unit.AddPin(position, destination);
        }
        return true;
    }

    private static Km NeighborhoodPoint(int local)
    {
        var area = Neighborhoods[local / PlatoonPoints.Length];
        var person = PlatoonPoints[local % PlatoonPoints.Length];
        return new(area.X + person.X, area.Y + person.Y);
    }

    private static Km[] Scatter(int count, double width, double height, int seed)
    {
        var rng = new Random(seed);
        var points = new Km[count];
        for (int i = 0; i < count; i++)
        {
            Km point;
            do
            {
                point = new((rng.NextDouble() - .5) * width, (rng.NextDouble() - .5) * height);
            } while (Enumerable.Range(0, i).Any(previous => points[previous].Distance(point) < .0045));
            points[i] = point;
        }
        return points;
    }

    public void RallyEntities(IEnumerable<int> ids, Km center)
    {
        var detachments = ids.Select(id => units[id]).Where(unit => unit.Strength > 0)
            .GroupBy(unit => unit.Id / BattalionSize).ToArray();
        foreach (var detachment in detachments)
        {
            var group = detachment.ToArray();
            Km anchor = detachments.Length == 1 ? center : battalions[detachment.Key].Position;
            int columns = (int)Math.Ceiling(Math.Sqrt(group.Length));
            int rows = (group.Length + columns - 1) / columns;
            double middleColumn = (columns - 1) / 2d, middleRow = (rows - 1) / 2d;
            for (int index = 0; index < group.Length; index++)
            {
                var unit = group[index];
                Km spot = MapDistance.Wrap(new(anchor.X + (index / columns - middleRow) * RallySpacing,
                    anchor.Y + (index % columns - middleColumn) * RallySpacing));
                var ground = GroundAt(spot);
                // Leave a blocked slot vacant. Assigning it to the nearest legal
                // point could stack multiple pieces on the same doorstep.
                if (ground is not null && !ground.Walkable(spot)) spot = unit.Position;
                SetRoute(unit, spot, append: false, MassOrder.Rally, plotLocal: group.Length <= 50);
            }
        }
    }

    private void SetRoute(MassEntity unit, Km destination, bool append, MassOrder order, bool manual = true, bool plotLocal = true, BranchPath? branch = null)
    {
        if (!WorldLand.Contains(destination)) return;
        Km start = append ? unit.Destination : unit.Position;
        if (append && (unit.Route.Count == 0 || unit.Route[^1] != start || unit.Pins.Count > unit.Route.Count))
            unit.EditRoute.Add(start);
        else if (!append) unit.ClearWaypoints();
        if (branch is not null)
        {
            var local = LocalOffset(unit, branch.Members);
            foreach (var bend in branch.Bends)
            {
                Km turn = MapDistance.Wrap(new(bend.X + local.X, bend.Y + local.Y));
                if (GroundAt(turn) is { } town) turn = town.NearestWalkable(turn);
                if (WorldLand.Contains(turn) && turn != destination) unit.EditRoute.Add(turn);
            }
        }
        if (manual && plotLocal && start.Distance(destination) < 1.2 &&
            (GroundAt(start) ?? GroundAt(destination)) is { } ground && !ground.WalkableSegment(start, destination))
        {
            var route = ground.Route(start, destination);
            if (route.Count > 0) unit.EditRoute.AddRange(route);
        }
        unit.Destination = destination;
        unit.Manual = manual;
        if (manual) manualMovement[unit.Id / BattalionSize] = true;
        if (!append || unit.Order != MassOrder.Attack)
        {
            unit.Order = order;
            unit.TargetFirst = unit.TargetLast = -1;
        }
    }

    public void HoldEntities(IEnumerable<int> ids, bool defend)
    {
        foreach (int id in ids)
        {
            var unit = units[id];
            ClearRoute(unit, defend ? MassOrder.Defend : MassOrder.Stop);
            if (!defend) unit.Scouting = false;
            unit.Manual = true;
            manualMovement[unit.Id / BattalionSize] = true;
        }
    }

    private static void ClearRoute(MassEntity unit, MassOrder order)
    {
        unit.ClearWaypoints();
        unit.Destination = unit.Position;
        unit.Order = order;
        unit.TargetFirst = unit.TargetLast = -1;
    }

    public void TargetEntities(IEnumerable<int> ids, IEnumerable<int> targets)
    {
        var explicitlyTargeted = targets.ToArray();
        if (explicitlyTargeted.Length == 0) return;
        int first = explicitlyTargeted.Min(), last = explicitlyTargeted.Max();
        foreach (int id in ids)
        {
            var unit = units[id];
            if (unit.Strength <= 0 || unit.Side == units[first].Side) continue;
            if (unit.Order == MassOrder.Rally)
            {
                // Break a rally locally without assigning movement toward the target.
                var offset = SquadPoints[(unit.Id + 1) % SquadPoints.Length];
                var local = MapDistance.Wrap(new(unit.Position.X + offset.X * .24, unit.Position.Y + offset.Y * .24));
                var ground = GroundAt(unit.Position);
                if (ground is not null && !ground.WalkableSegment(unit.Position, local)) local = unit.Position;
                SetRoute(unit, local, append: false, MassOrder.Attack);
            }
            unit.TargetFirst = first;
            unit.TargetLast = last;
            unit.Manual = true;
            manualMovement[unit.Id / BattalionSize] = true;
            unit.Order = MassOrder.Attack;
        }
    }

    public void SetScouting(IEnumerable<int> ids, bool scouting)
    {
        foreach (int id in ids) units[id].Scouting = scouting;
        Recount();
        Observe();
    }

    private void Recount()
    {
        Array.Clear(losses);
        double halfWorld = MapDistance.WorldWidth / 2;
        for (int slot = 0; slot < Slots; slot++)
        {
            double x = 0, y = 0;
            int active = 0;
            double west = double.PositiveInfinity, east = double.NegativeInfinity;
            double north = double.PositiveInfinity, south = double.NegativeInfinity;
            double longitude = units[slot * BattalionSize].Position.X;
            for (int index = slot * BattalionSize; index < (slot + 1) * BattalionSize; index++)
            {
                var unit = units[index];
                if (unit.Strength <= 0)
                {
                    losses[unit.Side] += unit.Personnel;
                    continue;
                }
                double eastward = unit.Position.X;
                if (Math.Abs(eastward - longitude) > halfWorld) eastward = MapDistance.NearestCopy(eastward, longitude);
                double southward = unit.Position.Y;
                x += eastward;
                y += southward;
                west = Math.Min(west, eastward);
                east = Math.Max(east, eastward);
                north = Math.Min(north, southward);
                south = Math.Max(south, southward);
                active++;
            }
            battalions[slot] = active == 0 ? default :
                new(MapDistance.Wrap(new(x / active, y / active)), active, west, east, north, south);
        }
    }

    private void Observe()
    {
        for (int slot = 0; slot < Slots; slot++)
        {
            if (battalions[slot].Count == 0) continue;
            foreach (int other in OpposingBattalions(slot < BattalionsPerSide ? 0 : 1))
            {
                if (battalions[other].Count == 0) continue;
                var origin = battalions[slot].Position;
                if (origin.Distance(MapDistance.NearestCopy(battalions[other].Position, origin)) <= .65)
                    Publish(other, slot);
            }
        }

        scoutCells.Clear();
        foreach (var scout in units)
        {
            if (!scout.Scouting || scout.Strength <= 0) continue;
            var cell = Cell(scout.Position, .2);
            if (!scoutCells.Add((scout.Id / BattalionSize, cell.X, cell.Y))) continue;
            foreach (int other in OpposingBattalions(scout.Side))
            {
                if (battalions[other].Count == 0) continue;
                var target = MapDistance.NearestCopy(battalions[other].Position, scout.Position);
                if (scout.Position.Distance(target) <= 2)
                    Publish(other, scout.Id / BattalionSize);
            }
        }

        void Publish(int slot, int source)
        {
            var contact = new MassContact(battalions[slot].Position, Ticks);
            reports[slot] = contact;
            Dispatches?.Publish(slot, source, contact);
        }

        static IEnumerable<int> OpposingBattalions(int side) =>
            Enumerable.Range((1 - side) * BattalionsPerSide, BattalionsPerSide);
    }

    public MassContact? ReportFor(int slot)
    {
        var report = reports[slot];
        return report is { } known && Ticks - known.Second <= ReportMemorySeconds ? known : null;
    }

    public bool ObservedNow(int slot) => ReportFor(slot) is { } known && Ticks - known.Second < CurrentReportSeconds;

    private static (int X, int Y) Cell(Km at, double width) =>
        ((int)Math.Floor(at.X / width), (int)Math.Floor(at.Y / width));

    private void BuildEngagement()
    {
        RecycleBuckets(engagement, engagementBuckets);
        Array.Clear(engagedBattalions);
        for (int friendly = 0; friendly < BattalionsPerSide; friendly++)
        {
            var first = battalions[friendly];
            if (first.Count == 0) continue;
            for (int opposing = BattalionsPerSide; opposing < Slots; opposing++)
            {
                var second = battalions[opposing];
                if (second.Count == 0 || first.North - FireCellKm > second.South || first.South + FireCellKm < second.North)
                    continue;
                double a = (first.West + first.East) * .5, b = (second.West + second.East) * .5;
                double limit = (first.East - first.West + second.East - second.West) * .5 + FireCellKm;
                if (Math.Abs(MapDistance.NearestCopy(a, b) - b) > limit) continue;
                engagedBattalions[friendly] = engagedBattalions[opposing] = true;
            }
        }
        for (int slot = 0; slot < Slots; slot++)
        {
            if (!engagedBattalions[slot]) continue;
            int end = (slot + 1) * BattalionSize;
            for (int id = slot * BattalionSize; id < end; id++)
            {
                var unit = units[id];
                if (unit.Strength <= 0) continue;
                var cell = Cell(unit.Position, FireCellKm);
                var key = (unit.Side, cell.X, cell.Y);
                if (!engagement.TryGetValue(key, out var bucket))
                    engagement[key] = bucket = engagementBuckets.TryPop(out var reused) ? reused : [];
                bucket.Add(unit);
            }
        }
    }

    private static void RecycleBuckets<TKey>(Dictionary<TKey, List<MassEntity>> index, Stack<List<MassEntity>> buffer) where TKey : notnull
    {
        foreach (var bucket in index.Values)
        {
            bucket.Clear();
            buffer.Push(bucket);
        }
        index.Clear();
    }

    private bool ResolveContacts()
    {
        contactFront.Clear();
        reportedContacts.Clear();
        var hits = new List<(MassEntity Target, float Damage)>();
        var neighbors = new List<List<MassEntity>>(9);
        foreach (var (cell, own) in engagement)
        {
            byte otherSide = (byte)(1 - cell.Side);
            neighbors.Clear();
            for (int y = cell.Y - 1; y <= cell.Y + 1; y++)
            for (int x = cell.X - 1; x <= cell.X + 1; x++)
                if (engagement.TryGetValue((otherSide, x, y), out var bucket)) neighbors.Add(bucket);
            if (neighbors.Count == 0) continue;

            foreach (var unit in own)
            {
                // Contact is independent of the movement order. Keep the route and any explicit preference.
                bool preferred = unit.TargetFirst >= 0;
                MassEntity? target = null;
                double nearest = FireCellKm;
                if (preferred && unit.TargetLast - unit.TargetFirst < 16)
                {
                    for (int id = unit.TargetFirst; id <= unit.TargetLast; id++) Check(units[id]);
                }
                if (preferred && unit.TargetLast - unit.TargetFirst >= 16) CheckNeighbors();
                if (target is null)
                {
                    preferred = false;
                    CheckNeighbors();
                }

                void CheckNeighbors()
                {
                    foreach (var bucket in neighbors)
                    {
                        int start = (unit.Id + Ticks) % bucket.Count;
                        for (int i = 0; i < Math.Min(8, bucket.Count); i++) Check(bucket[(start + i) % bucket.Count]);
                    }
                }

                if (target is not null)
                {
                    unit.ContactUntil = target.ContactUntil = Ticks + CurrentReportSeconds;
                    if (unit.Side == (int)PlayerSide)
                    {
                        int slot = target.Id / BattalionSize;
                        if (reportedContacts.Add((slot, unit.Id / BattalionSize)))
                        {
                            var update = new MassContact(target.Position, Ticks, true);
                            reports[slot] = update;
                            Dispatches?.Publish(slot, unit.Id / BattalionSize, update);
                        }
                    }
                    contactFront.TryAdd((cell.X, cell.Y), (unit.Position, target.Position));
                    if ((unit.Id + Ticks / 5) % 4 != 0) continue;
                    double exposure = terrain?.Exposure(target.Position, target.Ground) ?? 1;
                    hits.Add((target, (float)(.13 * exposure)));
                }

                void Check(MassEntity other)
                {
                    if (other.Strength <= 0 || preferred &&
                        (other.Id < unit.TargetFirst || other.Id > unit.TargetLast)) return;
                    double distance = unit.Position.Distance(other.Position);
                    if (distance >= nearest) return;
                    var ground = nearTown[unit.Id / BattalionSize] ? unit.Ground : null;
                    if (ground is null && nearTown[other.Id / BattalionSize]) ground = other.Ground;
                    if (ground is not null && !ground.WalkableSegment(unit.Position, other.Position)) return;
                    nearest = distance;
                    target = other;
                }
            }
        }
        bool casualties = false;
        foreach (var hit in hits)
        {
            if (hit.Target.Strength <= 0) continue;
            hit.Target.Strength = Math.Max(0, hit.Target.Strength - hit.Damage);
            casualties |= hit.Target.Strength == 0;
        }
        Contacts += hits.Count;
        return casualties;
    }

    private void ResolveObjectives(int elapsed)
    {
        if (FreePlay) { UpdateSites(elapsed); return; }
        Span<int> totals = stackalloc int[2];
        foreach (var objective in Objectives)
        {
            totals.Clear();
            for (int slot = 0; slot < Slots; slot++)
            {
                if (!battalions[slot].Intersects(objective.Position, .6, .6)) continue;
                int end = (slot + 1) * BattalionSize;
                for (int id = slot * BattalionSize; id < end; id++)
                {
                    var unit = units[id];
                    if (unit.Strength <= 0 || Math.Abs(unit.Position.X - objective.Position.X) > .6 ||
                        Math.Abs(unit.Position.Y - objective.Position.Y) > .6) continue;
                    if (TownGround.Contains(objective.Outline, unit.Position)) totals[unit.Side]++;
                }
            }

            MassSide? control = totals[0] > 0 && totals[1] == 0 ? MassSide.Nato :
                totals[1] > 0 && totals[0] == 0 ? MassSide.WarsawPact : null;
            objective.Contested = totals[0] > 0 && totals[1] > 0;
            objective.HeldSeconds = control == objective.Control && control.HasValue ? objective.HeldSeconds + elapsed : 0;
            objective.Control = control;
        }

        if (Winner.HasValue) return;

        int required = Objectives.Length / 2 + 1;
        foreach (MassSide side in Enum.GetValues<MassSide>())
        {
            if (Objectives.Count(objective => objective.Control == side && objective.HeldSeconds >= 90) < required)
                continue;
            Winner = side;
            break;
        }
    }

    internal void Save(BinaryWriter output, bool includePins = false)
    {
        output.Write(Ticks);
        output.Write(Contacts);
        output.Write(AutoCommand);
        output.Write((int?)Winner ?? -1);
        foreach (var objective in Objectives)
        {
            output.Write((int?)objective.Control ?? -1);
            output.Write(objective.Contested);
            output.Write(objective.HeldSeconds);
        }
        foreach (var report in reports)
        {
            output.Write(report.HasValue);
            if (report is not { } known) continue;
            WritePoint(output, known.Position);
            output.Write(known.Second);
        }
        foreach (var unit in units)
        {
            WritePoint(output, unit.Position);
            WritePoint(output, unit.Destination);
            output.Write(unit.Strength);
            output.Write(unit.Manual);
            output.Write(unit.Scouting);
            output.Write((byte)unit.Order);
            output.Write(unit.TargetFirst);
            output.Write(unit.TargetLast);
            output.Write(unit.Route.Count);
            if (unit.Route.Count != 0) foreach (var point in unit.Route) WritePoint(output, point);
            if (includePins)
            {
                output.Write(unit.Pins.Count);
                foreach (var pin in unit.Pins)
                {
                    WritePoint(output, pin.Stop);
                    WritePoint(output, pin.Click);
                }
            }
        }
    }

    internal void Load(BinaryReader input, bool mergeLegacyCrew = false, bool includePins = false)
    {
        Ticks = input.ReadInt32();
        Contacts = input.ReadInt32();
        if (Ticks < 0 || Contacts < 0) throw new InvalidDataException("战役时钟或交锋记录无效。");
        AutoCommand = input.ReadBoolean();
        Winner = ReadSide(input);
        foreach (var objective in Objectives)
        {
            objective.Control = ReadSide(input);
            objective.Contested = input.ReadBoolean();
            objective.HeldSeconds = input.ReadInt32();
        }
        for (int slot = 0; slot < reports.Length; slot++)
        {
            reports[slot] = null;
            if (!input.ReadBoolean()) continue;
            Km position = MapDistance.Wrap(ReadPoint(input));
            int second = input.ReadInt32();
            if (WorldLand.Contains(position)) reports[slot] = new(position, second);
        }
        foreach (var unit in units)
        {
            Km initial = unit.Position;
            unit.Position = MapDistance.Wrap(ReadPoint(input));
            unit.Destination = MapDistance.Wrap(ReadPoint(input));
            unit.Strength = input.ReadSingle();
            unit.Manual = input.ReadBoolean();
            if (unit.Manual) manualMovement[unit.Id / BattalionSize] = true;
            if (unit.Manual) manualMovement[unit.Id / BattalionSize] = true;
            unit.Scouting = input.ReadBoolean();
            unit.Order = (MassOrder)input.ReadByte();
            unit.TargetFirst = input.ReadInt32();
            unit.TargetLast = input.ReadInt32();
            int count = input.ReadInt32();
            if (count is < 0 or > 50000 || !Enum.IsDefined(unit.Order) || !float.IsFinite(unit.Strength) || unit.Strength is < 0 or > 1 ||
                unit.TargetFirst < -1 || unit.TargetLast < unit.TargetFirst || unit.TargetLast >= units.Length)
                throw new InvalidDataException("单位状态无效。");
            unit.ClearWaypoints();
            for (int i = 0; i < count; i++) unit.EditRoute.Add(MapDistance.Wrap(ReadPoint(input)));
            if (includePins)
            {
                int n = input.ReadInt32();
                if (n < 0 || n > count + 1) throw new InvalidDataException("航点数量无效。");
                for (int i = 0; i < n; i++)
                    unit.AddPin(MapDistance.Wrap(ReadPoint(input)), MapDistance.Wrap(ReadPoint(input)));
            }
            if (!WorldLand.Contains(unit.Position))
            {
                unit.Position = initial;
                ClearRoute(unit, MassOrder.Stop);
            }
            else if (!WorldLand.Contains(unit.Destination) || unit.Route.Any(point => !WorldLand.Contains(point)))
                ClearRoute(unit, MassOrder.Stop);
        }

        foreach (var unit in units)
        {
            if (unit.IsTank && mergeLegacyCrew)
            {
                float integrity = 0;
                for (int index = unit.Id; index < unit.Id + unit.Personnel; index++) integrity += units[index].Strength;
                unit.Strength = integrity / unit.Personnel;
            }
            if (unit.Personnel == 0)
            {
                unit.Strength = 0;
                unit.Scouting = false;
                ClearRoute(unit, MassOrder.Stop);
            }
            else if (unit.TargetFirst >= 0 && unit.TargetFirst == unit.TargetLast)
                unit.TargetFirst = unit.TargetLast = unit.TargetFirst - units[unit.TargetFirst].CrewOffset;
        }

        Recount();
    }

    internal static void WritePoint(BinaryWriter output, Km point)
    {
        output.Write(point.X);
        output.Write(point.Y);
    }

    internal static Km ReadPoint(BinaryReader input)
    {
        Km point = new(input.ReadDouble(), input.ReadDouble());
        if (!double.IsFinite(point.X) || !double.IsFinite(point.Y)) throw new InvalidDataException("地图位置无效。");
        return point;
    }

    private static MassSide? ReadSide(BinaryReader input) => input.ReadInt32() switch
    {
        -1 => null, 0 => MassSide.Nato, 1 => MassSide.WarsawPact,
        _ => throw new InvalidDataException("阵营无效。")
    };

    public static string Benchmark(OperationScenario scenario, int ticks)
    {
        var simulation = new MassFieldSimulation(scenario) { AutoCommand = true };
        int pieces = simulation.Units.Count(unit => unit.Personnel > 0);
        int tanks = simulation.Units.Count(unit => unit.IsTank);
        var watch = Stopwatch.StartNew();
        simulation.Run(ticks);
        return $"{pieces:N0} ground units, {tanks:N0} tanks · {simulation.Ticks:N0} ticks · {simulation.Contacts:N0} contacts · {watch.Elapsed.TotalMilliseconds:0} ms";
    }
}

internal enum MassSide { Nato, WarsawPact }
internal enum MassOrder { Move, Defend, Stop, Attack, Rally }
internal readonly record struct MassBattalion(Km Position, int Count, double West, double East, double North, double South)
{
    public bool Intersects(Km center, double horizontal, double vertical)
    {
        if (Count == 0 || North > center.Y + vertical || South < center.Y - vertical) return false;
        double x = MapDistance.NearestCopy(center.X, (West + East) / 2);
        return West <= x + horizontal && East >= x - horizontal;
    }
}
internal readonly record struct MassContact(Km Position, int Second, bool Engaged = false);

internal sealed class MassEntity
{
    public int Id { get; init; }
    public byte Side { get; init; }
    public int Battalion { get; init; }
    public int Company { get; init; }
    public int Platoon { get; init; }
    public int Squad { get; init; }
    public PersonnelDuty Duty { get; init; }
    public int Personnel { get; init; } = 1;
    public int CrewOffset { get; init; }
    public bool IsTank => Personnel > 1 && Duty == PersonnelDuty.Armor;
    public Km Position { get; set; }
    public Km Destination { get; set; }
    public float Strength { get; set; } = 1;
    public bool Manual { get; set; }
    public bool Scouting { get; set; }
    internal int ContactUntil { get; set; }
    public int TargetFirst { get; set; } = -1;
    public int TargetLast { get; set; } = -1;
    public TownGround? Ground { get; set; }
    private List<Km>? route;
    public IReadOnlyList<Km> Route => route ?? (IReadOnlyList<Km>)Array.Empty<Km>();
    public List<Km> EditRoute => route ??= [];
    // Keep the actual stop and the original click separate. Routing bends aren't pins.
    private List<(Km Stop, Km Click)>? pins;
    internal IReadOnlyList<(Km Stop, Km Click)> Pins => pins ?? (IReadOnlyList<(Km, Km)>)Array.Empty<(Km, Km)>();
    internal void AddPin(Km stop, Km click) => (pins ??= new(1)).Add((stop, click));
    internal void PassNode()
    {
        if (pins is { Count: > 1 } && pins[0].Stop == route![0]) pins.RemoveAt(0);
        route!.RemoveAt(0);
    }
    internal bool RemoveLastPin()
    {
        if (pins is not { Count: > 1 } || route is null) return false;
        int end = route.LastIndexOf(pins[^2].Stop);
        if (end < 0) return false;
        Destination = pins[^2].Stop;
        pins.RemoveAt(pins.Count - 1);
        route.RemoveRange(end, route.Count - end);
        return true;
    }

    public void ClearWaypoints()
    {
        route = null;
        pins = null;
    }
    public MassOrder Order { get; set; } = MassOrder.Defend;
}

internal sealed class MassObjective
{
    public required string Name { get; set; }
    public required Km Position { get; init; }
    public required Km[] Outline { get; init; }
    public MassSide? Control { get; set; }
    public bool Contested { get; set; }
    public int HeldSeconds { get; set; }
}
