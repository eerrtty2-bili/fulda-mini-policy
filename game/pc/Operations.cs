using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace SilentCorridor;

internal enum OperationOrder { Attack, Breakthrough, Defend }

internal sealed record OrderProfile(string Name, string Effect, int Cost, int Fatigue)
{
    public static OrderProfile Get(OperationOrder order) => order switch
    {
        OperationOrder.Attack => new("攻击", "逐回合提高区域控制，达到要求后可转入防御。", 2, 8),
        OperationOrder.Breakthrough => new("突破", "累计通道进度，推进较快，编队消耗也更大。", 3, 12),
        _ => new("防御", "维持区域控制，并累计连续守住的回合。", 1, 4)
    };
}

internal sealed record OperationSector(
    string Code, string Name, double X, double Y, double Radius,
    int InitialControl, int Pressure, OperationOrder Objective, string Formation, string? Command = null,
    OpposingFormation? Opponent = null, UnitSymbol FriendlySymbol = UnitSymbol.Infantry, string? Town = null)
{
    public Km Position => new(X, Y);
    public int DefaultCommand => Array.FindIndex(Campaign.Seats, seat =>
        seat.Code == Command || (Command is null && seat.Name == Formation));
    public TownLayout Layout => TownLayouts.Find(Town) ?? TownLayouts.Nearest(Position);

    public Km[] TerrainOutline()
    {
        int centerHeight = Terrain.Elevation(Position);
        return Enumerable.Range(0, 32).Select(i =>
        {
            double angle = Math.Tau * i / 32;
            double east = Math.Cos(angle), south = Math.Sin(angle);
            Km At(double distance) => new(X + east * distance, Y + south * distance);
            int rim = Terrain.Elevation(At(.8 * Radius));
            double reach = Radius * (.82 + .20 * Math.Clamp((rim - centerHeight) / 260.0, -1, 1));
            return At(reach);
        }).ToArray();
    }
}

internal sealed record OpposingFormation(string Name, string Grade, UnitSymbol Symbol, double X, double Y, int Units = 12)
{
    public Km Position => new(X, Y);
}

internal sealed record OperationScenario(
    string Id, string Name, string Brief, int Turns, int Reserve, OperationSector[] Sectors, bool Mass = false);

internal static class OperationScenarios
{
    internal static readonly JsonSerializerOptions Json = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        Converters = { new JsonStringEnumConverter() }
    };

    public static IReadOnlyList<OperationScenario> Load(string folder)
    {
        var scenarios = Directory.EnumerateFiles(folder, "*.json").OrderBy(path => path, StringComparer.Ordinal)
            .Select(path => JsonSerializer.Deserialize<OperationScenario>(File.ReadAllText(path), Json) ??
                throw new InvalidDataException($"剧本内容为空：{Path.GetFileName(path)}")).ToArray();

        if (scenarios.Length == 0 || scenarios.Select(s => s.Id).Distinct().Count() != scenarios.Length ||
            scenarios.Any(s => s.Sectors is null || s.Sectors.Length is < 1 or > 5 ||
                s.Sectors.Select(area => area.Code).Distinct().Count() != s.Sectors.Length ||
                s.Turns is < 4 or > 100 || s.Reserve is < 1 or > 30 ||
                s.Sectors.Any(area => !Terrain.Detailed(area.Position) || area.Radius is < 2 or > 32 ||
                    (area.Command is not null && area.DefaultCommand < 0) ||
                    (area.Opponent is { } opponent && (!Terrain.Detailed(opponent.Position) ||
                        string.IsNullOrWhiteSpace(opponent.Name) || opponent.Units is < 1 or > 48)) ||
                    area.InitialControl is < 0 or > 100 || area.Pressure is < 0 or > 15)))
            throw new InvalidDataException("剧本数量、区域或回合设置无效。");
        return scenarios;
    }
}

internal sealed class OperationSectorState
{
    public int Control { get; set; }
    public int Passage { get; set; }
    public int HeldTurns { get; set; }
    public int Readiness { get; set; } = 100;
    public OperationOrder? Order { get; set; }
    public int? Executor { get; set; }
    public int? AssignedCommand { get; set; }
    public CommandDispatch? Pending { get; set; }
    public int ActiveFrom { get; set; }
    public bool Reported { get; set; }
}

internal sealed record OperationEvent(int Turn, string Text, int? FieldSeconds = null);
internal sealed record CommandDispatch(OperationOrder Order, int Designated, int Executor, int Recipient, bool Waiting = false);

internal sealed class OperationState
{
    public string ScenarioId { get; set; } = "";
    public int Turn { get; set; }
    public int SecondsIntoTurn { get; set; }
    public int Reserve { get; set; }
    public int Seat { get; set; }
    public OperationSectorState[] Sectors { get; set; } = [];
    public List<OperationEvent> Journal { get; set; } = [];
    public List<TownSection> Towns { get; set; } = [];
    public FieldBattleState? Field { get; set; }
}

internal sealed class Operations
{
    public const int MinutesPerTurn = 10;
    public const int SecondsPerTurn = MinutesPerTurn * 60;
    public const int CloseStepSeconds = 1;
    public const int CaptureTarget = 72;
    public const int DefenseTarget = 58;
    public const int DefenseTurns = 3;
    public OperationScenario Scenario { get; }
    public OperationState State { get; }
    public int ObjectivesMet => Enumerable.Range(0, State.Sectors.Length).Count(Complete);
    public bool Won => ObjectivesMet == State.Sectors.Length;
    public bool Finished => Won || State.Turn >= Scenario.Turns;
    public bool HasOrders => State.Sectors.Any(sector => sector.Order.HasValue || sector.Pending is not null);
    public bool CanAdvance => !Finished && (HasOrders || State.Seat != 0 ||
        State.Towns.Any(town => town.Deployed && town.People.Any(person => person.Resolve > 0)));
    public int PendingSector => Enumerable.Range(0, State.Sectors.Length).FirstOrDefault(WaitingForSeat, -1);

    public Operations(OperationScenario scenario, OperationState? state = null)
    {
        Scenario = scenario;
        State = state ?? new OperationState
        {
            ScenarioId = scenario.Id,
            Reserve = scenario.Reserve,
            Sectors = scenario.Sectors.Select(area => new OperationSectorState { Control = area.InitialControl }).ToArray(),
            Journal = [new(0, "各编队已就位，等待作战命令。")]
        };
        if (State.ScenarioId != Scenario.Id || State.Sectors.Length != Scenario.Sectors.Length ||
            State.SecondsIntoTurn is < 0 or >= SecondsPerTurn ||
            State.Turn < 0 || State.Turn > Scenario.Turns || State.Reserve < 0 || !ValidSeat(State.Seat) ||
            State.Sectors.Any(sector => (sector.Executor is int id && (!ValidSeat(id) || !Campaign.Seats[id].Field)) ||
                (sector.AssignedCommand is int formation && !ValidSeat(formation)) ||
                (sector.Pending is { } pending && (!ValidSeat(pending.Designated) || !ValidSeat(pending.Executor) ||
                    !Campaign.Seats[pending.Executor].Field || !ValidSeat(pending.Recipient) ||
                    !Campaign.IsWithin(pending.Recipient, pending.Executor)))))
            throw new InvalidDataException("战役存档与剧本不匹配。");
        State.Towns.RemoveAll(section => !section.Deployed);
        for (int i = 0; i < State.Sectors.Length; i++)
        {
            var sector = State.Sectors[i];
            if (sector.Order.HasValue && !sector.Executor.HasValue)
            {
                int formation = PreferredCommand(i);
                sector.AssignedCommand = formation;
                sector.Executor = FindExecutor(i, formation);
                sector.ActiveFrom = Math.Max(0, State.Turn - 3);
            }
        }
    }

    private static bool ValidSeat(int seat) => seat >= 0 && seat < Campaign.Seats.Length;

    public void TakeSeat(int seat)
    {
        if (ValidSeat(seat)) State.Seat = seat;
    }

    public bool Complete(int sector) => Scenario.Sectors[sector].Objective switch
    {
        OperationOrder.Attack => State.Sectors[sector].Control >= CaptureTarget,
        OperationOrder.Breakthrough => State.Sectors[sector].Passage >= 100,
        _ => State.Sectors[sector].HeldTurns >= DefenseTurns && State.Sectors[sector].Control >= DefenseTarget
    };

    public string Goal(int sector) => Scenario.Sectors[sector].Objective switch
    {
        OperationOrder.Attack => $"控制达到 {CaptureTarget}%",
        OperationOrder.Breakthrough => "打通通道，突破进度达到 100%",
        _ => $"控制至少 {DefenseTarget}%，连续守住 {DefenseTurns} 回合"
    };

    public double GoalProgress(int sector)
    {
        var state = State.Sectors[sector];
        return Math.Min(1, Scenario.Sectors[sector].Objective switch
        {
            OperationOrder.Attack => state.Control / (double)CaptureTarget,
            OperationOrder.Breakthrough => state.Passage / 100.0,
            _ => state.HeldTurns / (double)DefenseTurns
        });
    }

    public string ProgressText(int sector)
    {
        var state = State.Sectors[sector];
        return Scenario.Sectors[sector].Objective switch
        {
            OperationOrder.Attack => $"{state.Control}% / {CaptureTarget}%",
            OperationOrder.Breakthrough => $"{state.Passage}% / 100%",
            _ => $"{state.HeldTurns} / {DefenseTurns} 回合"
        };
    }

    public int PreferredCommand(int sector)
    {
        var area = State.Sectors[sector];
        int from = State.Seat;
        int? prior = area.Pending?.Designated ?? area.AssignedCommand;
        if (prior is int designated && Campaign.IsWithin(from, designated)) return designated;
        int preset = Scenario.Sectors[sector].DefaultCommand;
        if (preset >= 0 && Campaign.IsWithin(from, preset)) return preset;
        return Campaign.Children[from].FirstOrDefault(from);
    }

    public bool HasAuthority(int sector)
    {
        var area = State.Sectors[sector];
        int? executor = area.Pending?.Executor ?? area.Executor;
        return !executor.HasValue || Campaign.IsWithin(State.Seat, executor.Value);
    }

    private int? FindExecutor(int sector, int formation)
    {
        bool Free(int unit) => !State.Sectors.Where((_, index) => index != sector)
            .Any(area => area.Executor == unit || area.Pending?.Executor == unit);
        if (State.Sectors[sector].Executor is int existing && Campaign.IsWithin(formation, existing) && Free(existing))
            return existing;
        return Enumerable.Range(0, Campaign.Seats.Length).Where(unit => Campaign.Seats[unit].Field &&
            Campaign.IsWithin(formation, unit) && Free(unit)).Select(unit => (int?)unit).FirstOrDefault();
    }

    public bool CanAssign(int sector, int formation) => ValidSeat(formation) && Campaign.IsWithin(State.Seat, formation) &&
        HasAuthority(sector) && FindExecutor(sector, formation).HasValue;

    public bool WaitingForSeat(int sector) => State.Sectors[sector].Pending is { Waiting: true } pending &&
        pending.Recipient == State.Seat;

    public bool CanIssue(int sector, OperationOrder order, int? formation = null)
    {
        var area = State.Sectors[sector];
        int command = formation ?? PreferredCommand(sector);
        return !Finished && area.Pending is null &&
            (area.Order != order || area.AssignedCommand != command) &&
            State.Reserve >= OrderProfile.Get(order).Cost && CanAssign(sector, command);
    }

    public bool Issue(int sector, OperationOrder order, int? formation = null)
    {
        int command = formation ?? PreferredCommand(sector);
        if (!CanIssue(sector, order, command)) return false;
        int executor = FindExecutor(sector, command)!.Value;
        Queue(State.Seat, sector, order, command, executor);
        return true;
    }

    private void Queue(int issuer, int sector, OperationOrder order, int command, int executor)
    {
        var profile = OrderProfile.Get(order);
        State.Reserve -= profile.Cost;
        State.Sectors[sector].Pending = new(order, command, executor,
            issuer == executor ? issuer : NextHop(issuer, executor));
        State.Journal.Add(new(State.Turn, $"{Campaign.Seats[issuer].Name}向{Campaign.Seats[command].Name}下达{Scenario.Sectors[sector].Name}的{profile.Name}任务。"));
        if (issuer == executor) Activate(sector, State.Sectors[sector].Pending!);
    }

    private void AssignVacantHeadquarters()
    {
        if (State.Seat == 0) return;
        int seat = State.Seat;
        var vacant = Enumerable.Range(0, State.Sectors.Length)
            .Where(index => State.Sectors[index].Order is null && State.Sectors[index].Pending is null)
            .OrderBy(index => Scenario.Sectors[index].DefaultCommand is int command && command >= 0 &&
                (Campaign.IsWithin(command, seat) || Campaign.IsWithin(seat, command)) ? 0 : 1);
        bool hasOwnedTask = State.Sectors.Any(area => (area.Pending?.Executor ?? area.Executor) is int id &&
            Campaign.IsWithin(seat, id));
        foreach (int sector in vacant)
        {
            var spec = Scenario.Sectors[sector];
            if (State.Reserve < OrderProfile.Get(spec.Objective).Cost) continue;
            int formation = !hasOwnedTask ? seat : Math.Max(0, spec.DefaultCommand);
            int? executor = FindExecutor(sector, formation);
            if (executor is null) continue;
            Queue(0, sector, spec.Objective, formation, executor.Value);
            hasOwnedTask |= Campaign.IsWithin(seat, executor.Value);
        }
    }

    public bool Forward(int sector)
    {
        if (Finished || !WaitingForSeat(sector)) return false;
        var dispatch = State.Sectors[sector].Pending!;
        if (dispatch.Executor == State.Seat) Activate(sector, dispatch);
        else
        {
            int next = NextHop(State.Seat, dispatch.Executor);
            State.Sectors[sector].Pending = dispatch with { Recipient = next, Waiting = false };
            State.Journal.Add(new(State.Turn, $"{Campaign.Seats[State.Seat].Name}转令给{Campaign.Seats[next].Name}。"));
        }
        return true;
    }

    public int? NextRecipient(int sector) => State.Sectors[sector].Pending is { } dispatch && dispatch.Recipient != dispatch.Executor
        ? NextHop(dispatch.Recipient, dispatch.Executor) : null;

    private static int NextHop(int sender, int executor) =>
        Campaign.Children[sender].Single(child => Campaign.IsWithin(child, executor));

    private void Activate(int sector, CommandDispatch dispatch)
    {
        var area = State.Sectors[sector];
        area.Executor = dispatch.Executor;
        area.AssignedCommand = dispatch.Designated;
        area.Order = dispatch.Order;
        area.ActiveFrom = State.Turn;
        area.Pending = null;
        State.Journal.Add(new(State.Turn, $"{Campaign.Seats[dispatch.Executor].Name}接令，执行{Scenario.Sectors[sector].Name}的{OrderProfile.Get(dispatch.Order).Name}任务。"));
    }

    private void Deliver(int sector)
    {
        if (State.Sectors[sector].Pending is not { } dispatch) return;
        int recipient = dispatch.Recipient;
        while (recipient != State.Seat && recipient != dispatch.Executor)
            recipient = NextHop(recipient, dispatch.Executor);
        if (recipient == State.Seat)
        {
            if (!dispatch.Waiting || dispatch.Recipient != recipient)
                State.Journal.Add(new(State.Turn, $"{Campaign.Seats[recipient].Name}收到{Scenario.Sectors[sector].Name}的待办命令。"));
            State.Sectors[sector].Pending = dispatch with { Recipient = recipient, Waiting = true };
        }
        else Activate(sector, dispatch);
    }

    public Km Position(int unit)
    {
        Km home = Campaign.Seats[unit].Home;
        var area = Enumerable.Range(0, State.Sectors.Length)
            .FirstOrDefault(index => State.Sectors[index].Executor is int id && Campaign.IsWithin(unit, id), -1);
        if (area < 0 || Campaign.Seats[unit].Grade is "军" or "师") return home;
        double progress = Math.Clamp((State.Turn - State.Sectors[area].ActiveFrom) / 3.0, 0, 1);
        return home.Approach(Scenario.Sectors[area].Position, progress);
    }

    public TownSection? ExistingTown(int sector) => State.Towns.FirstOrDefault(section => section.Sector == Scenario.Sectors[sector].Code);

    public bool CanDeployTown(int sector) => !Finished && HasAuthority(sector) &&
        State.Sectors[sector].Pending is null && ExistingTown(sector) is null && TownDeploymentGroups(sector).Any();

    private IEnumerable<IGrouping<int, int>> TownDeploymentGroups(int sector)
    {
        var area = State.Sectors[sector];
        int formation = area.AssignedCommand ?? (State.Seat > 0 ? State.Seat : PreferredCommand(sector));
        int branch = Campaign.Seats[formation].Field ? Campaign.Seats[formation].Parent : formation;
        var deployed = State.Towns.SelectMany(section => section.People).Where(person => !person.Opposing)
            .Select(person => person.Seat).ToHashSet();
        return Enumerable.Range(0, Campaign.Seats.Length)
            .Where(id => Campaign.Seats[id].Field && Campaign.IsWithin(branch, id) && !deployed.Contains(id))
            .GroupBy(id => Campaign.Seats[id].Parent)
            .OrderByDescending(group => group.Any(id => Campaign.IsWithin(State.Seat, id)))
            .ThenByDescending(group => area.Executor is int executor && group.Contains(executor))
            .Take(3);
    }

    public bool DeployTown(int sector)
    {
        if (!CanDeployTown(sector)) return false;
        var spec = Scenario.Sectors[sector];
        var town = spec.Layout;
        var section = new TownSection { Sector = spec.Code, Deployed = true };
        int group = 0;
        foreach (var squad in TownDeploymentGroups(sector))
        {
            int slot = 0;
            foreach (int id in squad)
            {
                section.People.Add(new() { Seat = id, Position = town.At(-173 - slot * 15, (group - 1) * 63 + slot * 12) });
                slot++;
            }
            group++;
        }
        if (spec.Opponent is not null)
            for (int i = 0; i < 3; i++)
                section.People.Add(new()
                {
                    Seat = -i - 1, Position = town.At(109 + i * 16, 27 + i * 22), Order = TownOrder.Guard, Resolve = 4
                });
        State.Towns.Add(section);
        State.Journal.Add(new(State.Turn, $"{town.Name} · 班组已部署，城镇指令开始生效。"));
        return true;
    }

    public bool CanMoveTownUnit(int sector, int unit) => !Finished && ValidSeat(unit) &&
        Campaign.IsWithin(State.Seat, unit) &&
        ExistingTown(sector) is TownSection section && section.People.Any(person =>
            !person.Opposing && person.Resolve > 0 && Campaign.IsWithin(unit, person.Seat));

    public bool MoveTownUnit(int sector, int unit, Km destination, bool append = false, bool guard = false)
    {
        if (!CanMoveTownUnit(sector, unit) || !double.IsFinite(destination.X) || !double.IsFinite(destination.Y)) return false;
        return TownCombat.CommandMove(ExistingTown(sector)!, TownGround.For(Scenario.Sectors[sector].Layout),
            unit, MapDistance.Wrap(destination), append, guard);
    }

    public bool AttackTownUnit(int sector, int unit, int target) => CanMoveTownUnit(sector, unit) &&
        TownCombat.CommandAttack(ExistingTown(sector)!, unit, target);

    public (int Friendly, int Opposing) TownOccupants(int sector)
    {
        if (ExistingTown(sector) is not TownSection section) return (0, 0);
        var ground = TownGround.For(Scenario.Sectors[sector].Layout);
        int friendly = 0, opposing = 0;
        foreach (var person in section.People)
        {
            if (person.Resolve <= 0 || !ground.InZone(person.Position)) continue;
            if (person.Opposing) opposing++;
            else friendly++;
        }
        return (friendly, opposing);
    }

    public bool Advance() => AdvanceSeconds(SecondsPerTurn - State.SecondsIntoTurn);

    public bool AdvanceClose() => AdvanceSeconds(CloseStepSeconds);

    private bool AdvanceSeconds(int seconds)
    {
        if (!CanAdvance) return false;
        int duration = Math.Min(seconds, SecondsPerTurn - State.SecondsIntoTurn);
        foreach (var section in State.Towns)
        {
            int sector = Array.FindIndex(Scenario.Sectors, spec => spec.Code == section.Sector);
            if (sector < 0) continue;
            var layout = Scenario.Sectors[sector].Layout;
            var ground = TownGround.For(layout);
            for (int second = 0; second < duration; second++)
            {
                TownCombat.Tick(section, layout, ground);
                ResolveTownArea(sector, section, ground);
            }
        }
        State.SecondsIntoTurn += duration;
        if (State.SecondsIntoTurn < SecondsPerTurn) return true;
        State.SecondsIntoTurn = 0;
        State.Turn++;
        if (State.Turn % 2 == 0) State.Reserve = Math.Min(Scenario.Reserve, State.Reserve + 1);
        AssignVacantHeadquarters();

        for (int i = 0; i < State.Sectors.Length; i++)
        {
            Deliver(i);
            var spec = Scenario.Sectors[i];
            var area = State.Sectors[i];
            if (ExistingTown(i) is not null)
            {
                ReportObjective(i, spec, area);
                continue;
            }
            int pressure = spec.Pressure + (State.Turn % 3 == 0 ? 2 : 0);
            int effectiveness = Math.Max(45, area.Readiness);
            int move = pressure / 3;
            switch (area.Order)
            {
                case OperationOrder.Attack:
                    area.Control += Math.Max(3, 22 * effectiveness / 100 - move);
                    break;
                case OperationOrder.Breakthrough:
                    area.Passage = Math.Min(100, area.Passage + Math.Max(7, 34 * effectiveness / 100 - move));
                    area.Control += Math.Max(0, 8 - move);
                    break;
                case OperationOrder.Defend:
                    area.Control += Math.Max(1, 8 * effectiveness / 100 - move);
                    break;
                default:
                    area.Control -= move;
                    break;
            }
            area.Control = Math.Clamp(area.Control, 0, 100);
            area.Readiness = area.Order is OperationOrder order
                ? Math.Max(35, area.Readiness - OrderProfile.Get(order).Fatigue)
                : Math.Min(100, area.Readiness + 8);
            area.HeldTurns = area.Order == OperationOrder.Defend && area.Control >= DefenseTarget
                ? Math.Min(DefenseTurns, area.HeldTurns + 1) : 0;

            ReportObjective(i, spec, area);
        }

        if (Finished)
            State.Journal.Add(new(State.Turn, Won ? "演习胜利，全部区域目标达成。" : "时限届满，演习结束。"));
        return true;
    }

    private void ResolveTownArea(int sector, TownSection section, TownGround ground)
    {
        var spec = Scenario.Sectors[sector];
        var state = State.Sectors[sector];
        int friendlies = 0, opponents = 0;
        bool guarding = false;
        foreach (var person in section.People)
        {
            if (person.Resolve <= 0 || !ground.InZone(person.Position)) continue;
            if (person.Opposing) opponents++;
            else
            {
                friendlies++;
                guarding |= person.Order == TownOrder.Guard && person.Route.Count == 0;
            }
        }
        bool controlled = friendlies > 0 && opponents == 0;
        section.HeldSeconds = controlled && guarding ? section.HeldSeconds + 1 : 0;
        if (spec.Objective == OperationOrder.Defend)
            state.HeldTurns = guarding ? Math.Min(DefenseTurns, section.HeldSeconds / 18) : 0;
        if (section.Elapsed % 10 == 0)
        {
            if (controlled)
            {
                state.Control = Math.Min(100, state.Control + 8);
                if (spec.Objective == OperationOrder.Breakthrough) state.Passage = Math.Min(100, state.Passage + 12);
            }
            else if (opponents > 0 && friendlies == 0) state.Control = Math.Max(0, state.Control - 5);
        }
        ReportObjective(sector, spec, state);
    }

    private void ReportObjective(int index, OperationSector spec, OperationSectorState state)
    {
        bool complete = Complete(index);
        if (complete == state.Reported) return;
        State.Journal.Add(new(State.Turn, $"{spec.Name} · {(complete ? "目标达成" : "目标失守")}"));
        state.Reported = complete;
    }
}
