using System.Text.Json;
using System.Text.Json.Serialization;

namespace SilentCorridor;

internal readonly record struct Km(double X, double Y)
{
    public double Distance(Km other) => Math.Sqrt(Math.Pow(X - other.X, 2) + Math.Pow(Y - other.Y, 2));
    public Km Approach(Km other, double fraction) =>
        new(X + (other.X - X) * fraction, Y + (other.Y - Y) * fraction);
}

internal record Seat(string Name, string Grade, string Code, int Parent, int Branch, Km Home)
{
    public bool Field => Grade == "员";
    public override string ToString() => $"{Code}  {Name} · {Grade}席";
}

internal record Site(string Name, string Code, Km Position, int Branch);
internal record Exercise(string Name, string Code, string Brief, int Deadline, int Stock, int ReportLag, int Fault);
internal record Dispatch(int Site, int Recipient, int Due, int? Preferred, Km? Waypoint);
internal record Delivery(int Team, int Due, int Site = -1);
internal record Message(int Seat, int Happened, int Due, string Text, int Site = -1, int Stage = -1, Km? Position = null, int Team = -1);

internal sealed class Station
{
    public int Stage { get; set; }
    public int Team { get; set; } = -1;
    public int StableTicks { get; set; }
    public Km? Waypoint { get; set; }
    public bool WaitedAtWaypoint { get; set; }
    public bool FaultTriggered { get; set; }
}

internal sealed class Team
{
    public Km Position { get; set; }
    public Km? Destination { get; set; }
    public int Stock { get; set; } = 1;
    public int Site { get; set; } = -1;
}

internal sealed class Campaign
{
    public int Scenario { get; set; }
    public int Minute { get; set; }
    public int Seat { get; set; }
    public int Reserve { get; set; }
    public List<Dispatch> Dispatches { get; set; } = [];
    public List<Delivery> Deliveries { get; set; } = [];
    public List<Message> Messages { get; set; } = [];
    public Dictionary<int, int> Preferences { get; set; } = [];
    public HashSet<int> ContingencySent { get; set; } = [];
    public Station[] Stations { get; set; } = [new(), new()];
    public Team[] Teams { get; set; } = [];
    public bool Won { get; set; }
    [JsonIgnore] public bool Finished => Won || Minute >= Definition.Deadline;
    [JsonIgnore] public Exercise Definition => Exercises[Scenario];

    public static readonly Exercise[] Exercises =
    [
        new("断续回声", "01", "恢复白石塔与南钟台的联络。两座中继站连续在线 15 分钟即完成演习。", 120, 4, 5, 1),
        new("山雨将至", "02", "暴雨拖慢行进与报告传输。预留备件，应对两座中继站的二次故障。", 145, 3, 10, 2)
    ];

    public static readonly Site[] Sites =
    [
        new("白石塔", "R-01", new(137, 65), 0),
        new("南钟台", "R-02", new(142, 135), 1)
    ];

    private static readonly Km Headquarters = new(89, 98);
    private static readonly Km North = new(64, 73);
    private static readonly Km South = new(75, 129);

    private static readonly Seat[] OriginalSeats =
    [
        new("灰桥军", "军", "HQ", -1, -1, Headquarters),
        new("苔原师", "师", "D1", 0, -1, new(94, 102)),
        new("北岭旅", "旅", "N0", 1, 0, North),
        new("南河团", "团", "S0", 1, 1, South),
        new("北岭一营", "营", "N1", 2, 0, North),
        new("南河一营", "营", "S1", 3, 1, South),
        new("北岭一连", "连", "N2", 4, 0, North),
        new("南河一连", "连", "S2", 5, 1, South),
        new("北岭一排", "排", "N3", 6, 0, North),
        new("南河一排", "排", "S3", 7, 1, South),
        new("云杉班", "班", "N4", 8, 0, North),
        new("赤松班", "班", "S4", 9, 1, South),
        new("云杉一号", "员", "N5", 10, 0, new(66, 73)),
        new("云杉二号", "员", "N6", 10, 0, new(64, 79)),
        new("赤松一号", "员", "S5", 11, 1, new(77, 130)),
        new("赤松二号", "员", "S6", 11, 1, new(75, 135))
    ];

    public static readonly Seat[] Seats = BuildRoster();
    private static readonly int[] FieldSeats = Enumerable.Range(0, Seats.Length).Where(id => Seats[id].Field).ToArray();
    private static readonly Dictionary<int, int> TeamIndices = FieldSeats
        .Select((id, index) => (id, index)).ToDictionary(pair => pair.id, pair => pair.index);
    public static readonly int[][] Children = Enumerable.Range(0, Seats.Length)
        .Select(id => Enumerable.Range(0, Seats.Length).Where(child => Seats[child].Parent == id).ToArray()).ToArray();

    private static Seat[] BuildRoster()
    {
        var roster = OriginalSeats.ToList();
        string[] grades = ["军", "师", "旅", "营", "连", "排", "班", "员"];
        string[] sequence = ["一", "二", "三"];
        var secondDivision = roster.Count;
        roster.Add(new("石杉师", "师", "D2", 0, -1, new(83, 103)));
        roster.Add(new("西云旅", "旅", "WN0", secondDivision, 0, new(40, 94)));
        roster.Add(new("东湾团", "团", "ES0", secondDivision, 1, new(100, 149)));
        foreach (int formation in new[] { 2, 3, secondDivision + 1, secondDivision + 2 }) Expand(formation, 2);
        return roster.ToArray();

        void Expand(int parent, int depth)
        {
            if (depth == 7) return;
            var childIds = roster.Select((seat, id) => (seat, id)).Where(entry => entry.seat.Parent == parent)
                .Select(entry => entry.id).ToList();
            int count = depth == 6 ? 3 : 2;
            var origin = roster[parent];
            for (int slot = childIds.Count; slot < count; slot++)
            {
                string grade = grades[depth + 1];
                string name = depth == 6 ? $"{origin.Name}·{sequence[slot]}号" : $"{origin.Name}{sequence[slot]}{grade}";
                double offset = (8 - depth) * (slot == 0 ? -.88 : .74);
                Km home = new(origin.Home.X + offset, origin.Home.Y + offset * (origin.Branch == 0 ? -.55 : .7));
                childIds.Add(roster.Count);
                roster.Add(new(name, grade, $"{origin.Code}.{slot + 1}", parent, origin.Branch, home));
            }
            foreach (int child in childIds) Expand(child, depth + 1);
        }
    }

    public static string SeatPath(int id)
    {
        var parts = new Stack<string>();
        while (id >= 0)
        {
            parts.Push(Seats[id].Name);
            id = Seats[id].Parent;
        }
        return string.Join(" › ", parts);
    }

    public static string RosterCaption => $"2 师 · 4 旅团 · {Seats.Count(seat => seat.Grade == "营")} 营 · {Seats.Count(seat => seat.Grade == "连")} 连 · " +
        $"{Seats.Count(seat => seat.Grade == "排")} 排 · {Seats.Count(seat => seat.Grade == "班")} 班 · {FieldSeats.Length} 组员";

    public Team FieldTeam(int id) => Teams[TeamIndices[id]];
    public void EnsureRoster()
    {
        if (Teams.Length < FieldSeats.Length)
            Teams = Teams.Concat(FieldSeats.Skip(Teams.Length).Select(id => new Team { Position = Seats[id].Home })).ToArray();
    }

    public static Campaign Create(int scenario)
    {
        var result = new Campaign
        {
            Scenario = scenario,
            Reserve = Exercises[scenario].Stock,
            Teams = FieldSeats.Select(id => new Team { Position = Seats[id].Home }).ToArray()
        };
        result.Messages.Add(new(-1, 0, 0, "演习开始。两座中继站均待现场核验。"));
        return result;
    }

    public static bool IsWithin(int from, int unit)
    {
        while (unit >= 0 && unit != from) unit = Seats[unit].Parent;
        return unit == from;
    }

    public static int[] BranchTeams(int site) => FieldSeats.Where(id => Seats[id].Branch == site).ToArray();

    public bool InScope(int seat, int site) => Seats[seat].Branch is -1 || Seats[seat].Branch == site;
    public bool CanDispatch(int site) => !Finished && Seat == 0 && CanStart(site);
    private bool CanStart(int site) => Stations[site].Team < 0 && Dispatches.All(order => order.Site != site);

    public void Start(int site, Km? waypoint, bool autonomous = false, int? viaDivision = null)
    {
        if (!CanStart(site) || Finished || (!autonomous && Seat != 0)) return;
        var teams = BranchTeams(site);
        var first = teams.FirstOrDefault(id => IsWithin(Seat, id), teams[0]);
        var preferred = viaDivision is int divisionChoice && Children[0].Contains(divisionChoice)
            ? teams.First(team => IsWithin(divisionChoice, team))
            : Preferences.GetValueOrDefault(site, first);
        int division = Children[0].Single(id => IsWithin(id, preferred));
        Dispatches.Add(new(site, division, Minute + 5, preferred, waypoint));
        Log(0, $"已向{Seats[division].Name}发出{Sites[site].Name}的恢复任务。");
    }

    public Dispatch? Inbox(int site) =>
        Dispatches.FirstOrDefault(order => order.Site == site && order.Recipient == Seat && order.Due <= Minute);

    public int[] DelegationChoices(int site, int seat) =>
        Children[seat].Where(child => BranchTeams(site).Any(team => IsWithin(child, team))).ToArray();

    public int NextRecipient(Dispatch order) => Children[order.Recipient].Single(unit =>
        IsWithin(unit, order.Preferred ?? BranchTeams(order.Site)[0]));

    public void Forward(Dispatch order, int? preferred = null)
    {
        var recipient = Seats[order.Recipient];
        Dispatches.Remove(order);
        if (recipient.Field)
        {
            var station = Stations[order.Site];
            station.Team = order.Recipient;
            station.Waypoint = order.Waypoint;
            var team = FieldTeam(order.Recipient);
            team.Site = order.Site;
            team.Destination = null;
            Report(order.Recipient, order.Site, "已接单，前往中继站。", 1, true);
            station.Stage = 1;
            return;
        }

        var assigned = order.Preferred ?? BranchTeams(order.Site)[0];
        if (preferred is int choice && DelegationChoices(order.Site, order.Recipient).Contains(choice))
        {
            assigned = BranchTeams(order.Site).First(team => IsWithin(choice, team));
            Preferences[order.Site] = assigned;
        }
        int next = NextRecipient(order with { Preferred = assigned });
        Dispatches.Add(order with { Recipient = next, Due = Minute + 5, Preferred = assigned });
        Log(order.Recipient, $"{Sites[order.Site].Name}的任务已转交{Seats[next].Name}。");
    }

    public int? SupplyRecipient(int site)
    {
        if (Stations[site].Team >= 12) return Stations[site].Team;
        return Dispatches.FirstOrDefault(order => order.Site == site)?.Preferred;
    }

    public bool SuppliesEnRoute(int site) =>
        Deliveries.Any(delivery => delivery.Site == site || delivery.Team == SupplyRecipient(site));

    public bool HasContingency(int site) => SuppliesEnRoute(site) ||
        (SupplyRecipient(site) is int team && ContingencySent.Contains(team));

    public int? LatestSupplyRequest(int site) => Reports(0).LastOrDefault(message =>
        message.Site == site && message.Text.Contains("加急备件申请", StringComparison.Ordinal))?.Happened;

    public bool SuppliedSince(int site, int requestedAt) => SuppliesEnRoute(site) || Reports(0).Any(message =>
        message.Site == site && message.Happened >= requestedAt && message.Text.Contains("已签收", StringComparison.Ordinal));

    public bool CanSupply(int site) =>
        Seat == 0 && !Finished && Reserve > 0 && SupplyRecipient(site) is int team &&
        !SuppliesEnRoute(site);

    public void Supply(int site, bool autonomous = false)
    {
        if (Finished || (!autonomous && Seat != 0) || Reserve == 0 || SupplyRecipient(site) is not int team ||
            SuppliesEnRoute(site)) return;
        Reserve--;
        ContingencySent.Add(team);
        Deliveries.Add(new(team, Minute + 15, site));
        Log(0, $"已向{Sites[site].Name}的执行组调拨 1 件备件，预计 15 分钟送达。");
    }

    public bool CanWork(int site)
    {
        var station = Stations[site];
        return !Finished && station.Team == Seat &&
            (station.Stage == 2 || (station.Stage == 3 && FieldTeam(Seat).Stock > 0));
    }

    public void Work(int site, bool autonomous = false)
    {
        var station = Stations[site];
        var team = FieldTeam(station.Team);
        if (station.Stage == 2)
        {
            station.Stage = 3;
            Report(station.Team, site, "核验完成，需要更换信号模块。", 3);
            if (team.Stock == 0 && autonomous) Request(site);
        }
        else if (station.Stage == 3 && team.Stock > 0)
        {
            team.Stock--;
            station.Stage = 4;
            station.StableTicks = 0;
            Report(station.Team, site, "模块已更换，开始连续性检验。", 4);
        }
    }

    public void Request(int site)
    {
        var team = Stations[site].Team;
        if (team < 12 || Messages.Any(message => message.Team == team && message.Text.Contains("请求备件")
            && message.Happened >= Minute - 15)) return;
        Report(team, site, "请求备件，等待调拨。", 3);
        Messages.Add(new(0, Minute, Minute + 10, $"{Sites[site].Name} · 加急备件申请，执行组等待备件。", site, -1, null, team));
    }

    public bool CanRequestField(int site) => !Finished && Seats[Seat].Field && Stations[site].Team == Seat &&
        Stations[site].Stage == 3 && FieldTeam(Seat).Stock == 0 &&
        !Messages.Any(message => message.Team == Seat && message.Text.Contains("请求备件", StringComparison.Ordinal) &&
            message.Happened >= Minute - 15);

    public bool CanMoveField => !Finished && Seats[Seat].Field &&
        (FieldTeam(Seat).Site < 0 || Stations[FieldTeam(Seat).Site].Stage is 1 or 5);

    public void MoveField(Km destination)
    {
        if (!CanMoveField) return;
        var team = FieldTeam(Seat);
        if (team.Site >= 0 && Stations[team.Site].Stage == 1)
        {
            var station = Stations[team.Site];
            station.Waypoint = destination;
            station.WaitedAtWaypoint = false;
            Log(Seat, "已调整恢复任务的经由点。");
            return;
        }
        team.Destination = destination;
        Log(Seat, $"开始转移至 X {destination.X:F1} / Y {destination.Y:F1} 公里。");
    }

    public Km? FieldDestination(int seat)
    {
        if (!Seats[seat].Field) return null;
        var team = FieldTeam(seat);
        if (team.Site >= 0 && Stations[team.Site] is { Stage: 1 } active)
            return active.WaitedAtWaypoint ? Sites[team.Site].Position : active.Waypoint ?? Sites[team.Site].Position;
        return team.Destination;
    }

    private void ReportMovement(int id, Km position, bool arrived)
    {
        int due = Minute;
        string area = Terrain.Detailed(position) ? "演习区" : "低精度区域";
        string status = arrived ? "已到达" : "正在转移";
        string text = $"{Seats[id].Name} · {status} · {area} X {position.X:F1} / Y {position.Y:F1} km";
        for (int recipient = id; recipient >= 0; recipient = Seats[recipient].Parent)
        {
            Messages.Add(new(recipient, Minute, due, text, Position: position, Team: id));
            due += Definition.ReportLag;
        }
    }

    private void MoveTeam(Team team, Km next)
    {
        Km nearby = MapDistance.NearestCopy(next, team.Position);
        double distance = team.Position.Distance(nearby);
        double speed = (Scenario == 0 ? 19 : 16) * Terrain.Movement(team.Position, nearby);
        team.Position = distance <= speed ? next : MapDistance.Wrap(team.Position.Approach(nearby, speed / distance));
    }

    private void Log(int seat, string text) => Messages.Add(new(seat, Minute, Minute, text));

    private void Report(int sender, int site, string text, int stage, bool position = false)
    {
        var due = Minute;
        var body = $"{Sites[site].Name} · {text}";
        int team = Stations[site].Team;
        for (var recipient = sender; recipient >= 0; recipient = Seats[recipient].Parent)
        {
            Messages.Add(new(recipient, Minute, due, body, site, stage,
                position ? FieldTeam(team).Position : null, team));
            due += Definition.ReportLag;
        }
    }

    public IEnumerable<Message> Reports(int seat) =>
        Messages.Where(message => (message.Seat == seat || message.Seat == -1) && message.Due <= Minute);

    public int KnownStage(int seat, int site) =>
        Reports(seat).LastOrDefault(message => message.Site == site && message.Stage >= 0)?.Stage ?? 0;

    public Km KnownPosition(int seat, int team) => seat == team ? FieldTeam(team).Position :
        Reports(seat).LastOrDefault(message => message.Team == team && message.Position.HasValue)?.Position ?? Seats[team].Home;

    public Km KnownUnitPosition(int seat, int unit)
    {
        if (Seats[unit].Field) return KnownPosition(seat, unit);
        var assignment = Reports(seat).LastOrDefault(message =>
            message.Team >= 0 && message.Position.HasValue && IsWithin(unit, message.Team));
        return assignment?.Position ?? Seats[unit].Home;
    }

    public void Tick(bool delegatePlayer = false)
    {
        if (Finished) return;
        Minute += 5;
        if (Seat != 0 || delegatePlayer)
        {
            for (int site = 0; site < Stations.Length; site++)
            {
                Start(site, null, true);
                if (SupplyRecipient(site) is int team)
                {
                    bool pendingRequest = Stations[site].Stage == 3 && FieldTeam(team).Stock == 0 &&
                        Reports(0).Any(message => message.Site == site && message.Text.Contains("加急备件申请"));
                    if (pendingRequest || (!ContingencySent.Contains(team) && (site == 1 || Definition.Fault == 2)))
                        Supply(site, true);
                }
            }
        }

        foreach (var delivery in Deliveries.Where(delivery => delivery.Due <= Minute).ToArray())
        {
            Deliveries.Remove(delivery);
            int recipient = delivery.Site >= 0 ? SupplyRecipient(delivery.Site) ?? delivery.Team : delivery.Team;
            var team = FieldTeam(recipient);
            team.Stock++;
            ContingencySent.Add(recipient);
            Messages.Add(new(0, Minute, Minute, $"{Seats[recipient].Name}的备件已签收。", delivery.Site));
            Log(recipient, "收到 1 件备件。");
        }

        foreach (var order in Dispatches.Where(order => order.Due == Minute))
            Log(order.Recipient, $"收到{Sites[order.Site].Name}的恢复任务。");
        foreach (var order in Dispatches.Where(order => order.Due <= Minute && (order.Recipient != Seat || delegatePlayer)).ToArray())
            Forward(order);

        for (int site = 0; site < Stations.Length; site++)
        {
            var station = Stations[site];
            if (station.Team < 12) continue;
            var team = FieldTeam(station.Team);
            var target = Sites[site].Position;
            if (station.Stage == 1)
            {
                var next = !station.WaitedAtWaypoint ? station.Waypoint ?? target : target;
                MoveTeam(team, next);
                if (team.Position == next) station.WaitedAtWaypoint = true;
                if (team.Position == target)
                {
                    station.Stage = 2;
                    Report(station.Team, site, "已抵达，等待现场核验。", 2, true);
                }
                else Report(station.Team, site, "在途位置更新。", 1, true);
            }
            else if (station.Stage is 2 or 3 && (station.Team != Seat || delegatePlayer))
                Work(site, true);
            else if (station.Stage == 4)
            {
                station.StableTicks++;
                if (!station.FaultTriggered && (site == 1 || Definition.Fault == 2))
                {
                    station.FaultTriggered = true;
                    station.Stage = 3;
                    Report(station.Team, site, "二次故障，需要更换备用模块。", 3);
                    if (team.Stock == 0 && (station.Team != Seat || delegatePlayer)) Request(site);
                }
                else if (station.StableTicks >= 3)
                {
                    station.Stage = 5;
                    Report(station.Team, site, "连续 15 分钟在线。", 5);
                }
            }
        }

        foreach (int id in FieldSeats)
        {
            var team = FieldTeam(id);
            if (team.Destination is not Km destination) continue;
            MoveTeam(team, destination);
            bool arrived = team.Position == destination;
            ReportMovement(id, team.Position, arrived);
            if (arrived) team.Destination = null;
        }

        Won = Stations.All(station => station.Stage == 5);
        if (Finished)
            Messages.Add(new(-1, Minute, Minute, Won ? "演习完成，两座中继站均恢复联络。" : "时间用尽，演习结束。"));
    }

    public Campaign Copy() => JsonSerializer.Deserialize<Campaign>(JsonSerializer.Serialize(this))!;
    public Campaign Forecast(int minutes)
    {
        var projected = Copy();
        for (int offset = 0; offset < minutes && !projected.Finished; offset += 5) projected.Tick(true);
        return projected;
    }

    public static string Time(int minute) => TimeSpan.FromMinutes(480 + minute).ToString(@"hh\:mm");
    public static string StageName(int stage) => new[]
        { "等待回报", "前往站点", "到站待核验", "等待更换模块", "连续性检验", "联络稳定" }[stage];
}
