using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;

namespace SilentCorridor;

public partial class OperationsWindow
{
    private FieldBattle? field;
    private int fieldCommand;
    private static readonly int[] FieldSpeeds = [1, 4, 16, 64];
    private int speedIndex = 1;
    private ContextMenu? fieldMenu;
    private bool[] fieldContactState = [];
    private readonly Dictionary<int, FieldLoss> fieldLossState = [];
    private readonly Dictionary<(int Sector, bool Hostile, FieldLoss Loss), int> fieldLossTally = [];
    private int fieldLossFlushSecond = -1;
    private bool syncingAuto;
    private bool fieldEndRecorded;

    private void FillFieldControls()
    {
        var battle = field!;
        var roster = Recipients.SelectMany(battle.Roster).ToArray();
        var group = roster.Where(unit => unit.Active).ToArray();
        int moving = group.Count(unit => unit.Route.Count > 0);
        int active = battle.State.Units.Count(unit => unit.Active && !unit.Opposing);
        int hostile = battle.Enemies.Count();
        var area = battle.Area(selected);
        bool present = battle.Present(fieldCommand, selected);
        bool canAttackArea = battle.CanAttackArea(fieldCommand, selected);
        bool hasDefenders = area.Remaining > 0;
        string target = game.Scenario.Sectors[selected].Name;
        int orders = Enumerable.Range(0, game.Scenario.Sectors.Length).Count(battle.Complete);
        ObjectiveCount.Text = $"{orders} / {game.Scenario.Sectors.Length} 达成";
        FieldSelection.Text = $"{Campaign.Seats[fieldCommand].Name}  ·  {group.Length} 在队";
        FieldSelection.ToolTip = Campaign.SeatPath(fieldCommand);
        if (Multi) { FieldSelection.Text = $"编组指挥  ·  {group.Length} 在队"; FieldSelection.ToolTip = SelectionSummary.ToolTip; }
        int engaged = group.Count(unit => unit.Route.Count == 0 && battle.InContact(unit));
        int guarding = group.Count(unit => unit.Order == FieldOrder.Guard);
        int patrolling = group.Count(unit => unit.PatrolTrack.Count > 0);
        FieldActivity.Text = $"行进 {moving}   巡逻 {patrolling}   守备 {guarding}   交锋 {engaged}（全战区 {battle.TotalEngaged}）   自动指挥 {(battle.AutoCommand ? "开" : "关")}";
        syncingAuto = true;
        AutoCommandBox.IsChecked = battle.AutoCommand;
        AutoCommandBox.IsEnabled = !battle.Finished;
        syncingAuto = false;
        AssembleField.IsEnabled = group.Length > 0 && !battle.Finished;
        int wounded = group.Count(unit => unit.Wounded);
        int missing = roster.Count(unit => !unit.Active && unit.Loss == FieldLoss.Unrecorded);
        FieldCasualties.Text = $"在队 {group.Length}（含受伤 {wounded}）   撤离 {roster.Count(unit => unit.Loss == FieldLoss.Evacuated)}   阵亡 {roster.Count(unit => unit.Loss == FieldLoss.Fallen)}" +
            (missing > 0 ? $"   旧档未分类 {missing}" : "");
        SyncReaction(group);
        FieldReactionBox.IsEnabled = group.Length > 0 && !battle.Finished;
        double nearest = battle.NearestDefender(fieldCommand, selected);
        string nearestText = double.IsFinite(nearest) ? $"{nearest * 1000:0}" : "—";
        int reach = (int)Math.Round(FieldBattle.ContactReach * 1000);
        FieldInstructions.Text = moving > 0 ? $"{moving} 单位行进中。可随时右键改令；受阻单位会自动绕行。" :
            canAttackArea ? $"已有单位能攻击{target}守军。右键敌军或目标标记打开目标菜单。" :
            hasDefenders ? $"可下令攻击{target}守军；射程外单位会自动接近。最近 {nearestText} 米，交战射程 {reach} 米。" :
            present ? $"已进入{target}占领区。可在区内守备。" :
            "右键地面设航点，推进时间开始移动。进入射程即可攻击，进入轮廓才争夺占领。";
        if (Multi) FieldInstructions.Text = "右键统一下令   ·   Shift + 右拖追加   ·   Esc 单选";
        Formation.Text = $"全战区在场   北约 {active}    华约 {hostile}";
        Formation.ToolTip = null;
        ActionTitle.Text = target;
        OpposingFormation.Visibility = Visibility.Visible;
        OpposingFormation.Text = $"区内北约 {area.Friendly}  /  华约 {area.Opposing}    守军剩余 {area.Remaining}";
        GoalLabel.Text = game.Scenario.Sectors[selected].Objective == OperationOrder.Defend ? "守备目标" : "区域目标";
        GoalLabel.ToolTip = null;
        Progress.Text = battle.Goal(selected);
        CommandNotice.Visibility = Visibility.Collapsed;
        ClearField.Content = !hasDefenders ? "该区守军已清除" :
            canAttackArea ? "攻击该区守军" : "攻击该区守军（自动接近）";
        ClearField.IsEnabled = hasDefenders && group.Length > 0 && !battle.Finished;
        ClearField.ToolTip = !hasDefenders ? "让友军实际进入占领区。" :
            canAttackArea ? "射程内单位立即接令。" : $"射程外单位会自动接近；最近 {nearestText} 米 / 交战射程 {reach} 米。";
        ToolTipService.SetShowOnDisabled(ClearField, true);
        GuardField.IsEnabled = group.Length > 0 && !battle.Finished;
        GuardField.ToolTip = "停止选中单位的行进，在当前位置守备。";
        PatrolField.Content = patrolling > 0 ? "结束循环" : "往返巡逻";
        PatrolField.IsEnabled = !battle.Finished && (patrolling > 0 || group.Any(unit => unit.Waypoints.Count >= 2));
        StopField.IsEnabled = group.Any(unit => unit.Order != FieldOrder.Idle) && !battle.Finished;
        var guide = group.FirstOrDefault(unit => unit.Route.Count > 0);
        Map.SetCommandCoverage(group.Select(unit => unit.Position));
        Map.SetEnemyCoverage(battle.Enemies.Select(unit => unit.Position));
        Map.ContactFront = battle.ContactFront().ToArray();
        Map.CommandRoute = group.Length == 1 ? guide?.Route ?? [] : guide?.Waypoints ?? [];
        Map.CommandWaypoints = guide?.Waypoints ?? [];
        Map.CommandRouteOrigin = guide is null ? null : group.Length == 1 || Multi ? guide.Position : battle.Position(fieldCommand);
        Map.BranchRoutes = [];
        Map.PendingWaypoints = Map.PinStops = [];
        Map.AutomaticRoute = false;
        RefreshRouteControls();
        int recovering = group.Count(unit => unit.BlockedTicks >= 6 || unit.Stalled);
        FieldRouteStatus.Visibility = guide is null && recovering == 0 ? Visibility.Collapsed : Visibility.Visible;
        if (recovering > 0)
        {
            FieldRouteStatus.Text = $"{recovering} 个单位正在自动绕行，无需手动改道。";
            FieldRouteStatus.ToolTip = "系统会尝试侧移、重新寻路和脱困；继续推进时间即可。";
        }
        else if (guide is not null)
        {
            var estimate = battle.Estimate(guide);
            string routeLabel = group.Length == 1 ? "剩余路线" : "组员路线示例";
            FieldRouteStatus.Text = $"{routeLabel} {MapDistance.Caption(estimate.Km)} · 升 {estimate.Gain:0} / 降 {estimate.Loss:0} 米\n预计 {TimeSpan.FromSeconds(estimate.Seconds).ToString(@"h\:mm\:ss")} 到达";
            FieldRouteStatus.ToolTip = $"按{Campaign.Seats[guide.Id].Name}的路径估算，未计临时等待。圆圈是编组航点。";
        }
        UpdateProgress();
        RefreshPlanPanel();
        RefreshFieldClock();
    }

    private void RefreshFieldClock()
    {
        var battle = field!;
        Clock.Text = TimeSpan.FromSeconds(8 * 3600 + battle.State.Seconds).ToString(@"hh\:mm\:ss");
        ClockState.Text = battle.Won ? "演习胜利" : battle.Finished ? "演习结束" :
            $"{(timer.IsEnabled ? "推进中" : "已暂停")} · {FieldSpeeds[speedIndex]}×";
        Run.Content = timer.IsEnabled ? "暂停" : "推进时间";
        Step.Content = CloseView ? "单步 1 秒" : "单步 5 秒";
        FieldSpeed.Content = $"{FieldSpeeds[speedIndex]}×";
        Run.IsEnabled = Step.IsEnabled = !battle.Finished;
        Run.BorderBrush = Run.IsEnabled ? accent : inactive;
    }

    private void FieldSpeed_Click(object sender, RoutedEventArgs e)
    {
        if (MassMode)
        {
            SetMassSpeed((massSpeed + 1) % CampaignSpeeds.Length);
            return;
        }
        if (field is null) return;
        speedIndex = (speedIndex + 1) % FieldSpeeds.Length;
        RefreshMapMode();
    }

    private string FieldStatus(int sector)
    {
        var battle = field!;
        var area = battle.Area(sector);
        if (battle.Complete(sector)) return "目标达成";
        if (area.Friendly == 0) return "待进驻";
        if (game.Scenario.Sectors[sector].Objective == OperationOrder.Defend && area.Opposing == 0)
            return area.Held > 0 ? $"守备 {area.Held} 秒" : "待守备";
        return area.Remaining > 0 ? $"守军 {area.Remaining}" : "待确认";
    }

    private IEnumerable<MapFormation> FieldContacts()
    {
        foreach (var group in field!.Enemies.GroupBy(unit => unit.Sector))
        {
            var sector = game.Scenario.Sectors[group.Key];
            string title = sector.Opponent?.Name ?? sector.Name;
            Km position = new(group.Average(unit => unit.Position.X), group.Average(unit => unit.Position.Y));
            yield return new(null, $"{title} · {group.Count()}", "班", position, 0, MapAllegiance.WarsawPact,
                sector.Opponent?.Symbol ?? UnitSymbol.Infantry, group.Key);
            foreach (var unit in group)
                yield return new(unit.Id, $"华约 {Math.Abs(unit.Id):00} 号", "员", unit.Position, 0,
                    MapAllegiance.WarsawPact, UnitSymbol.Infantry, group.Key, field.InContact(unit));
        }
    }

    private void SelectFieldUnit(int id)
    {
        if (MassMode) { MassSelect(id); return; }
        if (field is null || !Campaign.IsWithin(game.State.Seat, id)) return;
        SetPicked([id]);
        fieldCommand = id;
        SyncRosterSelection();
        Refresh();
    }

    private void ChooseField_Click(object sender, RoutedEventArgs e)
    {
        if (MassMode) { OpenMassSeatPicker(assign: true); return; }
        RosterPanel.Visibility = Visibility.Visible;
        RosterExpander.IsExpanded = true;
        RosterSearch.Focus();
        RosterSearch.SelectAll();
    }

    private void LocateField_Click(object sender, RoutedEventArgs e)
    {
        if (MassMode) { FocusMass(); return; }
        if (field is null) return;
        Km position = field.Position(fieldCommand);
        double width = Campaign.Seats[fieldCommand].Grade switch
        {
            "军" => 235, "师" => 95, "旅" or "团" => 30, "营" => 12,
            "连" => 4, "排" => 2, "班" => .7, _ => .25
        };
        Map.CenterOn(position, Map.ActualWidth / width);
    }

    private void IssueFieldWaypoint(Km position, bool append)
    {
        if (MassMode) { IssueMassWaypoint(position, append); return; }
        if (field is null) return;
        if (Map.PlottingPlan) { AddPlanPoint(position); return; }
        bool issued = ApplyFieldOrder(id => field.Move(id, position, append));
        Notice.Text = issued
            ? (append ? "已追加航点" : "已下达航点 · 推进时间查看移动")
            : "当前部队无法接收航点";
        Refresh();
    }

    private void GuardField_Click(object sender, RoutedEventArgs e)
    {
        if (MassMode) { MassHold(); return; }
        if (!ApplyFieldOrder(id => field!.Guard(id))) return;
        Notice.Text = "已下令停止行进并在当前位置守备";
        Refresh();
    }

    private void StopField_Click(object sender, RoutedEventArgs e)
    {
        if (MassMode) { MassHold(defend: false); return; }
        if (!ApplyFieldOrder(id => field!.Stop(id))) return;
        Notice.Text = "已取消选中部队的移动和任务";
        Refresh();
    }

    private void PatrolField_Click(object sender, RoutedEventArgs e)
    {
        if (field is not { } battle) return;
        bool active = Recipients.SelectMany(battle.Group).Any(unit => unit.PatrolTrack.Count > 0);
        if (!ApplyFieldOrder(id => battle.SetPatrol(id, !active))) return;
        Notice.Text = active ? "已结束巡逻循环，继续走完当前路线" : "已开始沿已设航点往返巡逻";
        Refresh();
    }

    private void ClearField_Click(object sender, RoutedEventArgs e)
    {
        if (MassMode) { MassClear(); return; }
        if (field is not { } battle || !ApplyFieldOrder(id => battle.ClearArea(id, selected))) return;
        Notice.Text = $"{game.Scenario.Sectors[selected].Name} · 已下令攻击，射程外单位将自动接近";
        Refresh();
    }

    private void AssembleField_Click(object sender, RoutedEventArgs e)
    {
        if (MassMode) { MassAssemble(); return; }
        if (field is not { } battle || !ApplyFieldOrder(id => battle.Assemble(id, battle.FormationCenter(id)))) return;
        Notice.Text = "已下令在现位置集合";
        Refresh();
    }

    private void AutoCommand_Changed(object sender, RoutedEventArgs e)
    {
        if (MassMode)
        {
            if (syncingAuto) return;
            if (massField is not null) massField.AutoCommand = AutoCommandBox.IsChecked == true;
            Notice.Text = AutoCommandBox.IsChecked == true ? "自动指挥已开启" : "本方自动指挥已关闭，已下达的命令继续执行";
            RefreshMass();
            return;
        }
        if (syncingAuto || field is null) return;
        field.AutoCommand = AutoCommandBox.IsChecked == true;
        Notice.Text = field.AutoCommand ? "自动指挥已开启：无人接管的编队会自行推进" : "自动指挥已关闭";
        Refresh();
    }

    private void OpenFieldContact(MapFormation contact)
    {
        if (field is not { } battle || contact.Sector is not int sector) return;
        timer.Stop();
        RefreshFieldClock();
        var menu = new ContextMenu { PlacementTarget = Map, Placement = PlacementMode.MousePoint };
        fieldMenu = menu;
        string name = game.Scenario.Sectors[sector].Name;
        if (contact.Id is int target)
            menu.Items.Add(FieldAttackItem(battle, sector, target, contact.Name));
        else
        {
            bool inRange = battle.CanAttackArea(fieldCommand, sector);
            bool defenders = battle.Area(sector).Remaining > 0;
            double nearest = battle.NearestDefender(fieldCommand, sector);
            string nearestText = double.IsFinite(nearest) ? $"{nearest * 1000:0}" : "—";
            int reach = (int)Math.Round(FieldBattle.ContactReach * 1000);
            var clear = new MenuItem
            {
                Header = !defenders ? $"{name} · 守军已清除" :
                    inRange ? $"攻击该区守军 · {name}" : $"攻击该区守军 · 将自动接近（最近 {nearestText}/{reach} 米）",
                IsEnabled = defenders && !battle.Finished,
                ToolTip = !defenders ? "让友军实际进入占领区。" :
                    inRange ? "射程内单位将接令攻击。" : $"射程外单位会自动接近；最近守军 {nearestText} 米，交战射程 {reach} 米。"
            };
            clear.Click += (_, _) => { Select(sector); ClearField_Click(this, new()); };
            menu.Items.Add(clear);
            var targets = new MenuItem { Header = "选择单个目标" };
            foreach (var opponent in battle.Enemies.Where(unit => unit.Sector == sector).OrderByDescending(unit => battle.CanAttack(fieldCommand, unit.Id)))
                targets.Items.Add(FieldAttackItem(battle, sector, opponent.Id, $"华约 {Math.Abs(opponent.Id):00} 号"));
            menu.Items.Add(targets);
        }
        var waypoint = new MenuItem { Header = "移向标记位置" };
        waypoint.Click += (_, _) => IssueFieldWaypoint(contact.Position, false);
        menu.Items.Add(waypoint);
        var inspect = new MenuItem { Header = $"定位区域 · {name}" };
        inspect.Click += (_, _) => { Select(sector); OpenTown(true); };
        menu.Items.Add(inspect);
        var personnel = new MenuItem { Header = "查看此处敌方单兵" };
        personnel.Click += (_, _) => Map.ShowPersonnel(contact.Position);
        menu.Items.Add(personnel);
        menu.IsOpen = true;
    }

    private MenuItem FieldAttackItem(FieldBattle battle, int sector, int enemy, string name)
    {
        int inRange = battle.AttackersInRange(fieldCommand, enemy);
        double distance = battle.DistanceTo(fieldCommand, enemy);
        string distanceText = double.IsFinite(distance) ? $"{distance * 1000:0}" : "—";
        int reach = (int)Math.Round(FieldBattle.ContactReach * 1000);
        var attack = new MenuItem
        {
            Header = inRange > 0 ? $"攻击 · {name}（{inRange} 单位在射程内）" : $"攻击 · {name}（距 {distanceText} 米，将自动接近）",
            IsEnabled = !battle.Finished
        };
        attack.Click += (_, _) =>
        {
            if (battle != field || !ApplyFieldOrder(id => battle.Attack(id, enemy))) return;
            Select(sector);
            Notice.Text = $"已指定目标 · {name}";
        };
        return attack;
    }

    private void AdvanceField(bool running)
    {
        var battle = field!;
        var completed = Enumerable.Range(0, game.Scenario.Sectors.Length).Select(battle.Complete).ToArray();
        var phases = battle.State.CommandPlans.SelectMany(plan => plan.Phases.Select((phase, index) => (plan.Owner, phase, index)))
            .Where(entry => entry.phase.Status == FieldPhaseStatus.Running).ToArray();
        int seconds = running ? Math.Max(1, FieldSpeeds[speedIndex] / 4) : CloseView ? 1 : 5;
        battle.Advance(seconds);
        TrackContacts(battle);
        TrackLosses(battle);
        FlushLosses(battle);
        for (int i = 0; i < completed.Length; i++)
            if (completed[i] != battle.Complete(i))
                Record($"{game.Scenario.Sectors[i].Name} · {(battle.Complete(i) ? "目标达成" : "目标失守")}");
        foreach (var entry in phases)
            if (entry.phase.Status != FieldPhaseStatus.Running)
                Record($"{Campaign.Seats[entry.Owner].Name} · 第 {entry.index + 1} 阶段{(entry.phase.Status == FieldPhaseStatus.Complete ? "完成" : "中断")}");
        if (battle.Finished)
        {
            timer.Stop();
            if (!fieldEndRecorded)
            {
                fieldEndRecorded = true;
                Record(battle.Won ? "演习结束 · 全部目标达成" : "演习结束 · 未达成全部目标");
            }
            Notice.Text = battle.Won ? "全部区域目标已达成" : "演习结束";
        }
        Refresh();

    }

    private void TrackContacts(FieldBattle battle)
    {
        if (fieldContactState.Length != game.Scenario.Sectors.Length)
            fieldContactState = new bool[game.Scenario.Sectors.Length];
        for (int index = 0; index < fieldContactState.Length; index++)
        {
            bool now = battle.SectorInContact(index);
            if (now == fieldContactState[index]) continue;
            fieldContactState[index] = now;
            Record($"{game.Scenario.Sectors[index].Name} · {(now ? "接战" : "脱离接触")}");
        }
    }

    private void TrackLosses(FieldBattle battle)
    {
        foreach (var unit in battle.State.Units)
        {
            if (unit.Loss == FieldLoss.Unrecorded) continue;
            if (fieldLossState.TryGetValue(unit.Id, out var previous) && previous == unit.Loss) continue;
            fieldLossState[unit.Id] = unit.Loss;
            int sector = unit.Opposing ? unit.Sector : battle.SectorAt(unit.Position);
            var key = (sector, unit.Opposing, unit.Loss);
            fieldLossTally[key] = fieldLossTally.GetValueOrDefault(key) + 1;
        }
    }

    private void FlushLosses(FieldBattle battle)
    {
        bool anyContact = false;
        for (int index = 0; index < fieldContactState.Length; index++)
            if (fieldContactState[index]) { anyContact = true; break; }
        if (battle.State.Seconds - fieldLossFlushSecond < 12 && !battle.Finished && anyContact) return;
        if (fieldLossTally.Count > 0)
        {
            foreach (var group in fieldLossTally.GroupBy(entry => entry.Key.Sector).OrderBy(entry => entry.Key))
            {
                string place = group.Key >= 0 ? game.Scenario.Sectors[group.Key].Name : "全战区";
                int North(FieldLoss loss) => group.Where(entry => !entry.Key.Hostile && entry.Key.Loss == loss).Sum(entry => entry.Value);
                int East(FieldLoss loss) => group.Where(entry => entry.Key.Hostile && entry.Key.Loss == loss).Sum(entry => entry.Value);
                var parts = new List<string>();
                if (North(FieldLoss.Fallen) + North(FieldLoss.Evacuated) > 0)
                    parts.Add($"北约 阵亡 {North(FieldLoss.Fallen)} / 撤离 {North(FieldLoss.Evacuated)}");
                if (East(FieldLoss.Fallen) + East(FieldLoss.Evacuated) > 0)
                    parts.Add($"华约 阵亡 {East(FieldLoss.Fallen)} / 撤离 {East(FieldLoss.Evacuated)}");
                if (parts.Count > 0) Record($"{place} 交火损失 · {string.Join(" · ", parts)}");
            }
            fieldLossTally.Clear();
        }
        fieldLossFlushSecond = battle.State.Seconds;
    }

    private void Record(string message)
    {
        if (field is null) return;
        game.State.Journal.Add(new(field.State.Seconds / Operations.SecondsPerTurn, message, field.State.Seconds));
    }

    private void VerifyFieldControls()
    {
        static void Require(bool success, string message)
        {
            if (!success) throw new InvalidOperationException(message);
        }

        Open(new(scenarios[0]), true);
        var battle = field!;
        Require(Map.DirectOrders && FieldControls.Visibility == Visibility.Visible && Run.IsEnabled, "Direct field mode is unavailable.");
        var area = game.Scenario.Sectors[0];
        var layout = area.Layout;
        int memberId = battle.Group(area.DefaultCommand).First().Id;
        RosterRank.SelectedIndex = 8;
        RosterSearch.Text = Campaign.Seats[memberId].Code;
        var entry = rosterNodes.GetValueOrDefault(memberId);
        Require(Map.DisplayGrade == "员" && entry is not null, "Roster search or grade lock did not expose the requested soldier.");
        entry!.IsSelected = true;
        Require(fieldCommand == memberId, "A roster selection did not choose the exact soldier.");
        Map.FrameMapCoordinate(layout.Center, 12);
        Require(Map.SelectAt(Map.ViewportPoint(battle.Position(memberId))) && formationChoices?.Items.Count > 1,
            "Overlapping formations did not offer distinct choices.");
        formationChoices!.IsOpen = false;
        ResetRoster();
        SelectFieldUnit(area.DefaultCommand);
        RosterChildren.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        RosterSearch.Text = Campaign.Seats[memberId].Code;
        Require(rosterNodes.ContainsKey(memberId) && rosterNodes[0].IsExpanded &&
            rosterNodes[Campaign.Seats[memberId].Parent].IsExpanded,
            "Search remained limited to the previously opened direct subordinates.");
        ResetRoster();
        Map.FrameMapCoordinate(layout.Center, Map.ActualWidth / .72);
        Require(Map.FieldGrade == "班" && Map.ShownFieldSymbols().All(symbol =>
            symbol.Grade != "员"), "A town overview showed soldiers instead of squads.");
        var markers = Map.ShownFieldSymbols().Where(symbol => symbol.Allegiance == MapAllegiance.Nato &&
            symbol.Id.HasValue && symbol.Grade == "班").Take(2).ToArray();
        Require(markers.Length == 2, "No classic group available for selection.");
        var first = Map.ViewportPoint(markers[0].Position);
        var second = Map.ViewportPoint(markers[1].Position);
        var bounds = new Rect(first, second);
        bounds.Inflate(6, 6);
        var hits = Map.HitBox(bounds);
        Require(markers.All(m => hits.Contains(m.Id!.Value)), "Classic marquee missed a visible squad.");
        SelectBox(hits, false);
        Require(Multi, "Classic selection discarded the second unit.");
        IssueFieldWaypoint(layout.At(-250, 166), false);
        Require(picked.All(id => battle.Group(id).All(u => u.Route.Count > 0)), "Classic group order failed.");
        StopField_Click(this, new());
        SelectFieldUnit(area.DefaultCommand);
        var marker = Map.ShownFieldSymbols().First(symbol => symbol.Sector == 0);
        Map.OrderAt(Map.ViewportPoint(marker.Position) + new Vector(42, 10), false);
        Require(fieldMenu?.Items[0] is MenuItem { IsEnabled: true, Header: string header } && header.Contains("自动接近"),
            "The enemy name did not offer an out-of-range attack.");
        fieldMenu!.IsOpen = false;
        Map.FrameMapCoordinate(layout.Center, Map.ActualWidth / .25);
        Require(Map.FieldGrade == "员" && Map.ShownFieldSymbols().Any(symbol =>
            symbol.Grade == "员" && symbol.Allegiance == MapAllegiance.WarsawPact), "Close zoom did not expose actual opposing soldiers.");
        RosterRank.SelectedIndex = 7;
        Map.FrameMapCoordinate(layout.Center, 5200);
        Require(Map.FieldGrade == "员" && Map.ShownFieldSymbols().Any(symbol => symbol.Grade == "员" && symbol.Allegiance == MapAllegiance.Nato) &&
            Map.ShownFieldSymbols().Any(symbol => symbol.Grade == "员" && symbol.Allegiance == MapAllegiance.WarsawPact),
            "A rank lock concealed personnel at maximum zoom.");
        ResetRoster();
        foreach (int id in new[] { 0, area.DefaultCommand, battle.Group(area.DefaultCommand).First().Id })
        {
            SelectFieldUnit(id);
            Map.FrameMapCoordinate(layout.Center, 900);
            Map.OrderAt(Map.ViewportPoint(layout.At(-250, 166)), false);
            Require(battle.Group(id).All(unit => unit.Route.Count > 0), "Selected hierarchy did not accept a waypoint.");
            StopField_Click(this, new());
        }
        SelectFieldUnit(area.DefaultCommand);
        FieldReactionBox.SelectedIndex = (int)FieldReaction.HoldFire;
        Require(battle.Group(fieldCommand).All(unit => unit.Reaction == FieldReaction.HoldFire), "The stance did not apply to the formation.");
        Require(ClearField.IsEnabled, "Area attack was not available before arrival.");
        AutoCommandBox.IsChecked = true;
        Require(battle.AutoCommand, "The auto-command toggle did not enable automation.");
        AutoCommandBox.IsChecked = false;
        Require(!battle.AutoCommand, "The auto-command toggle did not disable automation.");
        battle.Stop(fieldCommand);
        AssembleField.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        Require(battle.Group(fieldCommand).All(unit => unit.Order == FieldOrder.Assemble && unit.Route.Count > 0),
            "The assemble command did not assign routes.");
        StopField_Click(this, new());
        Map.OrderAt(Map.ViewportPoint(layout.At(-270, 25)), false);
        Map.OrderAt(Map.ViewportPoint(layout.At(-114, 90)), true);
        Require(battle.Group(fieldCommand).All(unit => unit.Waypoints.Count == 2), "The waypoint queue did not honor append.");
        Require(FieldRouteStatus.Visibility == Visibility.Visible && Map.CommandRouteOrigin.HasValue &&
            Map.CommandRouteOrigin == battle.Position(fieldCommand) &&
            Map.CommandRoute.SequenceEqual(Map.CommandWaypoints) && Map.CommandWaypoints.Count == 2,
            "The navigation panel did not distinguish a planned path from the formation waypoints.");
        PatrolField.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        Require(battle.Group(fieldCommand).All(unit => unit.PatrolTrack.Count > 0), "Patrol did not follow the planned waypoints.");
        Save_Click(this, new());
        Load_Click(this, new());
        Require(field?.Group(area.DefaultCommand).All(unit => unit.Waypoints.Count == 2 &&
            unit.Reaction == FieldReaction.HoldFire && unit.PatrolTrack.Count > 0) == true,
            "Waypoints, autonomous orders or patrol did not survive reload.");
        battle = field!;
        SelectFieldUnit(area.DefaultCommand);
        Require(battle.Move(fieldCommand, layout.Objective, false), "Could not issue objective route for the window test.");
        for (int tick = 0; tick < 260 && !battle.CanAttackArea(fieldCommand, 0); tick++) battle.Advance(1);
        battle.Advance(10);
        Refresh();
        Map.FrameMapCoordinate(layout.Center, 1320);
        var enemy = battle.Enemies.First(unit => unit.Sector == 0 && battle.CanAttack(fieldCommand, unit.Id));
        RosterRank.SelectedIndex = 8;
        Refresh();
        Map.OrderAt(Map.ViewportPoint(enemy.Position), false);
        Require(fieldMenu?.Items[0] is MenuItem { IsEnabled: true }, "No attack was offered by the enemy marker after arrival.");
        ((MenuItem)fieldMenu!.Items[0]).RaiseEvent(new RoutedEventArgs(MenuItem.ClickEvent));
        Require(battle.Group(fieldCommand).Any(unit => unit.Target == enemy.Id), "Right-click attack addressed the wrong contact.");
        fieldMenu.IsOpen = false;
        Map.OrderAt(Map.ViewportPoint(layout.Objective), false);
        Require(fieldMenu?.Items[0] is MenuItem { IsEnabled: true, Header: string objectiveHeader } && objectiveHeader.Contains("攻击该区守军"),
            "The objective marker did not open its target menu.");
        fieldMenu!.IsOpen = false;
        Require(ClearField.IsEnabled, "No area command was offered after arrival.");
        ClearField.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        battle.Advance(30);
        Refresh();
        Require(battle.Area(0).Remaining < (area.Opponent?.Units ?? 0), "The window-flow battle did not engage the opposing units.");
        SelectFieldUnit(0);
        FieldPlanButton.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        PlanPlot.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        Map.OrderAt(Map.ViewportPoint(layout.At(-210, -95)), false);
        Require(OpenedDraftIsVisible() && PlanApply.IsEnabled, "The command-plan map did not retain the assigned route.");
        PlanApply.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        Require(DisplayedPhase?.Status == FieldPhaseStatus.Running && !Map.PlottingPlan, "The window could not start the drafted phase.");
        RosterExpander.IsExpanded = false;
        Require(RosterPanel.Visibility == Visibility.Visible && !RosterExpander.IsExpanded,
            "Collapsing the roster should keep its reopenable header.");
        RosterExpander.IsExpanded = true;
        RosterToggle.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        Require(RosterPanel.Visibility == Visibility.Collapsed, "The toolbar did not hide the roster.");
        RosterToggle.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        Require(RosterPanel.Visibility == Visibility.Visible && RosterExpander.IsExpanded,
            "The roster panel could not be reopened after collapse.");
        System.IO.File.Delete(savePath);

        bool OpenedDraftIsVisible() => DisplayedPhase?.Branches.Single().Waypoints.Count == 1 && Map.DraftPlanRoutes.Count == 1;
    }
}
