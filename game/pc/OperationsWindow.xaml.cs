using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Threading;

namespace SilentCorridor;

public partial class OperationsWindow : Window
{
    private readonly IReadOnlyList<OperationScenario> scenarios;
    private readonly DispatcherTimer timer = new(DispatcherPriority.Background) { Interval = TimeSpan.FromMilliseconds(1380) };
    private readonly List<ObjectiveRow> rows = [];
    private List<OperationEvent>? displayedJournal;
    private int displayedReports;
    private readonly Dictionary<OperationSector, Km[]> areaOutlines = [];
    private readonly string savePath;
    private readonly Brush muted = Paint("#97ABBA");
    private readonly Brush accent = Paint("#F0BF87");
    private readonly Brush cyan = Paint("#9DD2DE");
    private readonly Brush green = Paint("#A2DABE");
    private readonly Brush red = Paint("#FFAA9F");
    private readonly Brush inactive = Paint("#344657");
    private readonly Brush background = Paint("#1A2936");
    private readonly Brush highlighted = Paint("#394039");
    private Operations game;
    private int selected;
    private int? draftFormation;
    private OperationOrder draft;
    private int townSector = -1;
    private int? townUnit;
    private bool townMarking;
    private ContextMenu? openTownMenu;
    private bool CloseView => Map.TownDetail && townSector >= 0 && Map.NearbyTown?.Id == game.Scenario.Sectors[townSector].Layout.Id;
    internal bool SuppressDialogs { get; set; }
    internal bool SuppressAutoCommand { get; set; }

    internal void OpenMassPreview()
    {
        var scenario = scenarios.FirstOrDefault(item => item.Mass);
        if (scenario is not null) OpenMass(new Operations(scenario));
    }

    private sealed record ObjectiveRow(Button Button, TextBlock Name, TextBlock Description, TextBlock Status);

    internal OperationsWindow(IReadOnlyList<OperationScenario> scenarios, string? checkSave = null)
    {
        this.scenarios = scenarios;
        savePath = checkSave ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "SilentCorridor", "存档", "战役进度.json");
        game = new(scenarios[0]);
        InitializeComponent();
        InitializeRoster();
        Map.SelectSite += i => { if (FreeMode) ChooseSite(i, false); else Select(i); };
        Map.SitePicked += PlaceSite;
        Map.ReportsChosen += OpenReports;
        TopMapBar.SizeChanged += (_, _) => AdaptMapBar();
        Map.SelectionNode = SelectionNode;
        Map.BoxSelected += SelectBox;
        Deactivated += (_, _) => Map.CancelBox();
        Map.SelectUnit += SelectOperationalUnit;
        Map.MassSoldierSelected += SelectMassSoldier;
        Map.MassSoldierCommand += OpenMassSoldierContact;
        Map.CameraChanged += QueueMassMapRefresh;
        massCameraRefresh.Tick += (_, _) =>
        {
            massCameraRefresh.Stop();
            if (MassMode) RefreshMassView();
        };
        Map.ChooseFormation += OpenFormationChoices;
        Map.SelectTownUnit += SelectTownUnit;
        Map.TownCommand += HandleTownCommand;
        Map.FormationCommand += HandleFormationCommand;
        Map.InspectFormation += formation => MapReadout.Text = MassMode
            ? $"{(formation.Allegiance == MapAllegiance.Nato ? "北约" : "华约")} · {formation.Name}"
            : $"华约  ·  {formation.Name}  ·  {SymbolName(formation.Symbol)}";
        Map.FieldWaypoint += IssueFieldWaypoint;
        Map.OpenTheater += () => Map.FrameObjectives();
        Map.ScaleBandChanged += RefreshMapMode;
        Map.MeasurementChanged += message =>
        {
            MapReadout.Text = message.Length > 0 ? message : CloseView
                ? "左键选中 · 右键移动或选敌 · Shift+右键追加航点"
                : "左键选区或指定受令单位 · 右键敌军查看命令 · 顶部可换席";
            Ruler.BorderBrush = Map.Measuring ? accent : inactive;
        };
        Map.Inspect += position =>
        {
            if (Map.Measuring) return;
            if (MassMode && massField is { } battle)
            {
                var ground = battle.InspectTerrain(position);
                MapReadout.Text = ground.Exposure is double exposure
                    ? $"{ground.Surface} · 高程 {ground.Height:F0} 米 · 地形承伤 {exposure:P0}" : ground.Surface;
                return;
            }
            if (CloseView && Map.FocusTown is TownLayout town)
            {
                var ground = TownGround.For(town);
                MapReadout.Text = ground.BuildingAt(position) is { } building
                    ? $"建筑 {building.WidthMeters:F1} × {building.LengthMeters:F1} 米 · 最近墙距 {ground.NearestWallGap(building):F1} 米"
                    : $"{town.Name} · 高程 {ground.Height(position):F1} 米";
                return;
            }
            MapReadout.Text = Terrain.Detailed(position)
                ? $"X {position.X:F1} / Y {position.Y:F1} km   ·   高程 {Terrain.Elevation(position)} m"
                : TheaterMap.GeoLabel(position);
        };
        timer.Tick += (_, _) => Advance(true);
        ProgressTrack.SizeChanged += (_, _) => UpdateProgress();
        PreviewKeyDown += OnKey;
        Closed += (_, _) => { timer.Stop(); massCameraRefresh.Stop(); };
        Open(game, true);
    }

    private static SolidColorBrush Paint(string hex)
    {
        var brush = new SolidColorBrush((Color)ColorConverter.ConvertFromString(hex));
        brush.Freeze();
        return brush;
    }

    private void Open(Operations session, bool startField = false)
    {
        timer.Stop();
        Map.CancelBox();
        SetPicked([]);
        MassMode = session.Scenario.Mass;
        if (MassMode)
        {
            OpenMass(session);
            return;
        }
        MassMode = false;
        SetFreeControls(false);
        DispatchPanel.Visibility = Visibility.Collapsed;
        syncingRoster = true;
        InitializeRoster();
        syncingRoster = false;
        SelectedUnitReadout.Visibility = Visibility.Collapsed;
        RosterRank.IsEnabled = true;
        FieldReactionRow.Visibility = Visibility.Visible;
        ClassicObjectiveDetail.Visibility = Visibility.Visible;
        AutoCommandBox.ToolTip = "开启后，未被玩家下令的编队会自行推进、攻击和守备。";
        FieldSpeed.ToolTip = "切换速度 · 1×、4×、16×、64×";
        PatrolField.Visibility = Visibility.Visible;
        SeatButton.IsEnabled = true;
        GuardField.IsEnabled = PatrolField.IsEnabled = StopField.IsEnabled = true;
        AssembleField.IsEnabled = ChooseField.IsEnabled = ClearField.IsEnabled = true;
        AssembleField.Content = "集合（就地）";
        AssembleField.ToolTip = "让选中编队在当前区域就近集结。";
        FieldReactionBox.IsEnabled = true;
        AutoCommandBox.IsEnabled = true;
        Map.DisplayGrade = null;
        Map.ResetMassSymbols();
        Map.MassSelection = null;
        Map.MassSelectionName = null;
        Map.MassSelectionEntity = null;
        Map.MassLayers = false;
        Map.HighlightFormations = [];
        var battle = session.State.Field is not null || startField ? new FieldBattle(session.Scenario, session.State.Field) : null;
        game = session;
        field = battle;
        if (battle is not null && !SuppressAutoCommand) battle.AutoCommand = true;
        speedIndex = 1;
        fieldContactState = new bool[session.Scenario.Sectors.Length];
        fieldLossState.Clear();
        fieldLossTally.Clear();
        fieldLossFlushSecond = -1;
        fieldEndRecorded = false;
        if (battle is not null)
        {
            for (int index = 0; index < fieldContactState.Length; index++)
                fieldContactState[index] = battle.SectorInContact(index);
            foreach (var unit in battle.State.Units)
                if (unit.Loss != FieldLoss.Unrecorded) fieldLossState[unit.Id] = unit.Loss;
        }
        game.State.Field = field?.State;
        fieldCommand = field is not null && game.State.Seat == 0 ? game.PreferredCommand(0) : game.State.Seat;
        Map.DirectOrders = field is not null;
        ResetRoster();
        Map.ContactFront = [];
        FieldSpeed.Visibility = field is null ? Visibility.Collapsed : Visibility.Visible;
        SeatView.Content = field is null ? "定位本席" : "定位选中";
        Map.CommandRoute = [];
        Map.CommandWaypoints = Map.PendingWaypoints = [];
        Map.CommandRouteOrigin = null;
        Map.SetCommandCoverage([]);
        Map.SetEnemyCoverage([]);
        ResetPlanEditor();
        selected = 0;
        draft = game.State.Sectors[0].Order ?? game.Scenario.Sectors[0].Objective;
        draftFormation = null;
        townSector = -1;
        townUnit = null;
        townMarking = false;
        Map.SetMeasuring(false);
        MapReadout.Text = field is null ? "左键选区或受令单位 · 右键敌军 · 城镇特写可指挥班组" :
            "左键选部队 · 右键地面设航点 · 右键敌军或目标标记打开目标菜单";
        Notice.Text = "";
        BuildObjectiveRows();
        Refresh();
        Map.FrameObjectives();
    }

    private void BuildObjectiveRows()
    {
        rows.Clear();
        SectorRows.Children.Clear();
        for (int index = 0; index < game.Scenario.Sectors.Length; index++)
        {
            int id = index;
            var area = game.Scenario.Sectors[id];
            var card = new Grid();
            var name = new TextBlock { FontSize = 14, FontWeight = FontWeights.SemiBold, Text = $"{area.Code}    {area.Name}" };
            var description = new TextBlock
            {
                FontSize = 11, Foreground = muted, Text = $"{OrderProfile.Get(area.Objective).Name}目标",
                Margin = new Thickness(23, 4, 0, 0)
            };
            var info = new StackPanel();
            info.Children.Add(name);
            info.Children.Add(description);
            var status = new TextBlock { FontSize = 11, VerticalAlignment = VerticalAlignment.Center, HorizontalAlignment = HorizontalAlignment.Right };
            card.Children.Add(info);
            card.Children.Add(status);
            var button = new Button
            {
                Content = card, Height = 53, HorizontalContentAlignment = HorizontalAlignment.Stretch,
                Margin = new Thickness(0, 0, 0, 5), Style = (Style)FindResource("OpsButton")
            };
            AutomationProperties.SetAutomationId(button, $"Objective{area.Code}");
            button.Click += (_, _) =>
            {
                bool follow = field is not null && CloseView && selected != id;
                Select(id);
                if (follow) OpenTown(true);
            };
            rows.Add(new(button, name, description, status));
            SectorRows.Children.Add(button);
        }
    }

    private void Select(int sector)
    {
        selected = sector;
        draft = game.State.Sectors[sector].Pending?.Order ??
            game.State.Sectors[sector].Order ?? game.Scenario.Sectors[sector].Objective;
        draftFormation = null;
        Refresh();
    }

    private void Refresh()
    {
        if (MassMode) { RefreshMass(); return; }
        ScenarioTitle.Text = game.Scenario.Name;
        Brief.Text = game.Scenario.Brief;
        var seat = Campaign.Seats[game.State.Seat];
        Contours.BorderBrush = Map.ContoursVisible ? cyan : inactive;
        SeatButton.Content = $"北约席位 · {seat.Name} ▾";
        SeatButton.ToolTip = Campaign.SeatPath(game.State.Seat);
        ObjectiveCount.Text = $"{game.ObjectivesMet} / {game.State.Sectors.Length} 达成";
        Map.Selected = selected;
        Map.CommandFormation = field is not null ? fieldCommand : draftFormation;
        if (field is not null && Multi) Map.HighlightFormations = pickedRoots;
        Map.Objectives = game.Scenario.Sectors.Select((area, index) =>
        {
            if (!areaOutlines.TryGetValue(area, out var outline)) areaOutlines.Add(area, outline = area.TerrainOutline());
            if (field is not null)
                return new MapObjective(area.Code, area.Name, area.Layout.Objective, TownGround.For(area.Layout).Zone,
                    Status(index), Allegiance(index));
            return new MapObjective(area.Code, area.Name, area.Position, outline, $"{ControlText(index)} · {Status(index)}", Allegiance(index));
        }).ToArray();
        Map.SetFormations(RosterMap(game.State.Seat, 0).Concat(field is null ? OpposingMarkers() : FieldContacts()));
        RefreshMapMode();
        Map.InvalidateVisual();

        for (int i = 0; i < rows.Count; i++)
        {
            var row = rows[i];
            row.Button.Background = i == selected ? highlighted : background;
            row.Button.BorderBrush = i == selected ? accent : inactive;
            row.Status.Text = Status(i);
            row.Description.Text = $"{OrderProfile.Get(game.Scenario.Sectors[i].Objective).Name}目标  ·  {ControlText(i)}";
            row.Description.Foreground = Allegiance(i) == MapAllegiance.WarsawPact ? red : muted;
            row.Status.Foreground = (field?.Complete(i) ?? game.Complete(i)) ? green : i == selected ? accent : cyan;
            AutomationProperties.SetName(row.Button, $"{game.Scenario.Sectors[i].Name} · {ControlText(i)} · {row.Status.Text}");
        }

        if (field is not null)
        {
            FillFieldControls();
            ShowReports();
            return;
        }
        var area = game.Scenario.Sectors[selected];
        var state = game.State.Sectors[selected];
        ActionTitle.Text = area.Name;
        int formation = draftFormation ?? game.PreferredCommand(selected);
        string formationName = Campaign.Seats[state.Pending?.Designated ?? state.AssignedCommand ?? formation].Name;
        Formation.Text = $"北约 · {formationName}  /  整备 {state.Readiness}%  /  储备 {game.State.Reserve}";
        OpposingFormation.Visibility = area.Opponent is null ? Visibility.Collapsed : Visibility.Visible;
        OpposingFormation.Text = area.Opponent is { } enemy ? $"华约 · {enemy.Name}" : "";
        Formation.ToolTip = "储备每两回合补充 1 点。三种命令消耗不同的储备和整备。";
        GoalLabel.Text = OrderProfile.Get(area.Objective).Name + "目标";
        GoalLabel.ToolTip = game.Goal(selected);
        Progress.Text = game.ProgressText(selected);
        UpdateProgress();

        ChooseStyle(Attack, OperationOrder.Attack);
        ChooseStyle(Breakthrough, OperationOrder.Breakthrough);
        ChooseStyle(Defend, OperationOrder.Defend);
        var profile = OrderProfile.Get(draft);
        ActionEffect.Text = $"{profile.Effect}  消耗 {profile.Cost} 点储备。";
        bool waiting = game.WaitingForSeat(selected);
        bool authority = game.HasAuthority(selected);
        bool afford = game.State.Reserve >= profile.Cost;
        bool sameOrder = state.Order == draft && state.AssignedCommand == formation;
        bool canAssign = game.CanAssign(selected, formation);
        Issue.IsEnabled = waiting && !game.Finished || game.CanIssue(selected, draft, formation);
        CommandTarget.Content = $"受令单位  {Campaign.Seats[formation].Name}  ▾";
        CommandTarget.Visibility = !seat.Field && authority && state.Pending is null && !game.Finished
            ? Visibility.Visible : Visibility.Collapsed;
        string commandMessage = "";
        if (game.Finished) Issue.Content = "演习已结算";
        else if (waiting)
        {
            int? next = game.NextRecipient(selected);
            Issue.Content = next.HasValue ? "转发命令" : "接受命令";
            commandMessage = next is int unit ? $"本席待转令，下一站：{Campaign.Seats[unit].Name}" : "本席收到任务，确认后开始执行。";
            ActionEffect.Text = $"上级命令：{OrderProfile.Get(state.Pending!.Order).Name}。";
        }
        else if (state.Pending is { } pending)
        {
            Issue.Content = "命令传递中";
            commandMessage = $"当前传至{Campaign.Seats[pending.Recipient].Name}的指挥链。";
        }
        else if (!authority)
        {
            Issue.Content = "本席无指挥权";
            commandMessage = "此区由其他编队执行。可接管其上级或选择待下令区域。";
        }
        else if (sameOrder) Issue.Content = "命令执行中";
        else if (!canAssign)
        {
            Issue.Content = "无空闲执行组";
            commandMessage = "选择其他下属，或接管上级席位重新委派。";
        }
        else if (!afford)
        {
            Issue.Content = "储备不足";
            ActionEffect.Text = $"{profile.Name}需 {profile.Cost} 点储备。每两回合补充 1 点，可先推进其他任务。";
        }
        else Issue.Content = $"下达{profile.Name}命令";
        CommandNotice.Text = commandMessage;
        CommandNotice.Visibility = commandMessage.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
        RefreshClock();
        ShowReports();
    }

    private void RefreshClock()
    {
        if (MassMode) { RefreshMassClock(); return; }
        if (field is not null) { RefreshFieldClock(); return; }
        var now = TimeSpan.FromSeconds(8 * 3600 + game.State.Turn * Operations.SecondsPerTurn + game.State.SecondsIntoTurn);
        Clock.Text = now.ToString(CloseView || game.State.SecondsIntoTurn != 0 ? @"hh\:mm\:ss" : @"hh\:mm");
        ClockState.Text = game.Won ? "演习胜利" : game.Finished ? "时限届满"
            : CloseView ? $"{(timer.IsEnabled ? "推进中" : "已暂停")} · {MapDistance.Caption(Map.GridSpacing)}网格"
            : $"{(timer.IsEnabled ? "推进中" : "已暂停")}   /   {game.State.Turn} / {game.Scenario.Turns} 回合";
        Run.Content = timer.IsEnabled ? "暂停" : "推进时间";
        Step.Content = CloseView ? "单步 1 秒" : "单步至下回合";
        Run.IsEnabled = Step.IsEnabled = game.CanAdvance && game.PendingSector < 0;
        Run.BorderBrush = Run.IsEnabled ? accent : inactive;
    }

    private string Status(int sector) => field is not null ? FieldStatus(sector) : game.WaitingForSeat(sector) ? "本席待办" :
        game.State.Sectors[sector].Pending is not null ? "传令中" :
        game.Complete(sector) ? "目标达成" : game.ExistingTown(sector) is not null ? "近景指挥" :
        game.State.Sectors[sector].Order is OperationOrder order
            ? OrderProfile.Get(order).Name + "中" : "待下令";

    private MapAllegiance Allegiance(int sector) => field is not null ? field.Area(sector) switch
    {
        { Friendly: > 0, Opposing: 0 } => MapAllegiance.Nato,
        { Friendly: 0, Opposing: > 0 } => MapAllegiance.WarsawPact,
        _ => MapAllegiance.Contested
    } : game.State.Sectors[sector].Control switch
    {
        >= Operations.DefenseTarget => MapAllegiance.Nato, <= 32 => MapAllegiance.WarsawPact, _ => MapAllegiance.Contested
    };

    private string ControlText(int sector) => field?.Area(sector) is { Friendly: 0, Opposing: 0 } ? "无人占据" : Allegiance(sector) switch
    {
        MapAllegiance.Nato => "北约控制", MapAllegiance.WarsawPact => "华约控制", _ => "控制权争夺"
    };

    private static string SymbolName(UnitSymbol symbol) => symbol switch
    {
        UnitSymbol.Infantry => "步兵", UnitSymbol.Armor => "装甲", _ => "指挥部"
    };

    private IEnumerable<MapFormation> RosterMap(int id, int depth)
    {
        if (field is not null && !field.Group(id).Any()) yield break;
        var seat = Campaign.Seats[id];
        var symbol = seat.Grade is "军" or "师" ? UnitSymbol.Headquarters :
            game.Scenario.Sectors.FirstOrDefault(area => area.DefaultCommand >= 0 &&
                Campaign.IsWithin(area.DefaultCommand, id))?.FriendlySymbol ?? UnitSymbol.Infantry;
        yield return new(id, seat.Name, seat.Grade, field?.Position(id) ?? game.Position(id), depth, MapAllegiance.Nato,
            symbol, InContact: field?.Group(id).Any(field.InContact) == true);
        foreach (int child in Campaign.Children[id])
        foreach (var descendant in RosterMap(child, depth + 1))
            yield return descendant;
    }

    private IEnumerable<MapFormation> OpposingMarkers()
    {
        foreach (var area in game.Scenario.Sectors)
            if (area.Opponent is { } unit)
                yield return new(null, unit.Name, unit.Grade, unit.Position, 0, MapAllegiance.WarsawPact, unit.Symbol);
    }

    private void Seat_Click(object sender, RoutedEventArgs e)
    {
        if (MassMode) { OpenMassSeatPicker(); return; }
        timer.Stop();
        Refresh();
        if (CommandSeatPicker.Show(this, game.State.Seat, 0, false) is int seat) TakeSeat(seat);
    }

    private void TakeSeat(int seat)
    {
        timer.Stop();
        game.TakeSeat(seat);
        if (field is not null)
        {
            SelectFieldUnit(seat);
            ResetRoster();
            LocateField_Click(this, new());
            return;
        }
        int pending = game.PendingSector;
        int owned = Enumerable.Range(0, game.State.Sectors.Length)
            .FirstOrDefault(index => (game.State.Sectors[index].Pending?.Executor ?? game.State.Sectors[index].Executor) is int executor &&
                Campaign.IsWithin(seat, executor), -1);
        if (pending >= 0) Select(pending);
        else if (owned >= 0) Select(owned);
        else Select(selected);
        Notice.Text = $"已接管{Campaign.Seats[seat].Name}";
        if (!CloseView) FocusSeat();
    }

    private void SelectOperationalUnit(int unit)
    {
        if (MassMode) { MassSelect(unit); return; }
        if (field is not null) { SelectFieldUnit(unit); return; }
        if (!game.CanAssign(selected, unit))
        {
            MapReadout.Text = $"{Campaign.Seats[unit].Name} · 可从顶部席位菜单接管";
            return;
        }
        draftFormation = unit;
        Notice.Text = $"已选受令单位 · {Campaign.Seats[unit].Name}";
        Refresh();
    }

    private void HandleFormationCommand(MapFormation contact)
    {
        if (MassMode) { OpenMassContact(contact); return; }
        if (field is not null) { OpenFieldContact(contact); return; }
        int sector = Array.FindIndex(game.Scenario.Sectors, area =>
            area.Opponent is { } opponent && opponent.Name == contact.Name && opponent.Position == contact.Position);
        if (sector < 0) return;
        int unit = draftFormation ?? game.PreferredCommand(sector);
        var menu = new ContextMenu { PlacementTarget = Map, Placement = System.Windows.Controls.Primitives.PlacementMode.MousePoint };
        var attack = new MenuItem
        {
            Header = $"攻击 · {contact.Name}",
            IsEnabled = game.ExistingTown(sector) is null && game.CanIssue(sector, OperationOrder.Attack, unit)
        };
        attack.Click += (_, _) =>
        {
            if (!game.CanIssue(sector, OperationOrder.Attack, unit)) return;
            Select(sector);
            draftFormation = unit;
            draft = OperationOrder.Attack;
            Issue_Click(this, new());
        };
        var closeup = new MenuItem { Header = $"打开近景 · {game.Scenario.Sectors[sector].Layout.Name}" };
        closeup.Click += (_, _) => { Select(sector); OpenTown(true); };
        menu.Items.Add(attack);
        menu.Items.Add(closeup);
        menu.IsOpen = true;
    }

    private void FocusSeat()
    {
        if (field is not null) { LocateField_Click(this, new()); return; }
        int seat = game.State.Seat;
        if (seat == 0) { Map.FrameObjectives(); return; }
        double zoom = Campaign.Seats[seat].Grade switch
        {
            "师" => 1.2, "旅" or "团" => 1.7, "营" => 2.3, "连" => 3.1, "排" => 4.1, "班" => 5.5, _ => 8
        };
        Map.FrameObjectives(true, game.Position(seat), zoom);
    }

    private void SeatView_Click(object sender, RoutedEventArgs e)
    {
        if (MassMode) { FocusMass(); return; }
        FocusSeat();
    }

    private void CommandTarget_Click(object sender, RoutedEventArgs e)
    {
        timer.Stop();
        int from = game.State.Seat;
        if (CommandSeatPicker.Show(this, draftFormation ?? game.PreferredCommand(selected), from, true) is int chosen)
            draftFormation = chosen;
        Refresh();
    }

    private void ChooseStyle(Button button, OperationOrder order)
    {
        button.Background = draft == order ? highlighted : background;
        button.BorderBrush = draft == order ? accent : inactive;
        button.Foreground = draft == order ? accent : Paint("#EDF2F5");
        button.IsEnabled = !game.Finished;
    }

    private void UpdateProgress() =>
        ProgressFill.Width = Math.Max(0, ProgressTrack.ActualWidth * (field?.Progress(selected) ?? game.GoalProgress(selected)));

    private void AdaptMapBar()
    {
        bool wide = TopMapBar.ActualWidth >= 835;
        MapLegend.Visibility = ShowWhen(wide && (MassMode || !Map.Global));
        MapTitle.Visibility = ShowWhen(TopMapBar.ActualWidth >= 686);
        MapHint.Text = Map.DirectOrders ? "右拖框选  ·  左拖平移" : "滚轮缩放  ·  左拖平移";
        MapHint.Visibility = ShowWhen(TopMapBar.ActualWidth > 725);
        foreach (var button in new[] { Theater, World, Town, Contours, SeatView, Ruler, RosterToggle, Legend })
            button.Padding = new Thickness(TopMapBar.ActualWidth < 686 ? 6 : 10, 4, TopMapBar.ActualWidth < 686 ? 6 : 10, 4);
    }

    private void RefreshMapMode()
    {
        if (MapTitle is null) return;
        if (MassMode)
        {
            Theater.BorderBrush = Map.Global ? inactive : cyan;
            World.BorderBrush = Map.Global ? cyan : inactive;
            Town.BorderBrush = Map.NearbyTown is not null ? accent : inactive;
            QueueMassMapRefresh();
            return;
        }
        if (Map.NearbyTown is TownLayout nearest)
        {
            int closest = Enumerable.Range(0, game.Scenario.Sectors.Length)
                .FirstOrDefault(index => game.Scenario.Sectors[index].Layout.Id == nearest.Id, -1);
            if (closest >= 0 && closest != townSector)
            {
                townSector = closest;
                townUnit = null;
                townMarking = false;
            }
        }
        MapTitle.Text = Map.Global ? "世界总览" : CloseView
            ? game.Scenario.Sectors[townSector].Layout.Name : "战区态势";
        AdaptMapBar();
        Theater.BorderBrush = Map.Global ? inactive : cyan;
        World.BorderBrush = Map.Global ? cyan : inactive;
        Town.BorderBrush = CloseView ? accent : inactive;
        timer.Interval = TimeSpan.FromMilliseconds(field is not null ? speedIndex == 0 ? 1000 : 250 : CloseView ? 260 : 1380);
        RefreshTown();
        RefreshClock();
        RefreshRosterScale();
    }

    private void Town_Click(object sender, RoutedEventArgs e) => OpenTown(true);

    internal void OpenTown(bool animate)
    {
        if (MassMode)
        {
            var town = FreeMode ? TownLayouts.Nearest(Map.CameraCenter) : game.Scenario.Sectors[selected].Layout;
            Map.FrameTown(town, animate);
            return;
        }
        timer.Stop();
        townSector = selected;
        townUnit = null;
        townMarking = false;
        Map.SetMeasuring(false);
        MapReadout.Text = field is not null ? "左键选部队 · 右键地面设航点 · 右键敌军或目标标记打开目标菜单" :
            "左键选中 · 右键移动或选敌 · Shift+右键追加航点";
        RefreshTown();
        var layout = game.Scenario.Sectors[townSector].Layout;
        if (field is not null) Map.FrameEncounter(layout, field.Position(fieldCommand), animate);
        else Map.FrameTown(layout, animate);
    }

    private void RefreshTown()
    {
        if (TownControls is null) return;
        FieldControls.Visibility = field is null ? Visibility.Collapsed : Visibility.Visible;
        if (field is not null)
        {
            TownControls.Visibility = AreaOrders.Visibility = Visibility.Collapsed;
            Map.ChooseTownDestination = false;
            Map.FocusTown = Map.NearbyTown;
            if (Map.TownUnits.Count > 0) Map.SetTownUnits([]);
            return;
        }
        TownControls.Visibility = CloseView ? Visibility.Visible : Visibility.Collapsed;
        AreaOrders.Visibility = CloseView && game.PendingSector < 0 ? Visibility.Collapsed : Visibility.Visible;
        Map.ChooseTownDestination = townMarking && CloseView;
        if (townSector < 0)
        {
            Map.FocusTown = null;
            Map.SetTownUnits([]);
            return;
        }
        var layout = game.Scenario.Sectors[townSector].Layout;
        Map.FocusTown = Map.NearbyTown?.Id == layout.Id ? layout : null;
        TownTitle.Text = $"{layout.Name}  ·  建成区约 {layout.LengthMeters} × {layout.WidthMeters} 米";
        var section = game.ExistingTown(townSector);
        TownDeploy.Visibility = section is null ? Visibility.Visible : Visibility.Collapsed;
        TownActions.Visibility = section is null ? Visibility.Collapsed : Visibility.Visible;
        TownDeploy.IsEnabled = section is null && game.CanDeployTown(townSector);
        if (section is null)
        {
            Map.SetTownUnits([]);
            TownReadout.Text = TownDeploy.IsEnabled ? "近景没有展开单位。先部署班组，再从外围手动进入等高线圈出的占领区。"
                : "近景没有展开单位。请切到有权限的席位，或先处理本区待办。";
            TownGroup.IsEnabled = TownMove.IsEnabled = false;
            return;
        }

        if (townUnit is int previouslySelected && !game.CanMoveTownUnit(townSector, previouslySelected))
        {
            townUnit = null;
            townMarking = false;
        }
        var markers = new List<TownMapUnit>();
        foreach (var group in section.People.Where(person => !person.Opposing && person.Resolve > 0)
            .GroupBy(person => Campaign.Seats[person.Seat].Parent))
        {
            Km position = new(group.Average(person => person.Position.X), group.Average(person => person.Position.Y));
            var lead = group.FirstOrDefault(person => person.Seat == townUnit) ?? group.First();
            markers.Add(new(group.Key, position, false, group.Key == townUnit || lead.Seat == townUnit, false,
                Campaign.Seats[group.Key].Name, lead.Route, lead.Target, lead.Resolve));
            markers.AddRange(group.Select(person => new TownMapUnit(person.Seat, person.Position, true,
                person.Seat == townUnit || group.Key == townUnit, false, Campaign.Seats[person.Seat].Name,
                ReferenceEquals(person, lead) ? person.Route : null, person.Target, person.Resolve)));
        }
        foreach (var person in section.People.Where(person => person.Opposing && person.Resolve > 0))
            markers.Add(new(person.Seat, person.Position, true, false, true, $"华约步兵 {-person.Seat}", null, null, person.Resolve));
        Map.SetTownUnits(markers);
        var occupants = game.TownOccupants(townSector);
        var member = townUnit is int selectedUnit ? section.People.FirstOrDefault(person =>
            person.Resolve > 0 && !person.Opposing && Campaign.IsWithin(selectedUnit, person.Seat)) : null;
        string order = member?.Order switch
        {
            TownOrder.Move => "移动中",
            TownOrder.Attack => "攻击指定目标",
            TownOrder.Guard => member.Route.Count > 0 ? "前往守备位置" : "守备中",
            _ => "待命"
        };
        TownReadout.Text = townUnit is int unit
            ? $"{Campaign.Seats[unit].Name} · {order}\n右键地面移动，右键敌军选攻击。"
            : "左键选蓝色班组或单兵。右键地面移动，Shift+右键追加航点，右键敌军打开命令。";
        if (townMarking) TownReadout.Text = "点击地图指定守备位置。单位到达后会自动迎击附近敌军。";
        if (markers.All(marker => marker.Opposing)) TownReadout.Text = "本地班组已退出战斗。可返回战区查看其他任务。";
        TownReadout.Text += $"\n占领区内 · 北约 {occupants.Friendly} / 华约 {occupants.Opposing}";
        TownMove.Content = townMarking ? "取消守备选点" : "部署守备";
        TownMove.IsEnabled = townUnit is int moving && game.CanMoveTownUnit(townSector, moving);
        TownGroup.IsEnabled = townUnit is int memberSeat && Campaign.Seats[memberSeat].Field &&
            game.CanMoveTownUnit(townSector, Campaign.Seats[memberSeat].Parent);
    }

    private void SelectTownUnit(int unit)
    {
        if (townSector < 0 || !game.CanMoveTownUnit(townSector, unit)) return;
        townUnit = unit;
        townMarking = false;
        RefreshTown();
        Map.InvalidateVisual();
    }

    private void TownGroup_Click(object sender, RoutedEventArgs e)
    {
        if (townUnit is int member && Campaign.Seats[member].Field) SelectTownUnit(Campaign.Seats[member].Parent);
    }

    private void TownMove_Click(object sender, RoutedEventArgs e)
    {
        townMarking = !townMarking;
        RefreshTown();
    }

    private void TownDeploy_Click(object sender, RoutedEventArgs e)
    {
        if (!CloseView || !game.DeployTown(townSector)) return;
        var group = game.ExistingTown(townSector)!.People.FirstOrDefault(person => !person.Opposing &&
            game.CanMoveTownUnit(townSector, person.Seat));
        if (group is not null)
        {
            int squad = Campaign.Seats[group.Seat].Parent;
            townUnit = game.CanMoveTownUnit(townSector, squad) ? squad : group.Seat;
        }
        Notice.Text = "班组已在外围就位，右键地面规划移动";
        Refresh();
    }

    private void Contours_Click(object sender, RoutedEventArgs e)
    {
        Map.ContoursVisible = !Map.ContoursVisible;
        Contours.BorderBrush = Map.ContoursVisible ? cyan : inactive;
        Map.InvalidateVisual();
    }

    private void HandleTownCommand(TownMapCommand command)
    {
        if (townSector < 0) return;
        if (command.Contact is not TownMapUnit enemy)
        {
            MoveTownUnit(command.Position, command.Append, townMarking);
            return;
        }

        int sector = townSector;
        var menu = new ContextMenu { PlacementTarget = Map, Placement = System.Windows.Controls.Primitives.PlacementMode.MousePoint };
        openTownMenu = menu;
        var attack = new MenuItem { Header = $"攻击 · {enemy.Name}", IsEnabled = townUnit is int unit && game.CanMoveTownUnit(sector, unit) };
        attack.Click += (_, _) =>
        {
            if (townUnit is int attacker && enemy.Id is int target && game.AttackTownUnit(sector, attacker, target))
            {
                townMarking = false;
                Notice.Text = $"已锁定 {enemy.Name}，推进时间执行命令";
                Refresh();
            }
        };
        var inspect = new MenuItem { Header = "查看目标" };
        inspect.Click += (_, _) => MapReadout.Text = $"{enemy.Name}  ·  状态 {enemy.Resolve}  ·  敌对目标";
        menu.Items.Add(attack);
        menu.Items.Add(inspect);
        menu.IsOpen = true;
    }

    private void MoveTownUnit(Km destination, bool append = false, bool guard = false)
    {
        townMarking = false;
        bool issued = townSector >= 0 && townUnit is int unit && game.MoveTownUnit(townSector, unit, destination, append, guard);
        Notice.Text = issued ? (guard ? "守备已下达，到达后自动迎击" : append ? "已追加航点" : "移动点已下达，推进时间开始行进")
            : "请选中本席下属，并在城镇附近指定可到达的位置";
        RefreshTown();
        RefreshClock();
        Map.InvalidateVisual();
    }

    private void ShowReports()
    {
        var journal = game.State.Journal;
        if (ReferenceEquals(displayedJournal, journal) && displayedReports == journal.Count) return;
        displayedJournal = journal;
        displayedReports = journal.Count;
        Reports.Children.Clear();
        foreach (var report in journal.TakeLast(field is null ? 2 : 36).Reverse())
        {
            var line = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 3, 0, 0) };
            line.Children.Add(new TextBlock
            {
                Text = report.FieldSeconds is int seconds ? Campaign.Time(seconds / 60) + $":{seconds % 60:00}" : Time(report.Turn),
                Width = report.FieldSeconds.HasValue ? 77 : 60, FontFamily = new FontFamily("Consolas"), Foreground = cyan
            });
            line.Children.Add(new TextBlock { Text = report.Text, Foreground = muted });
            Reports.Children.Add(line);
        }
    }

    private static string Time(int turn) => Campaign.Time(turn * Operations.MinutesPerTurn);
    private void Attack_Click(object sender, RoutedEventArgs e) { draft = OperationOrder.Attack; Refresh(); }
    private void Breakthrough_Click(object sender, RoutedEventArgs e) { draft = OperationOrder.Breakthrough; Refresh(); }
    private void Defend_Click(object sender, RoutedEventArgs e) { draft = OperationOrder.Defend; Refresh(); }
    private void Theater_Click(object sender, RoutedEventArgs e) => Map.FrameObjectives();
    private void World_Click(object sender, RoutedEventArgs e) => Map.ShowWorld();
    private void Ruler_Click(object sender, RoutedEventArgs e)
    {
        CancelSiteMode();
        EndRouteChain();
        Map.SetMeasuring(!Map.Measuring);
    }

    private void RosterToggle_Click(object sender, RoutedEventArgs e)
    {
        bool show = RosterPanel.Visibility != Visibility.Visible;
        RosterExpander.IsExpanded = show;
        RosterPanel.Visibility = show ? Visibility.Visible : Visibility.Collapsed;
        RosterToggle.BorderBrush = show ? accent : inactive;
    }

    private void Legend_Click(object sender, RoutedEventArgs e)
    {
        Map.ShowLegend = !Map.ShowLegend;
        Legend.BorderBrush = Map.ShowLegend ? accent : inactive;
        Map.InvalidateVisual();
    }

    private void Issue_Click(object sender, RoutedEventArgs e)
    {
        if (game.WaitingForSeat(selected))
        {
            if (!game.Forward(selected)) return;
            Notice.Text = "本席待办已处理";
            int waiting = game.PendingSector;
            if (waiting >= 0) Select(waiting);
            else Refresh();
            return;
        }
        if (!game.Issue(selected, draft, draftFormation)) return;
        Notice.Text = $"{game.Scenario.Sectors[selected].Name} · 命令已发出";
        int next = Enumerable.Range(0, game.State.Sectors.Length)
            .FirstOrDefault(index => game.State.Sectors[index].Order is null && game.State.Sectors[index].Pending is null && !game.Complete(index), -1);
        if (next >= 0) Select(next);
        else Refresh();
    }

    private void Advance(bool running = false)
    {
        if (MassMode) { if (running) TickMassClock(); else AdvanceMass(); return; }
        if (field is not null) { AdvanceField(running); return; }
        int before = game.State.Turn;
        if (!(CloseView ? game.AdvanceClose() : game.Advance()))
        {
            timer.Stop();
            RefreshClock();
            return;
        }
        if (CloseView && before == game.State.Turn && !game.Finished)
        {
            if (game.State.SecondsIntoTurn % 10 == 0) Refresh();
            else
            {
                RefreshTown();
                RefreshClock();
                Map.InvalidateVisual();
            }
            return;
        }
        if (game.Finished)
        {
            timer.Stop();
            Notice.Text = game.Won ? "全部目标已达成" : "演习结束";
        }
        else if (game.PendingSector is int pending && pending >= 0)
        {
            timer.Stop();
            Notice.Text = "本席收到命令，演习已暂停";
            Select(pending);
            return;
        }
        else Notice.Text = "";
        Refresh();
    }

    private void Run_Click(object sender, RoutedEventArgs e)
    {
        if (MassMode)
        {
            if (timer.IsEnabled) timer.Stop();
            else ResumeMassTimer();
            RefreshMassClock();
            return;
        }
        if (field is not null ? field.Finished : !game.CanAdvance || game.PendingSector >= 0) return;
        if (timer.IsEnabled) timer.Stop();
        else timer.Start();
        Refresh();
    }

    private void Step_Click(object sender, RoutedEventArgs e)
    {
        timer.Stop();
        if (MassMode) { AdvanceMass(); return; }
        if (field is null && game.PendingSector >= 0) return;
        Advance();
    }

    private void OnKey(object sender, KeyEventArgs e)
    {
        if (massFileBusy) { e.Handled = true; return; }
        if (e.Key == Key.Escape && Map.CancelBox()) { e.Handled = true; return; }
        if (e.Key == Key.Escape && Map.SitePicking) { CancelSiteMode(); e.Handled = true; return; }
        if (e.Key == Key.Escape && Map.ChainRoute) { EndRouteChain(); e.Handled = true; return; }
        if (e.OriginalSource is System.Windows.Controls.Primitives.TextBoxBase or ComboBox or ComboBoxItem) return;
        if (e.Key == Key.G && FreeMode && Keyboard.Modifiers == ModifierKeys.None) MarkSite_Click(this, new());
        else if (e.Key == Key.Back && MassMode && TrimRoute.IsEnabled) TrimRoute_Click(this, new());
        else if (e.Key == Key.Delete && MassMode && ClearRoute.IsEnabled) ClearRoute_Click(this, new());
        else if (e.Key == Key.F1 && FreeMode) ShowFreeGuide();
        else if (e.Key == Key.Space && (MassMode || field is not null || game.CanAdvance)) Run_Click(this, new());
        else if (e.Key == Key.Right && (MassMode || field is not null || game.CanAdvance)) Step_Click(this, new());
        else if (e.Key == Key.Escape && townMarking) { townMarking = false; RefreshTown(); }
        else if (e.Key == Key.Escape && Map.Measuring) Map.SetMeasuring(false);
        else if (e.Key == Key.Escape && Multi) ExitGroup_Click(this, new());
        else return;
        e.Handled = true;
    }

    private void Scenario_Click(object sender, RoutedEventArgs e)
    {
        if (FreeMode) { ShowFreeGuide(); return; }
        timer.Stop();
        Refresh();
        var body = new StackPanel { Margin = new Thickness(18) };
        var chooser = new Window
        {
            Owner = this, Title = "选择战役剧本", Width = 440, SizeToContent = SizeToContent.Height,
            WindowStartupLocation = WindowStartupLocation.CenterOwner, ResizeMode = ResizeMode.NoResize,
            Content = body, Background = Paint("#172230"), Foreground = Paint("#EDF2F5"), FontFamily = FontFamily
        };
        foreach (var scenario in scenarios)
        {
            var button = new Button { Content = scenario.Name, Style = (Style)FindResource("OpsButton"), Margin = new Thickness(0, 0, 0, 5) };
            button.Click += (_, _) => { chooser.Close(); Open(new(scenario), true); };
            body.Children.Add(button);
            body.Children.Add(new TextBlock { Text = scenario.Brief, TextWrapping = TextWrapping.Wrap, Foreground = muted, Margin = new Thickness(0, 0, 0, 12) });
        }
        body.Children.Add(new TextBlock { Text = "开始新局将替换当前进度，可先存档。", Foreground = muted });
        chooser.ShowDialog();
    }

    private void Legacy_Click(object sender, RoutedEventArgs e)
    {
        timer.Stop();
        Refresh();
        new MainWindow { Owner = this }.ShowDialog();
    }

    private async void Save_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            if (MassMode)
            {
                await RunMassFileOperation(load: false);
                return;
            }
            Directory.CreateDirectory(Path.GetDirectoryName(savePath)!);
            File.WriteAllText(savePath + ".tmp", JsonSerializer.Serialize(game.State, OperationScenarios.Json));
            File.Move(savePath + ".tmp", savePath, true);
            Notice.Text = "战役已保存";
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            Notice.Text = $"存档失败：{error.Message}";
        }
    }

    private async void Load_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            if (MassMode)
            {
                if (File.Exists(MassReadPath) && !SuppressDialogs && MessageBox.Show(this,
                    "读档将替换本局尚未保存的进度。继续读取吗？", "读取统一战役", MessageBoxButton.YesNo,
                    MessageBoxImage.Question, MessageBoxResult.No) != MessageBoxResult.Yes) return;
                await RunMassFileOperation(load: true);
                return;
            }
            if (!File.Exists(savePath))
            {
                Notice.Text = "还没有战役存档";
                return;
            }
            if (!SuppressDialogs && MessageBox.Show(this, "读档会丢弃当前未保存的进度，确定读取吗？", "读取存档",
                    MessageBoxButton.YesNo, MessageBoxImage.Warning) != MessageBoxResult.Yes) return;
            var state = JsonSerializer.Deserialize<OperationState>(File.ReadAllText(savePath), OperationScenarios.Json);
            var scenario = scenarios.FirstOrDefault(item => item.Id == state?.ScenarioId);
            if (state is null || scenario is null) throw new InvalidDataException("剧本或存档已失效。");
            Open(new(scenario, state));
            Notice.Text = "战役已读取";
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or JsonException or InvalidDataException)
        {
            Notice.Text = $"读档失败：{error.Message}";
        }
    }

    internal void VerifyControls()
    {
        static void Require(bool pass, string issue)
        {
            if (!pass) throw new InvalidOperationException(issue);
        }

        static void Press(Button button)
        {
            Require(button.IsEnabled, $"Button disabled: {button.Name}");
            button.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        }

        VerifyFieldControls();
        Open(new(scenarios[0]));
        Map.FrameObjectives(false);
        Map.SetMeasuring(true);
        Map.MeasureAt(Map.ViewportPoint(new(60, 75)));
        Map.MeasureAt(Map.ViewportPoint(new(85, 75)));
        Require(MapReadout.Text.Contains("25 公里"), "Map measurement disagrees with projection.");
        Map.SetMeasuring(false);
        Require(!Run.IsEnabled && Issue.IsEnabled, "Incorrect initial action state.");
        Press(Attack);
        Press(Issue);
        Press(Breakthrough);
        Press(Issue);
        Press(Defend);
        Press(Issue);
        Require(game.State.Sectors.All(area => area.Pending is not null), "Issuing orders did not advance selection through the objectives.");
        Press(Step);
        Save_Click(this, new());
        Require(File.Exists(savePath), "The operation was not saved.");
        Press(Step);
        Load_Click(this, new());
        Require(game.State.Turn == 1 && game.HasOrders, "Loading lost operation state.");
        for (int i = 0; i < game.Scenario.Turns && !game.Finished; i++) Press(Step);
        Require(game.Won && ClockState.Text == "演习胜利", "Operations shell did not render a successful result.");
        File.Delete(savePath);

        Open(new(scenarios[0]));
        Press(Issue);
        int branch = game.State.Sectors[0].Pending!.Recipient;
        TakeSeat(branch);
        Require(game.State.Seat == branch && game.State.Turn == 0, "Changing seats advanced time.");
        Press(Step);
        Require(game.WaitingForSeat(0) && Issue.Content.Equals("转发命令") && !Run.IsEnabled, "An occupied command seat did not receive its order.");
        Press(Issue);
        Require(!game.WaitingForSeat(0), "Relaying did not clear the first task.");
        while (game.PendingSector >= 0) Press(Issue);
        Require(Run.IsEnabled, "Time remained blocked after clearing the seat's inbox.");

        Map.FrameMapCoordinate(MapDistance.Project(179, 0), 1);
        Km afterRight = Map.LocationAt(new(Map.ActualWidth / 2 + MapDistance.KmPerLongitude * 2, Map.ActualHeight / 2));
        var (_, longitude) = MapDistance.Coordinates(afterRight);
        Require(Math.Abs(longitude + 179) < .01, "World viewport did not wrap from east to west.");
        Map.FrameMapCoordinate(MapDistance.Project(-179, 0), 1);
        Km afterLeft = Map.LocationAt(new(Map.ActualWidth / 2 - MapDistance.KmPerLongitude * 2, Map.ActualHeight / 2));
        (_, longitude) = MapDistance.Coordinates(afterLeft);
        Require(Math.Abs(longitude - 179) < .01, "World viewport did not wrap from west to east.");
        foreach (double meridian in new[] { 169d, 179, -179, -169, -161 })
        {
            Map.FrameMapCoordinate(MapDistance.Project(meridian, 30), .041);
            Require(Map.TheaterLayerBounds.IsEmpty, "The theater leaked into world panning.");
        }
        Map.FrameMapCoordinate(MapDistance.Project(-170.3, 30), 1);
        Require(Math.Abs(Map.TheaterLayerBounds.Width - 200) < .0001 &&
            !Map.TheaterLayerBounds.IntersectsWith(new Rect(Map.RenderSize)),
            "Theater corners came from different world copies.");

        Open(new(scenarios[0]));
        OpenTown(false);
        Require(CloseView && Map.GridSpacing <= .1 && Step.Content.Equals("单步 1 秒"), "The town did not open at a useful close scale.");
        var town = game.Scenario.Sectors[0].Layout;
        Require(game.ExistingTown(0) is null && Map.TownUnits.Count == 0, "Viewing a town created units.");
        Press(TownDeploy);
        var team = game.ExistingTown(0)!;
        Require(Map.TownUnits.Count(unit => unit.Soldier && unit.Id.HasValue) == team.People.Count,
            "The town map did not expose the individual members.");
        Map.CommandAt(Map.ViewportPoint(town.At(-45, 85)), false);
        Require(team.People.Count(person => person.Route.Count > 0) >= 2, "The selected squad did not receive its move.");
        var scout = team.People.First(person => !person.Opposing);
        int initialNodes = scout.Route.Count;
        Map.CommandAt(Map.ViewportPoint(town.Objective), true);
        Require(scout.Route.Count > initialNodes, "The appended map waypoint replaced the existing route.");
        Press(Step);
        Require(game.State.Turn == 0 && game.State.SecondsIntoTurn == 1 && Clock.Text == "08:00:01",
            "Town time did not use the shared clock.");
        Save_Click(this, new());
        Press(Step);
        Load_Click(this, new());
        Require(game.State.SecondsIntoTurn == 1 && game.ExistingTown(0)!.People.Any(person => person.Route.Count > 0),
            "A save did not preserve the town orders and time.");
        Map.FrameMapCoordinate(town.Center, 5200);
        Require(Map.GridSpacing == .01, "The finest town grid is not 10 meters.");
        var contact = Map.TownUnits.First(unit => unit.Opposing);
        SelectTownUnit(game.ExistingTown(0)!.People.First(person => !person.Opposing).Seat);
        Map.CommandAt(Map.ViewportPoint(contact.Position), false);
        Require(openTownMenu?.Items[0] is MenuItem { IsEnabled: true }, "Enemy context menu lacks an executable attack.");
        ((MenuItem)openTownMenu!.Items[0]).RaiseEvent(new RoutedEventArgs(MenuItem.ClickEvent));
        Require(game.ExistingTown(0)!.People.Any(person => person.Target == contact.Id), "The attack menu did not target the selected unit.");
        openTownMenu.IsOpen = false;
        Press(TownMove);
        Map.CommandAt(Map.ViewportPoint(town.Objective), false);
        Require(game.ExistingTown(0)!.People.Any(person => !person.Opposing && person.Order == TownOrder.Guard && person.Route.Count > 0),
            "Marking a defensive position did not issue a guard route.");
        File.Delete(savePath);
    }

    internal string MeasureMapDrawing() => Map.MeasureDrawing();

    internal void OpenTownForCapture(bool deployed)
    {
        OpenTown(false);
        if (!deployed) return;
        if (field is not null)
        {
            SelectFieldUnit(game.Scenario.Sectors[selected].DefaultCommand);
            IssueFieldWaypoint(game.Scenario.Sectors[selected].Layout.At(-110, -165), false);
            return;
        }
        TownDeploy_Click(this, new());
        MoveTownUnit(game.Scenario.Sectors[townSector].Layout.Objective, guard: true);
    }

    internal async Task VerifyMapImages()
    {
        if (!await Map.VerifyDetailLoad()) throw new InvalidOperationException("Full resolution terrain did not load asynchronously.");
    }
}
