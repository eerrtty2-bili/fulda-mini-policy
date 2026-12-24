using System.IO;
using System.IO.Compression;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Threading;

namespace SilentCorridor;

public partial class OperationsWindow
{
    private static readonly int[] CampaignSpeeds = [1, 2, 4, 8, 16, 32, 64];
    private MassRoster? massRoster;
    private MassFieldSimulation? massField;
    private MassFormationLocations? massLocations;
    private bool MassMode;
    private int massSeat;
    private int massSelection;
    private int massSpeed;
    private int lastAreaPulse;
    private bool massFileBusy;
    private readonly Dictionary<int, TreeViewItem> massTreeNodes = [];
    private readonly DispatcherTimer massCameraRefresh = new(DispatcherPriority.Background) { Interval = TimeSpan.FromMilliseconds(70) };
    private Dictionary<int, MapFormation> massMarkers = [];

    private string MassSavePath => savePath + ".campaign5.gz";
    private string MassReadPath => File.Exists(MassSavePath) ? MassSavePath :
        File.Exists(savePath + ".campaign4.gz") ? savePath + ".campaign4.gz" :
        File.Exists(savePath + ".campaign3.gz") ? savePath + ".campaign3.gz" : savePath + ".campaign.gz";
    private MapAllegiance MassFriendly => massField!.PlayerSide == MassSide.Nato ? MapAllegiance.Nato : MapAllegiance.WarsawPact;
    private string MassFaction => massField!.PlayerSide == MassSide.Nato ? "北约" : "华约";

    private void OpenMass(Operations session)
    {
        var battle = new MassFieldSimulation(session.Scenario, freePlay: true);
        OpenMassWith(session, new MassRoster(), battle);
    }

    internal void OpenMassWith(Operations session, MassRoster roster, MassFieldSimulation simulation, MassSide side = MassSide.Nato,
        int? seat = null, int? selection = null)
    {
        timer.Stop();
        game = session;
        selected = townSector = 0;
        field = null;
        MassMode = true;
        massRoster = roster;
        massField = simulation;
        massLocations = new(roster, simulation);
        simulation.PlayerSide = side;
        massSeat = seat ?? roster.ArmyGroups[(int)side];
        Map.CancelBox();
        SetPicked([]);
        massSelection = selection ?? massSeat;
        if (selection is null) simulation.AutoCommand = !SuppressAutoCommand;
        ForecastResult.Visibility = Visibility.Collapsed;
        simulation.Connect(roster, massSeat);
        DispatchPanel.Visibility = Visibility.Visible;
        RelayMode.IsChecked = Desk.Enabled;
        lastJournalRevision = -1;
        massSpeed = 0;
        Map.DirectOrders = true;
        Map.MassLayers = true;
        Map.ResetMassSymbols();
        Map.MassFriendlySide = MassFriendly;
        Map.MassOrderOrigin = Map.MassOrderTarget = null;
        Map.ContactFront = [];
        Map.CommandRoute = Map.CommandWaypoints = [];
        Map.CommandRouteOrigin = null;
        Map.PlottingPlan = false;
        Map.DraftPlanRoutes = [];
        Map.SetMeasuring(false);
        Map.SetTownUnits([]);
        Map.FocusTown = null;
        Reports.Children.Clear();

        SeatButton.IsEnabled = true;
        SeatView.Content = "定位选中";
        FieldSpeed.Visibility = Visibility.Visible;
        FieldControls.Visibility = Visibility.Visible;
        TownControls.Visibility = AreaOrders.Visibility = FieldPlanButton.Visibility = FieldPlanPanel.Visibility = Visibility.Collapsed;
        AutoCommandBox.IsEnabled = true;
        syncingAuto = true;
        AutoCommandBox.IsChecked = simulation.AutoCommand;
        syncingAuto = false;
        FieldReactionRow.Visibility = Visibility.Collapsed;
        ClassicObjectiveDetail.Visibility = Visibility.Collapsed;
        AutoCommandBox.ToolTip = "让未受手动命令的部队自行行动。逐级指挥时，下级玩家席位所属部队不接收新的自动调度。";
        FieldSpeed.ToolTip = "左键切换 1× 至 64×，右键直接选择倍率。高负载时实际速度受设备性能限制。";
        RosterRank.IsEnabled = true;
        Map.DisplayGrade = null;
        SelectedUnitReadout.Visibility = Visibility.Visible;
        MapReadout.Text = "";
        RosterChildren.Content = "直属下级";
        AssembleField.Content = "集结";
        AssembleField.ToolTip = "在本部附近集结成方阵，障碍处留空。";
        SetFreeControls(simulation.FreePlay);
        if (!simulation.FreePlay) BuildObjectiveRows();
        syncingRoster = true;
        InitializeRoster();
        RosterRank.SelectedIndex = 0;
        RosterSearch.Clear();
        RosterTree.Items.Clear();
        massTreeNodes.Clear();
        RosterTree.Items.Add(MassNode(roster.ArmyGroups[(int)side], massTreeNodes));
        RosterPanel.Visibility = Visibility.Visible;
        RosterExpander.IsExpanded = true;
        syncingRoster = false;
        SyncMassTree(massSelection, massTreeNodes);
        RefreshMass();
        Map.FrameObjectives(false);
        Map.ResetMassSymbols();
        RefreshMassView();
        Desk.Capture(massLocations!);
        SetMassSpeed(0);
        Notice.Text = simulation.FreePlay ? "自由推演  ·  G 标记据点，右键设航点，空格推进" : "已暂停 · 右拖框选，右键设航点，空格推进";
    }

    private TreeViewItem MassNode(int id, Dictionary<int, TreeViewItem> nodes)
    {
        var node = new TreeViewItem
        {
            Header = RosterCaption(id), Tag = id, Foreground = Paint("#E6EDF3"),
            FontSize = 13, ToolTip = $"{massRoster!.Name(id)} · {RosterType(id)}"
        };
        if (nodes == massTreeNodes && pickedRoots.Contains(id)) node.Background = highlighted;
        nodes[id] = node;
        if (massRoster.FirstChild[id] < 0) return node;
        node.Items.Add(new TreeViewItem());
        node.Expanded += (_, _) =>
        {
            if (node.Items.Count != 1 || node.Items[0] is not TreeViewItem { Tag: null }) return;
            node.Items.Clear();
            foreach (int child in massRoster.Children(id).Reverse()) node.Items.Add(MassNode(child, nodes));
        };
        return node;
    }

    private void SyncMassTree(int id, Dictionary<int, TreeViewItem> nodes, bool collapseOtherBranches = false)
    {
        var path = new Stack<int>();
        for (int node = id; node >= 0; node = massRoster!.Parent[node]) path.Push(node);
        bool previous = syncingRoster;
        syncingRoster = true;
        if (collapseOtherBranches)
        {
            var visiblePath = path.ToHashSet();
            foreach (var (node, entry) in nodes)
                if (entry.IsExpanded && !visiblePath.Contains(node)) entry.IsExpanded = false;
        }
        while (path.TryPop(out int next))
        {
            if (!nodes.TryGetValue(next, out var entry)) break;
            if (path.Count > 0) entry.IsExpanded = true;
            else { entry.IsSelected = true; entry.BringIntoView(); }
        }
        syncingRoster = previous;
    }

    private void OpenMassSeatPicker(bool assign = false)
    {
        var dialog = new Window
        {
            Owner = this, Title = assign ? "选择受令部队" : "接管指挥席位",
            Width = 500, Height = 570, MinWidth = 380, MinHeight = 400,
            WindowStartupLocation = WindowStartupLocation.CenterOwner,
            Background = Paint("#17232E"), Foreground = Paint("#E6EDF3"), FontFamily = FontFamily
        };
        var dock = new DockPanel { Margin = new Thickness(16) };
        var heading = new TextBlock
        {
            Text = assign ? "选择本席指挥范围内的部队。" : "接管席位后，当前命令、地图和时间继续保留。",
            Foreground = Paint("#ABBFCE"), Margin = new Thickness(0, 0, 0, 10)
        };
        DockPanel.SetDock(heading, Dock.Top);
        dock.Children.Add(heading);
        var accept = new Button
        {
            Content = assign ? "选择部队" : "接管席位", Style = (Style)FindResource("AccentButton"),
            IsDefault = true, Margin = new Thickness(0, 10, 0, 0)
        };
        DockPanel.SetDock(accept, Dock.Bottom);
        dock.Children.Add(accept);
        var chooser = new TreeView
        {
            Background = Paint("#20313D"), BorderBrush = Paint("#40596B"),
            Foreground = Paint("#E6EDF3"), Padding = new Thickness(6)
        };
        var nodes = new Dictionary<int, TreeViewItem>();
        int root = assign ? massSeat : massRoster!.ArmyGroups[(int)massField!.PlayerSide];
        chooser.Items.Add(MassNode(root, nodes));
        dock.Children.Add(chooser);
        dialog.Content = dock;
        int? result = null;
        accept.Click += (_, _) => Select();
        chooser.MouseDoubleClick += (_, e) =>
        {
            if (e.OriginalSource is FrameworkElement element && element is TextBlock) Select();
        };
        dialog.PreviewKeyDown += (_, e) => { if (e.Key == Key.Escape) dialog.Close(); };
        dialog.Loaded += (_, _) => SyncMassTree(assign ? massSelection : massSeat, nodes);
        bool running = timer.IsEnabled;
        timer.Stop();
        try { dialog.ShowDialog(); }
        finally { if (running && IsLoaded) ResumeMassTimer(); }
        if (result is not int id) return;
        if (assign) SelectMassRoster(id);
        else TakeMassSeat(id);

        void Select()
        {
            if (chooser.SelectedItem is not TreeViewItem { Tag: int id }) return;
            result = id;
            dialog.DialogResult = true;
        }
    }

    private void TakeMassSeat(int id)
    {
        if (id < 0 || id >= massRoster!.Count || massRoster.Side[id] != (int)massField!.PlayerSide) return;
        ForecastResult.Visibility = Visibility.Collapsed;
        massSeat = Desk.Seat = massRoster.CommandNode(id);
        Map.ResetMassSymbols();
        lastJournalRevision = -1;
        Reports.Children.Clear();
        SelectMassRoster(massSeat);
        SetPicked([]);
        Desk.Capture(massLocations!);
        Notice.Text = $"已接管 {massRoster!.Name(id)}";
    }

    private void SelectMassRoster(int id)
    {
        if (massRoster is null) return;
        if (!massRoster.IsWithin(massSeat, id))
        {
            SyncMassTree(massSelection, massTreeNodes);
            Notice.Text = "该部队不在本席指挥范围内，可从顶部席位树接管";
            return;
        }
        bool changed = massSelection != id || Multi;
        SetPicked([id]);
        if (changed) ForecastResult.Visibility = Visibility.Collapsed;
        massSelection = id;
        SyncMassTree(id, massTreeNodes, collapseOtherBranches: changed);
        RefreshMass();
    }

    private void MassSelect(int mapId)
    {
        if (massRoster!.RosterByMapId.TryGetValue(mapId, out int id) &&
            massRoster.Side[id] == (int)massField!.PlayerSide)
            SelectMassRoster(id);
    }

    private void SelectMassSoldier(int entityId)
    {
        if (!MassMode || massField!.Units[entityId].Side != (int)massField.PlayerSide) return;
        if (massRoster!.RosterByEntity.TryGetValue(entityId, out int id)) SelectMassRoster(id);
    }

    private void QueueMassMapRefresh()
    {
        if (MassMode && !massCameraRefresh.IsEnabled) massCameraRefresh.Start();
    }

    private void RefreshMass(bool advancing = false)
    {
        var field = massField!;
        var roster = massRoster!;
        EnemyLossCount.Text = $"敌军减员  {field.EnemyLosses:N0} 人";
        RefreshDispatchPanel();
        if (!advancing) RefreshMassSelectionReadout(roster);
        RefreshMassView();
        if (!advancing || field.Ticks / 5 != lastAreaPulse) UpdateMassObjectives();
        lastAreaPulse = field.Ticks / 5;
        var order = MassOrderSummary();
        Map.MassSelection = AnchorForMassSelection();
        ShowMassRoute(order.Guide);
        Map.MassOrderOrigin = Map.MassOrderTarget = null;

        var profile = Multi ? null : ProfileForRoster(massSelection);
        double total = Multi ? picked.Sum(id => roster.Strength[id]) : roster.Strength[massSelection];
        string? duty = !Multi && DutyForRoster(massSelection) is PersonnelDuty detail ? CampaignCatalog.DutyLabel(detail) : null;
        string headcount = $"{order.Active:N0} / {total:N0} 人在队";
        if (order.TankSlots > 0) headcount += $" · 坦克 {order.Tanks:N0} / {order.TankSlots:N0} 辆";
        FieldActivity.Text = (duty ?? profile?.Label) is { } label ? $"{label} · {headcount}" : headcount;
        FieldActivity.ToolTip = order.RosterDetail;
        FieldCasualties.Text = !Multi && roster.IsTank(massSelection)
            ? $"车况 {field.Units[roster.EntityId[massSelection]].Strength:P0}"
            : $"本部减员 {total - order.Active:N0} 人";
        FieldRouteStatus.Visibility = Visibility.Visible;
        FieldRouteStatus.Text = order.Text + (Map.CommandWaypoints.Count + Map.PendingWaypoints.Count > 0
            ? (total > 1 ? "\n按排自动分路 · 选中下属查看各自路线" : "\n自动规划路径") : "");

        ClearField.Content = order.Scouting ? "取消侦察" : "设为侦察";
        GuardField.IsEnabled = StopField.IsEnabled = ClearField.IsEnabled = AssembleField.IsEnabled = order.Active > 0;
        PatrolField.Visibility = Visibility.Collapsed;
        Map.InvalidateVisual();
        RefreshMassClock();
    }

    private void RefreshMassSelectionReadout(MassRoster roster)
    {
        string faction = MassFaction;
        Map.MassSelectionName = roster.Grade[massSelection] == 6
            ? $"{roster.ShortName(roster.Parent[massSelection])} · {roster.ShortName(massSelection)}"
            : roster.ShortName(massSelection);
        Map.MassSelectionEntity = roster.Grade[massSelection] == 6 ? roster.EntityId[massSelection] : null;
        Map.CommandFormation = roster.MapId[massSelection];
        ScenarioTitle.Text = FreeMode ? "灰河走廊   /   自由推演" : game.Scenario.Name;
        SeatButton.Content = roster.Grade[massSeat] == MassRoster.GroupGrade
            ? $"{faction}集团军群 ▾" : $"{faction} · {roster.ShortName(massSeat)} ▾";
        SeatButton.ToolTip = roster.Name(massSeat);
        if (!FreeMode) Brief.Text = game.Scenario.Brief;
        RosterParent.IsEnabled = roster.Parent[massSelection] is int parent && parent >= 0 && roster.IsWithin(massSeat, parent);
        RosterChildren.IsEnabled = roster.FirstChild[massSelection] >= 0;
        string selectedName = roster.Name(massSelection);
        FieldSelection.Text = $"受令 · {roster.ShortName(massSelection)}";
        var profile = ProfileForRoster(massSelection);
        var equipment = profile is null ? [] : CampaignCatalog.Instance.Equipment(profile).ToArray();
        FieldSelection.ToolTip = profile is null ? selectedName :
            equipment.Length == 0 ? $"{selectedName}\n{profile.Label}\n装备档案待补" :
            $"{selectedName}\n{profile.Label}\n师级装备档案\n" + string.Join("\n", equipment.Select(item => $"{item.Label} · {item.Period}"));
        SelectedUnitReadout.Text = $"受令：{Map.MassSelectionName}";
        SelectedUnitReadout.ToolTip = selectedName;
        if (Multi)
        {
            FieldSelection.Text = "编组指挥";
            SelectedUnitReadout.Text = GroupTitle;
            FieldSelection.ToolTip = SelectedUnitReadout.ToolTip = SelectionSummary.ToolTip;
            Map.MassSelectionEntity = Map.CommandFormation = null;
            Map.MassSelectionName = GroupTitle;
        }
        FieldInstructions.Text = Multi ? "右拖重新框选   ·   Shift + 右拖加选   ·   Esc 单选" :
            "右拖框选   ·   左拖平移   ·   滚轮缩放";
        FieldSpeed.Content = $"{CampaignSpeeds[massSpeed]}×";
    }

    private void UpdateMassObjectives()
    {
        if (FreeMode) { UpdateSiteRows(); return; }
        var objectives = massField!.Objectives;
        Map.Objectives = objectives.Select((objective, index) => new MapObjective(
            game.Scenario.Sectors[index].Code, objective.Name, objective.Position, objective.Outline,
            objective.Contested ? "争夺中" : objective.Control switch
            {
                MassSide.Nato => "北约控制",
                MassSide.WarsawPact => "华约控制",
                _ => "未占领"
            }, objective.Control switch
            {
                MassSide.Nato => MapAllegiance.Nato,
                MassSide.WarsawPact => MapAllegiance.WarsawPact,
                _ => MapAllegiance.Contested
            })).ToArray();
        int held = objectives.Count(objective => objective.Control == massField.PlayerSide && objective.HeldSeconds >= 90);
        ObjectiveCount.Text = $"{held} / {objectives.Length / 2 + 1} 守住";
        for (int i = 0; i < rows.Count && i < objectives.Length; i++)
        {
            var objective = objectives[i];
            rows[i].Description.Text = "进入地形区域并守住";
            rows[i].Button.BorderBrush = i == selected ? accent : inactive;
            rows[i].Status.Text = objective.Contested ? "争夺中" : objective.Control is null ? "未占领" :
                $"{(objective.Control == MassSide.Nato ? "北约" : "华约")} · {Math.Min(objective.HeldSeconds, 90)} / 90 秒";
        }
        Map.Selected = selected;
    }

    private void RefreshMassView()
    {
        Map.FocusTown = Map.NearbyTown;
        MapTitle.Text = Map.Global ? "世界总览" : Map.NearbyTown?.Name ?? "灰河战区";
        AdaptMapBar();
        string grade = Map.FieldGrade switch { "员" => "单兵／单车", "旅" => "旅／团", _ => Map.FieldGrade };
        RosterScaleLabel.Text = $"地图 · {grade}" +
            (Map.DisplayGrade is null ? "" : Map.DisplayGrade == Map.FieldGrade ? "（锁定）" : "（放大可显示单兵／单车）");
        RefreshMassMap();
        Map.InvalidateVisual();
    }

    private void RefreshMassMap()
    {
        var field = massField!;
        var roster = massRoster!;
        string grade = Map.FieldGrade;
        var positions = massLocations!;
        var friendlyGroups = new HashSet<int>();
        var enemyGroups = new Dictionary<int, List<MassFormationLocation>>();
        var markers = new Dictionary<int, MapFormation>();
        var soldiers = new List<MassMapSoldier>();
        var camera = Map.CameraCenter;
        double horizontal = (Map.ActualWidth / 2 + 64) / Math.Max(Map.ViewScale, .001);
        double vertical = (Map.ActualHeight / 2 + 64) / Math.Max(Map.ViewScale, .001);
        int friendly = (int)field.PlayerSide;
        int displayGrade = grade switch
        {
            "集团军群" => MassRoster.GroupGrade, "军" => MassRoster.ArmyGrade, "师" => 0,
            "旅" => 1, "营" => 2, "连" => 3, "排" => 4, "班" => 5, _ => 6
        };

        int membersPerMarker = displayGrade switch
        {
            3 => MassRoster.SoldiersPerSquad * MassRoster.SquadsPerPlatoon * MassRoster.PlatoonsPerCompany,
            4 => MassRoster.SoldiersPerSquad * MassRoster.SquadsPerPlatoon,
            5 => MassRoster.SoldiersPerSquad,
            _ => 1
        };

        var stale = new List<MapFormation>();
        var reports = new List<MapReport>();
        for (int slot = 0; slot < field.Battalions.Count; slot++)
        {
            var battalion = field.Battalions[slot];
            int side = slot / MassFieldSimulation.BattalionsPerSide;
            if (side != friendly)
            {
                var known = Desk.Known(slot, out bool live);
                if (known is { } sighting)
                    reports.Add(new(slot, sighting.Position, field.Ticks - sighting.Second, live, sighting.Engaged));
                if (!live)
                {
                    if (known is { } report && IsNearView(report.Position))
                        stale.Add(new(null, $"最后报告 · {field.Ticks - report.Second} 秒前", grade, report.Position, 0,
                            (MapAllegiance)side, UnitSymbol.Infantry, LastKnown: true));
                    continue;
                }
            }
            if (battalion.Count == 0) continue;
            if (displayGrade is MassRoster.GroupGrade or MassRoster.ArmyGrade or <= 2)
            {
                int id = roster.BattalionId(slot);
                int formation = AncestorAtGrade(id);
                if (side == friendly) friendlyGroups.Add(formation);
                else
                {
                    if (!enemyGroups.TryGetValue(formation, out var elements))
                        enemyGroups[formation] = elements = [];
                    elements.Add(positions.Find(id));
                }
                continue;
            }

            if (!battalion.Intersects(camera, horizontal, vertical)) continue;
            for (int index = slot * MassFieldSimulation.BattalionSize; index < (slot + 1) * MassFieldSimulation.BattalionSize; index += membersPerMarker)
            {
                if (displayGrade == 6)
                {
                    var unit = field.Units[index];
                    if (unit.Strength <= 0 || !IsNearView(unit.Position)) continue;
                    int soldierId = roster.RosterByEntity[unit.Id];
                    soldiers.Add(new(unit.Id, unit.Position, (MapAllegiance)side, SymbolForDuty(unit.Duty), Multi ? side == friendly && SelectedBranch(soldierId) : soldierId == massSelection,
                        unit.Battalion, unit.Company, unit.Platoon, unit.Squad));
                }
                else
                {
                    int formation = AncestorAtGrade(roster.RosterByEntity[index]);
                    var located = positions.Find(formation);
                    if (located.Count > 0 && IsNearView(located.Position)) AddMarker(formation, located);
                }
            }
        }

        foreach (int id in friendlyGroups) AddMarker(id, positions.Find(id));
        foreach (var (id, elements) in enemyGroups)
            AddMarker(id, MassFormationLocations.Aggregate(displayGrade, elements));
        massMarkers = markers;

        Map.Reports = reports;
        Map.SetMassSymbols(massMarkers.Values.Concat(stale), soldiers);
        Map.ContactFront = Desk.Enabled ? [] : field.ContactFront.Where(contact => IsNearView(contact.Start)).Take(140).ToArray();
        Map.HighlightFormations = massMarkers.Keys.Where(map => SelectedBranch(roster.RosterByMapId[map])).ToHashSet();
        Map.PartialFormations = Multi ? massMarkers.Keys.Where(map => pickedParents.Contains(roster.RosterByMapId[map])).ToHashSet() : [];
        if (Map.ViewScale >= 75)
        {
            var coverage = new List<Km>();
            foreach (var (start, end) in Recipients.Select(roster.EntityRange))
            for (int slot = start / MassFieldSimulation.BattalionSize; slot * MassFieldSimulation.BattalionSize < end; slot++)
            {
                if (!field.Battalions[slot].Intersects(camera, horizontal + .2, vertical + .2)) continue;
                int next = Math.Min(end, (slot + 1) * MassFieldSimulation.BattalionSize);
                for (int id = Math.Max(start, slot * MassFieldSimulation.BattalionSize); id < next; id++)
                {
                    var unit = field.Units[id];
                    if (unit.Strength > 0 && IsNearView(unit.Position)) coverage.Add(unit.Position);
                }
            }
            int stride = Math.Max(1, (coverage.Count + 249) / 250);
            Map.SetCommandCoverage(coverage.Where((_, index) => index % stride == 0));
            Map.SetEnemyCoverage(soldiers.Where(unit => unit.Side != MassFriendly).Select(unit => unit.Position).Take(220));
        }
        else
        {
            Map.SetCommandCoverage([]);
            Map.SetEnemyCoverage([]);
        }

        bool IsNearView(Km position) => Math.Abs(position.Y - camera.Y) <= vertical &&
            Math.Abs(MapDistance.NearestCopy(position.X, camera.X) - camera.X) <= horizontal;

        int AncestorAtGrade(int id)
        {
            while (roster.Grade[id] != displayGrade) id = roster.Parent[id];
            return id;
        }

        void AddMarker(int id, MassFormationLocation location)
        {
            int mapId = roster.MapId[id];
            var duty = DutyForRoster(id);
            var symbol = duty.HasValue ? SymbolForDuty(duty.Value) :
                displayGrade is MassRoster.ArmyGrade or MassRoster.GroupGrade ? UnitSymbol.Headquarters :
                ProfileForRoster(id)?.Role == FormationRole.Armor ? UnitSymbol.Armor : UnitSymbol.Infantry;
            string markerGrade = grade == "旅" && roster.Side[id] == (int)MassSide.WarsawPact ? "团" : grade;
            markers.Add(mapId, new(mapId, roster.ShortName(id), markerGrade, location.Position, roster.Depth(id),
                (MapAllegiance)roster.Side[id], symbol, null, false, location.Count));
        }
    }

    private string RosterCaption(int id) => $"{RosterType(id)} · {massRoster!.ShortName(id)}";

    private string RosterType(int id) =>
        DutyForRoster(id) is PersonnelDuty duty ? CampaignCatalog.DutyLabel(duty) :
        massRoster!.Grade[id] is MassRoster.ArmyGrade or MassRoster.GroupGrade ? "合成编组" :
        ProfileForRoster(id)?.Role == FormationRole.Armor ? "装甲编成" : "机械化编成";

    private static UnitSymbol SymbolForDuty(PersonnelDuty duty) => duty switch
    {
        PersonnelDuty.Armor => UnitSymbol.Armor,
        PersonnelDuty.Command => UnitSymbol.Headquarters,
        PersonnelDuty.Recon => UnitSymbol.Recon,
        PersonnelDuty.Support => UnitSymbol.Support,
        _ => UnitSymbol.Infantry
    };

    private PersonnelDuty? DutyForRoster(int id)
    {
        var roster = massRoster!;
        if (roster.Grade[id] is < 3 or > 6) return null;
        var (start, _) = roster.EntityRange(id);
        return massField!.Units[start].Duty;
    }

    private CampaignFormationProfile? ProfileForRoster(int id)
    {
        if (massRoster!.Grade[id] is MassRoster.ArmyGrade or MassRoster.GroupGrade) return null;
        var (start, _) = massRoster.EntityRange(id);
        var unit = massField!.Units[start];
        return massField.FormationProfile(unit.Side, unit.Battalion);
    }

    private IEnumerable<int> MassEntitySelection() => Recipients.SelectMany(massRoster!.EntityIds);

    private Km? AnchorForMassSelection()
    {
        if (Multi)
        {
            var points = picked.Select(massLocations!.Find).Where(p => p.Count != 0).ToArray();
            if (points.Length == 0) return null;
            var origin = points[0].Position;
            return MapDistance.Wrap(new(points.Average(p => MapDistance.NearestCopy(p.Position.X, origin.X)),
                points.Average(p => p.Position.Y)));
        }
        var located = massLocations!.Find(massSelection);
        return located.Count > 0 ? located.Position : null;
    }

    private static readonly PersonnelDuty[] PersonnelDuties = Enum.GetValues<PersonnelDuty>();

    private (string Text, MassEntity? Guide, int Active, int Tanks, int TankSlots, bool Scouting, string RosterDetail)
        MassOrderSummary()
    {
        var field = massField!;
        MassEntity? representative = null;
        int active = 0, pieces = 0, moving = 0, scouting = 0, rallying = 0, tanks = 0, tankSlots = 0, engaged = 0;
        Span<int> dutyCounts = stackalloc int[PersonnelDuties.Length];
        dutyCounts.Clear();
        foreach (var (start, end) in Recipients.Select(massRoster!.EntityRange))
        for (int id = start; id < end; id++)
        {
            var unit = field.Units[id];
            if (unit.IsTank) tankSlots++;
            if (unit.Strength <= 0) continue;
            pieces++;
            active += unit.Personnel;
            if (unit.IsTank) tanks++;
            dutyCounts[(int)unit.Duty] += unit.Personnel;
            if (unit.Scouting) scouting++;
            if (unit.ContactUntil > field.Ticks) engaged++;
            if (unit.Route.Count == 0 && unit.Position == unit.Destination) continue;
            moving++;
            if (unit.Order == MassOrder.Rally) rallying++;
            if (representative is null || unit.Manual && !representative.Manual ||
                unit.Pins.Count > representative.Pins.Count) representative = unit;
        }
        string text = $"{moving:N0} 单元行进 · {pieces - moving:N0} 原地 · {scouting:N0} 侦察";
        if (engaged > 0) text += $" · {engaged:N0} 自动交战";
        if (rallying > 0) text += $" · {rallying:N0} 集结中";
        var rosterDetail = new string[PersonnelDuties.Length];
        foreach (var duty in PersonnelDuties)
        {
            int count = dutyCounts[(int)duty];
            double share = active == 0 ? 0 : (double)count / active;
            rosterDetail[(int)duty] = $"{CampaignCatalog.DutyLabel(duty)}  {count:N0} 人 · {share:P0}";
        }
        string details = string.Join("\n", rosterDetail);
        return (text, representative, active, tanks, tankSlots, scouting > 0, details);
    }

    private void IssueMassWaypoint(Km position, bool append = false)
    {
        SendDispatch(append ? DispatchKind.Extend : DispatchKind.Move, position);
    }

    private void OpenReports(IReadOnlyList<MapReport> reports)
    {
        var menu = new ContextMenu { PlacementTarget = Map, Placement = PlacementMode.MousePoint };
        var ordered = reports.OrderBy(r => r.Age).ThenBy(r => r.Slot).ToArray();
        var list = new ListBox
        {
            MinWidth = 315, MaxHeight = 295, BorderThickness = new Thickness(0),
            Background = Paint("#122432"), Foreground = Paint("#F1DAB0"),
            ItemsSource = ordered.Select(r => $"#{r.Slot % MassFieldSimulation.BattalionsPerSide + 1:000}   {r.State}   {r.Age} 秒前    {r.Position.X:F3}, {r.Position.Y:F3} km").ToArray()
        };
        list.SelectionChanged += (_, _) =>
        {
            if (list.SelectedIndex < 0) return;
            var item = ordered[list.SelectedIndex];
            menu.IsOpen = false;
            Map.CenterOn(item.Position, Math.Max(Map.ViewScale, 220));
            MapReadout.Text = $"{item.State} · 记录位置 {item.Position.X:F3}, {item.Position.Y:F3} km";
        };
        menu.Items.Add(list);
        menu.IsOpen = true;
    }

    private void OpenMassContact(MapFormation contact)
    {
        bool confirmed = !contact.LastKnown && contact.Id.HasValue;
        MassContactMenu(contact.Position, contact.Name, confirmed ? contact.Id : null, null);
    }

    private void OpenMassSoldierContact(int id)
    {
        var unit = massField!.Units[id];
        MassContactMenu(unit.Position, unit.IsTank ? "敌方坦克" : "敌方单兵", null, id);
    }

    private void MassContactMenu(Km position, string name, int? formationId, int? entityId)
    {
        var menu = new ContextMenu { PlacementTarget = Map, Placement = PlacementMode.MousePoint };
        var move = new MenuItem { Header = "设置地面航点" };
        move.Click += (_, _) => IssueMassWaypoint(position);
        menu.Items.Add(move);
        if (formationId.HasValue || entityId.HasValue)
        {
            var target = new MenuItem { Header = $"指定攻击目标 · {name}" };
            target.Click += (_, _) =>
            {
                if (entityId is int single)
                    SendDispatch(DispatchKind.Target, target: massRoster!.RosterByEntity[single]);
                else if (formationId is int map && massRoster!.RosterByMapId.TryGetValue(map, out int id))
                    SendDispatch(DispatchKind.Target, target: id);
            };
            menu.Items.Add(target);
        }

        var scout = new MenuItem { Header = "沿航点侦察" };
        scout.Click += (_, _) =>
        {
            SendDispatch(DispatchKind.Survey, position);
        };
        menu.Items.Add(scout);
        menu.IsOpen = true;
    }

    private void MassAssemble()
    {
        if (AnchorForMassSelection() is not { } center) return;
        SendDispatch(DispatchKind.Rally, center);
    }

    private void MassHold(bool defend = true)
    {
        SendDispatch(defend ? DispatchKind.Hold : DispatchKind.Stop);
    }

    private void MassClear()
    {
        var ids = MassEntitySelection();
        var battle = massField!;
        var sent = Desk.Pending.LastOrDefault(d => (Multi ? pickedRoots.Contains(d.Recipient) : d.Recipient == massSelection) &&
            d.Kind is DispatchKind.Scout or DispatchKind.Survey or DispatchKind.CancelScout);
        bool scouting = sent is not null ? sent.Kind == DispatchKind.CancelScout : !ids.Any(id => battle.Units[id].Scouting);
        SendDispatch(scouting ? DispatchKind.Scout : DispatchKind.CancelScout);
    }

    private void ReportMass(string text, bool unitOrder = true)
    {
        Notice.Text = text;
        string entry = unitOrder ? $"{massRoster!.ShortName(massSelection)} · {text}" : text;
        Desk.Record(massSeat, entry);
        RefreshDispatchPanel();
    }

    private void FocusMass(bool personnel = false)
    {
        if (AnchorForMassSelection() is not { } position) return;
        var grade = massRoster!.Grade[massSelection];
        double scale = personnel ? 8000 : grade switch
        {
            MassRoster.GroupGrade => 1.5, MassRoster.ArmyGrade => 3, 0 => 6, 1 => 18, 2 => 45,
            3 => 150, 4 => 500, 5 => 1250, _ => 8000
        };
        if (Multi && !personnel)
        {
            double extent = picked.Select(massLocations!.Find).Where(p => p.Count > 0)
                .Select(p => MapDistance.NearestCopy(p.Position, position).Distance(position)).DefaultIfEmpty().Max();
            scale = Math.Min(8000, Math.Min(Map.ActualHeight, Map.ActualWidth) / Math.Max(.01, 2.5 * extent));
        }
        Map.CenterOn(position, scale);
    }

    private void RefreshMassClock()
    {
        if (!MassMode || massField is null) return;
        Clock.Text = TimeSpan.FromHours(8).Add(TimeSpan.FromSeconds(massField.Seconds)).ToString(@"hh\:mm\:ss");
        string state = $"{(timer.IsEnabled ? "推进中" : "已暂停")} · {CampaignSpeeds[massSpeed]}×";
        ClockState.Text = massField.Winner is MassSide winner ? $"{MassVictoryText(winner)} · {state}" : state;
        Run.Content = timer.IsEnabled ? "暂停" : "推进时间";
        Step.Content = "单步 1 秒";
        Run.IsEnabled = Step.IsEnabled = true;
    }

    private static string MassVictoryText(MassSide winner) => winner == MassSide.Nato ? "北约达成目标" : "华约达成目标";

    private void AdvanceMass(bool render = true)
    {
        if (massField is not { } battle) return;
        ForecastResult.Visibility = Visibility.Collapsed;
        bool wasDecided = battle.Winner.HasValue;
        var previousOrder = Desk.Inbox;
        battle.Run(1);
        if (Desk.Inbox is { } incoming && incoming != previousOrder) timer.Stop();
        if (render || !timer.IsEnabled) RefreshMass(advancing: true);
        if (battle.Ticks % 10 == 0) Desk.Capture(massLocations!);
        if (battle.ShoreStops > 0)
            ReportMass($"{battle.ShoreStops:N0} 名本方单位在海岸停止 · 请补设陆上航点", unitOrder: false);
        if (!wasDecided && battle.Winner is MassSide winner)
            ReportMass($"{MassVictoryText(winner)} · 可继续推进与指挥", unitOrder: false);
    }

    internal string BenchmarkMassMap()
    {
        OpenMassPreview();
        var origin = massField!.Units[0].Position;
        var output = new List<string>();
        foreach (double scale in new[] { 150d, 1100d, 4200d })
        {
            for (int i = 0; i < 12; i++)
            {
                Map.FrameMapCoordinate(origin with { X = origin.X + .002 * i }, scale);
                RefreshMassView();
            }

            long allocated = GC.GetAllocatedBytesForCurrentThread();
            var samples = new double[100];
            for (int i = 0; i < samples.Length; i++)
            {
                Map.FrameMapCoordinate(origin with { X = origin.X + .002 * (i % 30) }, scale);
                long start = System.Diagnostics.Stopwatch.GetTimestamp();
                RefreshMassView();
                samples[i] = System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            }
            Array.Sort(samples);
            output.Add($"{scale:0} px/km · 100 refreshes · p50 {samples[49]:F3} ms · p95 {samples[94]:F3} ms · " +
                $"{(GC.GetAllocatedBytesForCurrentThread() - allocated) / 1024d / samples.Length:F1} KiB/refresh");
        }
        return string.Join(Environment.NewLine, output);
    }

    internal async Task<string> StressMassMap(int rounds)
    {
        OpenMassPreview();
        UpdateLayout();
        var battle = massField!;
        battle.AutoCommand = true;
        var towns = game.Scenario.Sectors.Select(sector => sector.Layout.Center).ToArray();
        const int framesPerRound = 144;
        int frames = framesPerRound * rounds;
        var frameMs = new double[frames];
        var tickMs = new List<double>();
        var roundMemory = new List<long>();
        using var process = System.Diagnostics.Process.GetCurrentProcess();
        long initial = process.PrivateMemorySize64, peak = initial;
        for (int i = 0; i < frames; i++)
        {
            int phase = i % framesPerRound / 24;
            int frame = i % 24;
            var town = towns[phase % towns.Length];
            (Km center, double scale) = phase switch
            {
                0 => (MapDistance.Project(171 + frame * .9, 35), .041),
                1 => (new(28 + frame * 6.2, 35 + frame * 4.5), 16),
                2 => (new(56 + frame * 4.8, 49 + frame * 3.5), 92),
                3 => (town with { X = town.X + Math.Sin(frame * .22) * .45 }, 290 + 36 * frame),
                4 => (town with { Y = town.Y + Math.Sin(frame * .29) * .26 }, 1600 + 150 * frame),
                _ => (town with { X = town.X + Math.Sin(frame * .25) * .12 }, 8000)
            };
            long begin = System.Diagnostics.Stopwatch.GetTimestamp();
            Map.FrameMapCoordinate(center, scale);
            if (i % 2 == 0)
            {
                long tick = System.Diagnostics.Stopwatch.GetTimestamp();
                AdvanceMass();
                tickMs.Add(System.Diagnostics.Stopwatch.GetElapsedTime(tick).TotalMilliseconds);
            }
            else
                RefreshMassView();
            await Dispatcher.Yield(DispatcherPriority.ApplicationIdle);
            frameMs[i] = System.Diagnostics.Stopwatch.GetElapsedTime(begin).TotalMilliseconds;
            if (i % 12 == 0)
            {
                process.Refresh();
                peak = Math.Max(peak, process.PrivateMemorySize64);
            }
            if ((i + 1) % framesPerRound == 0)
            {
                process.Refresh();
                roundMemory.Add(process.PrivateMemorySize64);
                peak = Math.Max(peak, process.PrivateMemorySize64);
            }
            await Task.Delay(6);
        }
        if (battle.Ticks != frames / 2)
            throw new InvalidOperationException("Campaign lost simulation steps during the map stress test.");

        int tickCount = battle.Ticks;
        try
        {
            await RunMassFileOperation(load: false);
            AdvanceMass();
            await RunMassFileOperation(load: true);
            if (ReferenceEquals(battle, massField) || massField?.Ticks != tickCount || !IsEnabled)
                throw new InvalidOperationException("Background save/load did not restore the stress-test checkpoint.");
        }
        finally { File.Delete(MassSavePath); }

        return $"{frames} dispatcher frames, {tickCount} ticks · {Latency("frame", frameMs)} · {Latency("tick", tickMs.ToArray())}" +
            $" · private memory {initial / 1048576:N0} → {peak / 1048576:N0} MiB peak" +
            $" · end of rounds {string.Join(", ", roundMemory.Select(bytes => $"{bytes / 1048576:N0}"))} MiB · background save/load passed";

        static string Latency(string label, double[] samples)
        {
            Array.Sort(samples);
            return $"{label} p95 {samples[(int)(samples.Length * .95) - 1]:F1} ms, max {samples[^1]:F1} ms";
        }
    }

    internal void VerifyContinuousCampaign(string? capture = null)
    {
        var scenario = scenarios.First(item => item.Mass);
        var roster = new MassRoster();
        var simulation = new MassFieldSimulation(scenario);
        VerifyOpeningDeployment(simulation);
        OpenMassWith(new Operations(scenario), roster, simulation);
        UpdateLayout();
        int division = roster.TopDivisions[0];
        int individual = roster.EntityIds(division).First(id => simulation.Units[id].Duty == PersonnelDuty.Infantry);
        int otherDivision = roster.TopDivisions[1];
        int otherSoldier = roster.EntityIds(otherDivision).First(id => simulation.Units[id].Duty == PersonnelDuty.Infantry);
        var armored = simulation.Units.Take(MassFieldSimulation.PerSide).First(unit => unit.Duty == PersonnelDuty.Armor);
        int armoredNode = roster.RosterByEntity[armored.Id];
        SelectMassSoldier(armored.Id);
        Map.FrameMapCoordinate(armored.Position, 8000);
        RefreshMass();
        Require(Map.MassSoldiers.Any(marker => marker.Id == armored.Id && marker.Selected && marker.Symbol == UnitSymbol.Armor) &&
            massTreeNodes[armoredNode].Header.ToString()!.StartsWith("装甲 · 坦克"), "The vehicle lost its type on the map or in the tree.");
        // Exercise the original direct controls separately from the relay checks below.
        RelayMode.IsChecked = false;
        RelayMode_Click(this, new());
        VerifyTankCommands();

        SelectMassSoldier(individual);
        Require(massTreeNodes[division].IsExpanded, "Selecting a soldier did not open its division.");
        SelectMassSoldier(otherSoldier);
        Require(massTreeNodes[otherDivision].IsExpanded && !massTreeNodes[division].IsExpanded,
            "Selecting a soldier left the previously selected division expanded.");
        massTreeNodes[otherDivision].IsSelected = true;
        Require(massSelection == otherDivision && massTreeNodes[otherDivision].IsExpanded &&
            roster.Children(otherDivision).All(child => !massTreeNodes[child].IsExpanded),
            "Selecting the parent in the tree left its unselected sub-branches expanded.");

        TakeMassSeat(division);
        var unit = simulation.Units[individual];
        Km initial = unit.Position;
        Map.FrameMapCoordinate(initial, 125);
        RefreshMass();
        IssueMassWaypoint(new(initial.X + .15, initial.Y));
        int single = roster.RosterByEntity[individual];
        TakeMassSeat(single);
        Require(Map.ViewScale == 125 && unit.Manual && simulation.Ticks == 0,
            "Taking a seat changed the camera, orders, or time.");
        Map.FrameMapCoordinate(initial, 8000);
        RefreshMass();
        Require(Map.MassSoldiers.Any(marker => marker.Id == individual && marker.Selected),
            "The same soldier must be selectable at city scale.");
        Require(Map.MassSelectionEntity == individual && Equals(SelectedUnitReadout.ToolTip, roster.Name(single)),
            "The map and command strip must identify the same soldier.");
        RosterRank.SelectedIndex = 8; // Squad in the mass roster.
        Require(Map.FieldGrade == "班" && Map.MassSoldiers.Count == 0 && Map.MassSelectionEntity == individual &&
            massSelection == single, "Changing the map layer changed the receiving unit.");
        RosterRank.SelectedIndex = 0;
        Require(Map.FieldGrade == "员" && Map.MassSoldiers.Any(marker => marker.Id == individual && marker.Selected),
            "Returning to automatic layers did not restore the highlighted soldier.");
        int squad = roster.Parent[single];
        Map.FrameMapCoordinate(initial, 1100);
        TakeMassSeat(squad);
        int squadMap = roster.MapId[squad];
        var anchor = massMarkers[squadMap].Position;
        double halfWidth = (Map.ActualWidth / 2 + 64) / Map.ViewScale;
        Map.FrameMapCoordinate(anchor with { X = anchor.X + halfWidth - .003 }, 1100);
        RefreshMassView();
        Require(massMarkers[squadMap].Position.Distance(anchor) < 0.000001,
            "Moving the viewport changed the squad's map position.");
        TakeMassSeat(single);
        Map.FrameMapCoordinate(initial, 8000);
        RefreshMass();
        var target = new Km(initial.X + .065, initial.Y + .008);
        unit.Order = MassOrder.Stop;
        Map.OrderAt(Map.ViewportPoint(target), false);
        Map.OrderAt(Map.ViewportPoint(new(initial.X + .08, initial.Y + .01)), true);
        Require(unit.Route.Count > 0 && unit.Order == MassOrder.Move, "Right-click and Shift+right-click did not set and append a route.");
        int contactId = MassFieldSimulation.PerSide;
        simulation.TargetEntities([unit.Id], [contactId]);
        IssueMassWaypoint(new(initial.X + .093, initial.Y + .01), append: true);
        Require(unit.Order == MassOrder.Attack && unit.TargetFirst == contactId, "Appending a waypoint discarded the existing target.");
        FieldSpeed_Click(this, new());
        FieldSpeed_Click(this, new());
        Require(timer.Interval == TimeSpan.FromSeconds(.25), "4× speed should advance in single steps, four times per second.");
        MassClear();
        Require(unit.Scouting, "Scouting must belong to the commanded soldier.");
        AdvanceMass();
        Require(simulation.Ticks == 1 && unit.Position != initial, "One step must move the same soldier by one second.");
        var moved = unit.Position;
        var route = unit.Route.ToArray();
        TakeMassSeat(division);
        Require(ReferenceEquals(massField, simulation) && unit.Position == moved && simulation.Ticks == 1,
            "Returning to the division changed campaign state.");
        int enemy = MassFieldSimulation.PerSide;
        int enemyNode = roster.RosterByEntity[enemy];
        SelectMassRoster(enemyNode);
        Require(massSelection == division, "A seat was able to command an opposing unit.");
        TakeMassSeat(single);
        SaveMass();
        AdvanceMass();
        LoadMass();
        Require(massField!.Ticks == 1 && massSeat == single && Map.ViewScale == 8000 &&
            massField.Units[individual].Position == moved && massField.Units[individual].Scouting &&
            massField.Units[individual].Route.SequenceEqual(route), "Campaign save did not restore camera, seat, scouting or movement.");
        var loaded = massField;
        var saveBytes = File.ReadAllBytes(MassSavePath);
        File.WriteAllBytes(MassSavePath, saveBytes[..8]);
        bool rejected = false;
        try { LoadMass(); }
        catch (Exception error) when (error is IOException or InvalidDataException) { rejected = true; }
        Require(ReferenceEquals(massField, loaded) && rejected, "A truncated save displaced the active battle.");
        File.Delete(MassSavePath);

        Map.FrameMapCoordinate(MapDistance.Project(179.99, 40), 40);
        Km offMapOrder = MapDistance.Project(-179.99, 40);
        var wrapped = Map.LocationAt(Map.ViewportPoint(offMapOrder));
        Require(MapDistance.Between(offMapOrder, wrapped) < .002, "World wrap changed the waypoint location.");

        VerifyFieldUpdates(scenario, roster, individual, capture);
        VerifyFreePlay(scenario, roster, individual, capture);
        VerifyBoxSelection(scenario, roster, individual, capture);
        VerifyDispatches(scenario, roster, individual);
        VerifyPlayAfterVictory();
        VerifyTerrainAndData();
        VerifyFormationOrders();
        VerifyDetachedMarkers();
        OpenMassWith(new Operations(scenario), roster, new MassFieldSimulation(scenario), MassSide.WarsawPact);
        TakeMassSeat(enemyNode);
        IssueMassWaypoint(new(124, 140));
        Require(massField.Units[enemy].Manual && !massField.Units[0].Manual, "Pact command selected the wrong faction.");
        VerifyContacts();
        if (capture is not null)
        {
            var crew = massField.Units.Skip(MassFieldSimulation.PerSide).Take(MassFieldSimulation.BattalionSize)
                .First(member => member.Duty == PersonnelDuty.Armor);
            TakeMassSeat(roster.RosterByEntity[crew.Id]);
            var townCenter = scenario.Sectors[0].Layout.Center;
            var position = crew.Position;
            Map.FrameMapCoordinate(new((townCenter.X + position.X) / 2, (townCenter.Y + position.Y) / 2), 1800);
            RefreshMass();
            Map.ResetMassSymbols();
            RefreshMassView();
            UpdateLayout();
            var bitmap = new System.Windows.Media.Imaging.RenderTargetBitmap(
                (int)ActualWidth, (int)ActualHeight, 96, 96, System.Windows.Media.PixelFormats.Pbgra32);
            bitmap.Render(this);
            var encoder = new System.Windows.Media.Imaging.PngBitmapEncoder();
            encoder.Frames.Add(System.Windows.Media.Imaging.BitmapFrame.Create(bitmap));
            using var output = File.Create(capture);
            encoder.Save(output);
        }

        void VerifyOpeningDeployment(MassFieldSimulation fresh)
        {
            foreach (int first in new[] { 0, MassFieldSimulation.PerSide })
            {
                var members = fresh.Units.Skip(first).Take(MassFieldSimulation.BattalionSize).Where(unit => unit.Personnel > 0).ToArray();
                Require(members.All(unit => unit.Position == unit.Destination && unit.Order != MassOrder.Rally),
                    "An opening formation started with a move or rally order.");
                int densestSquare = members.Max(unit => members.Count(other =>
                    Math.Abs(other.Position.X - unit.Position.X) <= .05 &&
                    Math.Abs(other.Position.Y - unit.Position.Y) <= .05));
                Require(densestSquare < 150, $"Opening formation still crowds {densestSquare} members into 100 meters.");
            }
        }

        void VerifyTankCommands()
        {
            int company = roster.Parent[roster.Parent[roster.Parent[armoredNode]]];
            var companyUnits = roster.EntityIds(company).Select(id => simulation.Units[id]).ToArray();
            var vehicles = companyUnits.Where(unit => unit.IsTank).ToArray();
            int expected = CampaignSlot.TanksPerPlatoon * MassRoster.PlatoonsPerCompany;
            Require(vehicles.Length == expected && companyUnits.Sum(unit => unit.Personnel) == roster.Strength[company] &&
                roster.EntityIds(armoredNode).SequenceEqual([armored.Id]) &&
                roster.RosterByEntity[armored.Id + 1] == armoredNode, "Armor company counted or exposed crew slots as vehicles.");
            var destination = new Km(armored.Position.X + .075, armored.Position.Y);
            var unchanged = vehicles.Skip(1).Select(unit => unit.Destination).ToArray();
            IssueMassWaypoint(destination);
            Require(armored.Manual && armored.Position != armored.Destination &&
                vehicles.Skip(1).Select(unit => unit.Destination).SequenceEqual(unchanged) &&
                FieldActivity.Text.Contains("坦克 1 / 1 辆"), "An individual vehicle order changed another vehicle.");
            simulation.HoldEntities([armored.Id], defend: true);

            var legacy = new MassFieldSimulation(scenario);
            legacy.Units[armored.Id].Strength = 0;
            for (int index = armored.Id + 1; index < armored.Id + CampaignSlot.TankCrew; index++)
                legacy.Units[index].Strength = 1;
            using var state = new MemoryStream();
            using (var writer = new BinaryWriter(state, System.Text.Encoding.UTF8, leaveOpen: true)) legacy.Save(writer);
            state.Position = 0;
            using (var reader = new BinaryReader(state)) legacy.Load(reader, mergeLegacyCrew: true);
            Require(legacy.Units[armored.Id].Strength == .75f && legacy.Units[armored.Id + 1].Strength == 0,
                "A legacy save did not consolidate the vehicle's crew state.");
        }

        void VerifyTerrainAndData()
        {
            var catalog = CampaignCatalog.Instance;
            Require(catalog.TemplateCount == 6 && catalog.EquipmentCount == 18 && catalog.SurfaceCount == 7,
                "The packaged campaign is missing its formation, equipment or surface catalog.");
            var model = new CampaignTerrain(catalog);
            Require(Math.Abs(model.Rate(new(199.999, 100), null, FormationRole.Mechanized) -
                model.Rate(new(200.001, 100), null, FormationRole.Mechanized)) < .002,
                "Movement has a discontinuity at the high resolution map boundary.");
            var town = scenario.Sectors[0].Layout;
            var townGround = TownGround.For(town);
            var road = town.Center;
            var regional = model.Rate(road, null, FormationRole.Mechanized);
            Require(Math.Abs(regional - model.Rate(road, townGround, FormationRole.Mechanized)) > .005 &&
                Math.Abs(model.Inspect(road, townGround).Height - townGround.Height(road)) < .001,
                "The tactical level did not use its local ground.");
            var crossing = new MassFieldSimulation(scenario);
            var piece = crossing.Units[0];
            piece.Position = piece.Destination = new(199.995, 80);
            crossing.SetEntitiesDestination([piece.Id], new(200.03, 80));
            crossing.Run(30);
            Require(piece.Position.X >= 200.025 && piece.Position.X < 200.031,
                "An issued order could not cross the high resolution map boundary.");

            var england = MapDistance.Project(.7, 51.25);
            var france = MapDistance.Project(2.45, 50.30);
            Require(WorldLand.Contains(england) && WorldLand.Contains(france), "Land raster rejected a continental waypoint.");
            double water = Enumerable.Range(1, 99).Select(part => part / 100d)
                .First(part => !WorldLand.Contains(england.Approach(france, part)));
            double land = water - .01;
            for (int i = 0; i < 32; i++)
            {
                double mid = (land + water) / 2;
                if (WorldLand.Contains(england.Approach(france, mid))) land = mid;
                else water = mid;
            }
            var offshore = MapDistance.Project(-30, 42);
            piece.Position = piece.Destination = england.Approach(france, land - .002 / england.Distance(france));
            Require(crossing.SetEntitiesDestination([piece.Id], france) &&
                !crossing.SetEntitiesDestination([piece.Id], offshore, append: true) && piece.Destination == france &&
                model.Inspect(offshore, null).Exposure is null, "An offshore waypoint changed the existing land order.");
            crossing.Run(20);
            Require(WorldLand.Contains(piece.Position) && piece.Order == MassOrder.Stop && piece.Destination == piece.Position,
                "A land-to-land route crossed a sea channel.");

            var samples = Enumerable.Range(0, 15).SelectMany(row => Enumerable.Range(0, 21).Select(column =>
                new Km(road.X + (column - 10) * .01, road.Y + (row - 7) * .01)));
            Km sheltered = samples.First(at => model.Exposure(at, townGround) < .8 &&
                townGround.WalkableSegment(at, at with { X = at.X + .02 }));
            var opponent = crossing.Units[MassFieldSimulation.PerSide];
            foreach (var member in crossing.Units)
                if (member != piece && member != opponent) member.Strength = 0;
            opponent.Position = opponent.Destination = sheltered;
            opponent.Manual = true;
            piece.Position = piece.Destination = sheltered with { X = sheltered.X + .02 };
            crossing.SetScouting([piece.Id], false);
            crossing.TargetEntities([piece.Id], [opponent.Id]);
            crossing.Run(20);
            double expected = 1 - .13 * model.Exposure(sheltered, townGround);
            Require(Math.Abs(opponent.Strength - expected) < .001,
                $"The inspected terrain predicted strength {expected:F3}; the exchange left {opponent.Strength:F3}.");

            piece.Position = piece.Destination = offshore;
            using var state = new MemoryStream();
            using (var writer = new BinaryWriter(state, System.Text.Encoding.UTF8, leaveOpen: true)) crossing.Save(writer);
            state.Position = 0;
            var recovered = new MassFieldSimulation(scenario);
            Km opening = recovered.Units[piece.Id].Position;
            using (var reader = new BinaryReader(state)) recovered.Load(reader);
            Require(recovered.Units[piece.Id].Position == opening && recovered.Units[piece.Id].Destination == opening,
                "A legacy save reintroduced a ground unit at sea.");
        }

        void VerifyFormationOrders()
        {
            var battle = new MassFieldSimulation(scenario);
            OpenMassWith(new Operations(scenario), roster, battle);
            int squad = roster.Parent[single];
            int platoon = roster.Parent[squad];
            foreach (int id in roster.EntityIds(platoon))
                battle.Units[id].Position = battle.Units[id].Destination = new(45 + (id % 50) * .002, 75);
            battle.Run(1);
            foreach (int group in new[] { squad, platoon })
            {
                TakeMassSeat(group);
                var pieces = roster.EntityIds(group).Select(id => battle.Units[id]).ToArray();
                MassAssemble();
                int width = (int)Math.Ceiling(Math.Sqrt(pieces.Length));
                Require(pieces.All(piece => piece.Order == MassOrder.Rally) &&
                    pieces.Select(piece => piece.Destination.X).Distinct().Count() == (pieces.Length + width - 1) / width &&
                    pieces.Select(piece => piece.Destination.Y).Distinct().Count() == width,
                    "Explicit rally did not create the square for a group in open ground.");
                var rally = pieces.Select(piece => piece.Destination).ToArray();
                IssueMassWaypoint(new(55, 90), append: true);
                Require(pieces.Select((piece, index) => piece.Order == MassOrder.Move && piece.Pins.Count == 1 &&
                    piece.Pins[0].Click == new Km(55,90) && piece.Route.Count > 0 && !piece.Route.Contains(rally[index])).All(ok => ok) &&
                    pieces.Select(piece => piece.Destination.Y).Distinct().Count() == pieces.Length,
                    "An ordinary waypoint retained the rally square or its queued positions.");
                MassAssemble();
                foreach (var piece in pieces) piece.Position = piece.Destination;
                battle.TargetEntities(roster.EntityIds(group), [MassFieldSimulation.PerSide]);
                Require(pieces.Select((piece, index) => piece.Order == MassOrder.Attack &&
                    piece.Destination != rally[index] && piece.Position.Distance(piece.Destination) < .01).All(valid => valid),
                    "An attack retained rally slots or moved toward the opponent.");
            }
            int company = roster.Parent[platoon];
            var duties = roster.Children(roster.Parent[company]).Select(DutyForRoster).ToArray();
            Require(duties.Contains(PersonnelDuty.Support) && duties.Distinct().Count() > 2 &&
                battle.Units.Any(piece => piece.Duty == PersonnelDuty.Recon && piece.Scouting) &&
                battle.Units.Where(piece => piece.Side != 0 && piece.Duty == PersonnelDuty.Support)
                    .All(piece => piece.Position == piece.Destination) &&
                roster.Strength[roster.ArmyGroups[0]] == MassRoster.SoldiersPerSide &&
                roster.Strength[roster.ArmyGroups[1]] == MassRoster.SoldiersPerSide,
                "Specialist companies changed headcounts or did not reach the roster.");
        }

        void VerifyDetachedMarkers()
        {
            var battle = new MassFieldSimulation(scenario);
            OpenMassWith(new Operations(scenario), roster, battle);
            int squad = roster.Parent[single];
            var (start, end) = roster.EntityRange(squad);
            for (int index = start; index < end; index++)
            {
                var unit = battle.Units[index];
                var position = (index - start) switch
                {
                    6 => new Km(59, 70), // A detached soldier near the old arithmetic mean.
                    > 6 => new Km(62, 70),
                    _ => new Km(58 + (index - start) * .001, 70)
                };
                unit.Position = unit.Destination = position;
            }
            battle.Run(1);
            TakeMassSeat(squad);
            Map.FrameMapCoordinate(new(58, 70), 1100);
            RefreshMass();
            var marker = massMarkers[roster.MapId[squad]];
            Require(marker.Position.X is >= 58 and < 58.01 && Map.MassSelection == marker.Position &&
                roster.EntityIds(squad).Any(id => battle.Units[id].Position == marker.Position),
                "A dispersed squad marker left the living main body.");
            RosterRank.SelectedIndex = 0;
            Map.FrameMapCoordinate(new(58, 70), 8000);
            RefreshMass();
            Require(Map.MassSelection == marker.Position &&
                Map.MassSoldiers.Any(soldier => soldier.Position == marker.Position),
                "Zooming to personnel moved the selected command anchor.");
            int movingId = end - 1;
            battle.SetEntitiesDestination([movingId], new(62.015, 70));
            RefreshMass();
            Require(Map.CommandRouteOrigin == battle.Units[movingId].Position && Map.MassSelection != Map.CommandRouteOrigin,
                "A detached member's route was drawn from the main body's location.");
        }

        void VerifyPlayAfterVictory()
        {
            var battle = new MassFieldSimulation(scenario);
            OpenMassWith(new Operations(scenario), roster, battle);
            AutoCommandBox.IsChecked = false; // Keep the original unattended one-side victory fixture.
            for (int iteration = 0; iteration < 240 && battle.Winner is null; iteration++)
            {
                battle.Run(4);
                AdvanceMass();
            }
            Require(battle.Winner is MassSide.WarsawPact && Run.IsEnabled && Step.IsEnabled,
                "Victory froze the campaign or disabled its time controls.");
            int victoryTick = battle.Ticks;
            Require(Reports.Children.OfType<TextBlock>().Count(row => row.Text.Contains("可继续推进与指挥")) == 1,
                "Victory must be announced once.");

            TakeMassSeat(single);
            var soldier = battle.Units[individual];
            IssueMassWaypoint(soldier.Position with { X = soldier.Position.X - .015 });
            Require(soldier.Manual && soldier.Destination != soldier.Position, "Victory prevented issuing an order.");
            Run_Click(this, new());
            Require(timer.IsEnabled && ClockState.Text.Contains("推进中"), "The campaign cannot resume after victory.");
            Run_Click(this, new());
            Step_Click(this, new());
            Require(battle.Ticks == victoryTick + 1 && ClockState.Text.Contains("华约达成目标"), "A later tick lost the recorded result.");

            SaveMass();
            LoadMass();
            Require(massField!.Winner == MassSide.WarsawPact && massField.Ticks == victoryTick + 1 && massSeat == single,
                "Save/load omitted the result, clock, or seat of an ongoing campaign.");
            Step_Click(this, new());
            Require(massField.Ticks == victoryTick + 2, "A loaded campaign froze after victory.");
            File.Delete(MassSavePath);
        }

        static void VerifyContacts()
        {
            var battle = new MassFieldSimulation();
            var friendly = battle.Units[0];
            var opponent = battle.Units[MassFieldSimulation.PerSide];
            friendly.Position = friendly.Destination = new(30, 40);
            opponent.Position = opponent.Destination = new(30.3, 40);
            battle.TargetEntities([friendly.Id], [opponent.Id]);
            battle.Run(20);
            Require(friendly.Strength == 1 && opponent.Strength == 1, "Units exchanged fire outside the game range.");
            opponent.Position = opponent.Destination = new(30.015, 40);
            battle.Run(20);
            Require(friendly.Strength < 1 && opponent.Strength < 1 && battle.Contacts > 0,
                "Separated soldiers did not exchange fire in range.");
            Require(battle.ObservedNow(MassFieldSimulation.BattalionsPerSide), "Contact did not reach reconnaissance.");
            opponent.Position = opponent.Destination = new(31, 40);
            battle.Run(5);
            Require(!battle.ObservedNow(MassFieldSimulation.BattalionsPerSide) &&
                battle.ReportFor(MassFieldSimulation.BattalionsPerSide).HasValue,
                "Lost contact did not retain a last-known report.");
        }

        static void Require(bool value, string failure)
        {
            if (!value) throw new InvalidOperationException(failure);
        }
    }

    private sealed record MassSaveState(OperationScenario Scenario, MassSide Side, int Seat, int Selection,
        Km Camera, double Scale, MassFieldSimulation Battle, int[]? Group = null);

    private async Task RunMassFileOperation(bool load)
    {
        if (massFileBusy) return;
        if (load && !File.Exists(MassReadPath))
        {
            Notice.Text = "还没有本版本的战役存档";
            return;
        }
        massFileBusy = true;
        bool resume = timer.IsEnabled;
        timer.Stop();
        IsEnabled = false;
        Notice.Text = load ? "正在读取战役…" : "正在保存战役…";
        try
        {
            if (load)
            {
                var saved = await Task.Run(ReadMass);
                if (!IsLoaded) return;
                ApplyMassSave(saved);
                resume = false;
            }
            else
            {
                var saved = CaptureMassSave();
                await Task.Run(() => WriteMass(saved));
                Notice.Text = "战役、席位与地图视野已保存";
            }
        }
        finally
        {
            massFileBusy = false;
            if (IsLoaded)
            {
                IsEnabled = true;
                if (resume) ResumeMassTimer();
                RefreshMassClock();
            }
        }
    }

    private MassSaveState CaptureMassSave() =>
        new(game.Scenario, massField!.PlayerSide, massSeat, massSelection, Map.CameraCenter, Map.ViewScale, massField, Multi ? picked : null);

    private void SaveMass() => WriteMass(CaptureMassSave());

    private void WriteMass(MassSaveState saved)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(MassSavePath)!);
        string temp = MassSavePath + ".tmp";
        using (var file = File.Create(temp))
        using (var zipped = new GZipStream(file, CompressionLevel.Fastest))
        using (var output = new BinaryWriter(zipped))
        {
            output.Write("SilentCorridor.Campaign.5");
            output.Write(saved.Scenario.Id);
            output.Write((byte)saved.Side);
            output.Write(saved.Seat);
            output.Write(saved.Selection);
            MassFieldSimulation.WritePoint(output, saved.Camera);
            output.Write(saved.Scale);
            saved.Battle.Save(output, includePins: true);
            saved.Battle.Dispatches!.Save(output, saved.Group);
            saved.Battle.SaveSites(output);
        }
        File.Move(temp, MassSavePath, true);
    }

    private void LoadMass() => ApplyMassSave(ReadMass());

    private MassSaveState ReadMass()
    {
        using var file = File.OpenRead(MassReadPath);
        using var zipped = new GZipStream(file, CompressionMode.Decompress);
        using var input = new BinaryReader(zipped);
        string version = input.ReadString();
        if (version is not ("SilentCorridor.Campaign.1" or "SilentCorridor.Campaign.2" or "SilentCorridor.Campaign.3" or "SilentCorridor.Campaign.4" or "SilentCorridor.Campaign.5"))
            throw new InvalidDataException("存档版本不兼容。");
        string scenarioId = input.ReadString();
        var scenario = scenarios.FirstOrDefault(item => item.Mass && item.Id == scenarioId)
            ?? throw new InvalidDataException("找不到存档剧本。");
        var side = (MassSide)input.ReadByte();
        int seat = input.ReadInt32(), selection = input.ReadInt32();
        Km camera = MassFieldSimulation.ReadPoint(input);
        double scale = input.ReadDouble();
        var roster = massRoster!;
        if (!Enum.IsDefined(side) || seat < 0 || seat >= roster.Count || selection < 0 || selection >= roster.Count ||
            roster.Side[seat] != (int)side || !roster.IsWithin(seat, selection) || !double.IsFinite(scale) || scale <= 0)
            throw new InvalidDataException("席位或地图视野无效。");

        var simulation = new MassFieldSimulation(scenario) { PlayerSide = side };
        simulation.Load(input, mergeLegacyCrew: version == "SilentCorridor.Campaign.1", includePins: version is "SilentCorridor.Campaign.4" or "SilentCorridor.Campaign.5");
        seat = roster.CommandNode(seat);
        selection = roster.CommandNode(selection);
        var desk = simulation.Connect(roster, seat, initialReport: false);
        if (version is "SilentCorridor.Campaign.3" or "SilentCorridor.Campaign.4" or "SilentCorridor.Campaign.5") desk.Load(input);
        else desk.Enabled = false;
        if (version == "SilentCorridor.Campaign.5") simulation.LoadSites(input);
        return new(scenario, side, seat, selection, camera, scale, simulation, desk.LoadedGroup);
    }

    private void ApplyMassSave(MassSaveState saved)
    {
        if (FreeMode) saved.Battle.EnterFreePlay();
        OpenMassWith(new Operations(saved.Scenario), massRoster!, saved.Battle, saved.Side, saved.Seat, saved.Selection);
        if (saved.Group is { Length: > 1 } group) SelectBox(group, false);
        Map.FrameMapCoordinate(saved.Camera, saved.Scale);
        RefreshMass();
        Notice.Text = "已从保存时刻继续 · 当前暂停";
    }
}
