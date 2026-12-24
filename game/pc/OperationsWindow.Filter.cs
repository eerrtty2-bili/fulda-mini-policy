using System.Windows;
using System.Windows.Controls;

namespace SilentCorridor;

public partial class OperationsWindow
{
    private int[] boxScope = [];
    private bool applyingDutyFilter;
    private static readonly string[] DutyNames = ["步兵", "装甲", "侦察", "指挥", "保障"];
    private readonly List<int>[] dutyGroups =
        Enum.GetValues<PersonnelDuty>().Select(_ => new List<int>()).ToArray();

    private void SetupDutyFilter(int[] roots)
    {
        boxScope = roots;
        foreach (var group in dutyGroups) group.Clear();
        var counts = new int[dutyGroups.Length];
        var roster = massRoster!;
        var field = massField!;
        // A mixed parent can contain vehicles and non-vehicle crew. Only return a
        // complete subtree if every live member has the selected duty.
        void Split(int node)
        {
            var (start, end) = roster.EntityRange(node);
            PersonnelDuty? duty = null;
            int count = 0;
            for (int id = start; id < end; id++)
            {
                var member = field.Units[id];
                if (member.Strength <= 0 || member.Personnel == 0) continue;
                if (duty.HasValue && member.Duty != duty)
                {
                    foreach (int child in roster.Children(node)) Split(child);
                    return;
                }
                duty = member.Duty;
                count++;
            }
            if (duty is not { } role) return;
            dutyGroups[(int)role].Add(node);
            counts[(int)role] += count;
        }
        foreach (int node in roots) Split(node);
        DutyButtons.Children.Clear();
        Add(-1, "全部", counts.Sum());
        foreach (int index in new[] { 1, 0, 2, 3, 4 }) Add(index, DutyNames[index], counts[index]);
        FilterPanel.Visibility = Visibility.Visible;
        StyleFilter(-1);

        void Add(int role, string label, int count)
        {
            var button = new Button
            {
                Content = $"{label} {count}", Tag = role, IsEnabled = count > 0,
                Style = (Style)FindResource("OpsButton"), FontSize = 12, Padding = new Thickness(2,2,2,2),
                MinHeight = 26, Margin = new Thickness(1), ToolTip = $"框选时{label}单位 {count:N0} 个，按在场单兵或车辆计数"
            };
            button.Click += (_, _) => ApplyDutyFilter(role);
            DutyButtons.Children.Add(button);
        }
    }

    private void VerifyFieldUpdates(OperationScenario scenario, MassRoster roster, int member, string? capture)
    {
        static void Check(bool pass, string reason)
        {
            if (!pass) throw new InvalidOperationException("Field updates: " + reason);
        }
        var sim = new MassFieldSimulation(scenario, freePlay: true);
        OpenMassWith(new Operations(scenario), roster, sim);
        RelayMode.IsChecked = false;
        RelayMode_Click(this, new());
        var root = roster.TopDivisions[0];
        var all = roster.EntityIds(root).ToArray();
        SelectBox([root], false);
        Check(FilterPanel.IsVisible && DutyButtons.Children.Count == 6, "single formation filter");
        foreach (var duty in Enum.GetValues<PersonnelDuty>())
        {
            int[] expected = all.Where(i => sim.Units[i].Duty == duty).ToArray();
            if (expected.Length == 0) continue;
            ApplyDutyFilter((int)duty);
            Check(MassEntitySelection().Order().SequenceEqual(expected.Order()), "scope " + duty);
        }
        ApplyDutyFilter((int)PersonnelDuty.Armor);
        IssueMassWaypoint(new(61, 82));
        Check(all.Any(i => sim.Units[i].IsTank) &&
            all.All(i => sim.Units[i].Manual == sim.Units[i].IsTank), "mixed vehicles leaked into selection");
        Check(Map.BranchRoutes.Count is > 0 and <= 12, "filtered movement branches");
        ApplyDutyFilter(-1);
        Check(!Multi && massSelection == root && MassEntitySelection().SequenceEqual(all), "reset filter");
        var friend = sim.Units[member];
        int node = roster.RosterByEntity[member];
        int squad = roster.Parent[node], platoon = roster.Parent[squad];
        int slot = member / MassFieldSimulation.BattalionSize;
        TakeMassSeat(roster.BattalionId(slot));
        Check(!FilterPanel.IsVisible, "filter leaked to new seat");
        Km center = new(63,81);
        friend.Position = friend.Destination = center;
        SelectMassRoster(node);
        IssueMassWaypoint(new(63.65,81.4));
        Check(friend.Route.Count > 0 && friend.Destination == new Km(63.65,81.4) && friend.Pins.Count == 1, "solo planner");
        ClearRoute_Click(this,new());
        sim.HoldEntities([member], false);
        sim.AutoCommand = false;
        var enemy = sim.Units.Skip(MassFieldSimulation.PerSide).First(u => u.IsTank);
        enemy.Position = enemy.Destination = new(63.01,81);
        enemy.Manual = true;
        enemy.Strength = .001f;
        sim.Run(5);
        RefreshMass();
        Check(friend.ContactUntil > sim.Ticks && FieldRouteStatus.Text.Contains("自动交战"), "idle encounter");
        sim.Run(15);
        RefreshMass();
        Check(sim.EnemyLosses == enemy.Personnel && enemy.Strength == 0 && Desk.Log.Any(m => m.Text.Contains("敌军减员")) &&
            EnemyLossCount.Text.Contains($"{enemy.Personnel} 人"), "casualty count");
        sim.Run(5);
        Check(sim.EnemyLosses == enemy.Personnel, "duplicate casualty");
        RelayMode.IsChecked = true;
        RelayMode_Click(this,new());
        var spot = new Km(63.09,81.06);
        int remote = MassFieldSimulation.BattalionsPerSide * 2 - 1;
        Desk.Publish(remote,slot,new(spot,sim.Ticks));
        Desk.Publish(remote,slot,new(spot,sim.Ticks));
        Desk.Publish(remote-1,slot,new(spot,sim.Ticks));
        Map.FrameMapCoordinate(center, 920);
        SelectBox([roster.BattalionId(slot)], false);
        RefreshMass();
        UpdateLayout();
        var stack = Map.ReportStacks().Single(s => s.Items.Any(r => r.Slot == remote));
        Check(stack.Items.Count == 2 && stack.Items.All(r => r.Live), "stack dropped coincident reports");
        IReadOnlyList<MapReport>? opened = null;
        void CaptureList(IReadOnlyList<MapReport> details) => opened = details;
        Map.ReportsChosen -= OpenReports;
        Map.ReportsChosen += CaptureList;
        try { Check(Map.InspectReports(stack.Badge.TopLeft + new Vector(4,4), false) && opened?.Count == 2, "stack list"); }
        finally { Map.ReportsChosen -= CaptureList; Map.ReportsChosen += OpenReports; }
        if (capture is not null) SaveView(this, capture + ".reports.png");
        SaveMass();
        LoadMass();
        sim = massField!;
        Check(sim.EnemyLosses == enemy.Personnel && Desk.Log.Any(m => m.Text.Contains("敌军减员")) &&
            Map.Reports.Count(r => r.Position == spot) == 2, "lost totals, log or markers on load");
        System.IO.File.Delete(MassSavePath);
        TakeMassSeat(platoon);
        SelectMassRoster(node);
        IssueMassWaypoint(new(62,81));
        TakeMassSeat(squad);
        SetMassSpeed(CampaignSpeeds.Length - 1);
        int before = sim.Ticks;
        ResumeMassTimer();
        for (int i = 0; i < 3 && timer.IsEnabled; i++)
        {
            stepCredit = 5;
            TickMassClock();
        }
        Check(!timer.IsEnabled && Desk.Inbox is not null && sim.Ticks == before + CampaignDispatch.Hop &&
            FieldSpeed.Content.ToString() == "64×", "fast clock passed an incoming order");
        Desk.Cancel(Desk.Inbox!, "test");
        before = sim.Ticks;
        Step_Click(this, new());
        Check(sim.Ticks == before + 1, "fast single-step");
        sim.Run(181);
        RefreshMass();
        Check(!Map.Reports.Any(r => r.Position == spot), "stale stack");
    }

    private void StyleFilter(int role)
    {
        foreach (Button button in DutyButtons.Children)
        {
            bool chosen = (int)button.Tag == role;
            button.BorderBrush = chosen ? green : inactive;
            button.Foreground = chosen ? green : cyan;
            button.Background = chosen ? highlighted : background;
        }
        FilterCaption.Text = $"框选分类   /   {(role < 0 ? "全部单位" : DutyNames[role] + "单位")}    ·    单兵与车辆";
    }

    private void ApplyDutyFilter(int role)
    {
        if (!MassMode || boxScope.Length == 0) return;
        int[] nodes = role < 0 ? boxScope : dutyGroups[role].ToArray();
        if (nodes.Length == 0) return;
        applyingDutyFilter = true;
        try { SelectBox(nodes, false); }
        finally { applyingDutyFilter = false; }
        StyleFilter(role);
        Notice.Text = role < 0 ? "已恢复原框选范围" : $"仅选中{DutyNames[role]}单位 · 点击「全部」恢复原框选范围";
    }
}
