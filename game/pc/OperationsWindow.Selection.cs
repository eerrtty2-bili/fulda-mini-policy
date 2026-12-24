using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;

namespace SilentCorridor;

public partial class OperationsWindow
{
    // Selection is expressed as disjoint roster subtrees, never as a common ancestor.
    private int[] picked = [];
    private readonly HashSet<int> pickedRoots = [];
    private readonly HashSet<int> pickedParents = [];
    private bool Multi => picked.Length > 1;
    private int Primary => MassMode ? massSelection : fieldCommand;
    private int[] Recipients => Multi ? picked : [Primary];
    private string GroupTitle => $"已选 {picked.Length:N0} 个单位";

    private int? SelectionNode(int id, bool individual)
    {
        if (!MassMode)
            return field is not null && !individual && Campaign.IsWithin(game.State.Seat, id) ? id : null;
        var roster = massRoster!;
        var lookup = individual ? roster.RosterByEntity : roster.RosterByMapId;
        return lookup.TryGetValue(id, out int node) && roster.IsWithin(massSeat, node) ? node : null;
    }

    private int ParentNode(int id) => MassMode ? massRoster!.Parent[id] : Campaign.Seats[id].Parent;

    private bool SelectedBranch(int id)
    {
        if (!Multi) return massRoster!.IsWithin(massSelection, id);
        for (int node = id; node >= 0; node = ParentNode(node))
            if (pickedRoots.Contains(node)) return true;
        return false;
    }

    private void SetPicked(int[] ids)
    {
        if (!applyingDutyFilter)
        {
            boxScope = [];
            FilterPanel.Visibility = Visibility.Collapsed;
        }
        if (ids.Length == 0 || !picked.SequenceEqual(ids)) EndRouteChain();
        picked = ids;
        pickedRoots.Clear();
        pickedParents.Clear();
        if (Multi)
        {
            pickedRoots.UnionWith(ids);
            foreach (int id in ids)
                for (int p = ParentNode(id); p >= 0 && pickedParents.Add(p); p = ParentNode(p)) { }
        }
        if (MassMode)
            foreach (var (id, node) in massTreeNodes)
                node.Background = pickedRoots.Contains(id) ? highlighted : null;
        Map.GroupSelection = Multi;
        if (!Multi) Map.HighlightFormations = [];
        SelectionActions.Visibility = ShowWhen(Multi);
        if (Multi)
        {
            SelectionCount.Text = GroupTitle;
            SelectionSummary.ToolTip = string.Join("\n", ids.Take(12).Select(i =>
                MassMode ? massRoster!.Name(i) : Campaign.SeatPath(i))) + (ids.Length > 12 ? "\n…" : "");
        }
    }

    private void SelectBox(int[] hits, bool append)
    {
        if (hits.Length == 0)
        {
            Notice.Text = "框内没有本席可指挥的单位，已保留原选择";
            return;
        }
        var nodes = hits.ToHashSet();
        if (append) nodes.UnionWith(boxScope.Length > 0 ? boxScope : picked);
        bool HasAncestor(int id)
        {
            for (int p = ParentNode(id); p >= 0; p = ParentNode(p))
                if (nodes.Contains(p)) return true;
            return false;
        }
        int[] result = nodes.Where(n => !HasAncestor(n)).Order().ToArray();
        if (result.Length == 1)
        {
            if (MassMode) SelectMassRoster(result[0]);
            else SelectFieldUnit(result[0]);
        }
        if (result.Length > 1)
        {
            SetPicked(result);
            ForecastResult.Visibility = Visibility.Collapsed;
            if (MassMode)
            {
                massSelection = result[0];
                SyncMassTree(massSelection, massTreeNodes, true);
            }
            else
            {
                fieldCommand = result[0];
                SyncRosterSelection();
            }
            Refresh();
        }
        Notice.Text = Multi ? $"{GroupTitle} · 右键下令，Shift 拖框追加" : "已选中 1 个单位";
        if (MassMode && !applyingDutyFilter) SetupDutyFilter(result);
        OrderScroll.ScrollToTop();
    }

    private void ExitGroup_Click(object sender, RoutedEventArgs e)
    {
        if (!Multi) return;
        if (MassMode) SelectMassRoster(massSelection);
        else SelectFieldUnit(fieldCommand);
        Notice.Text = "已恢复单选";
    }

    private void SelectionList_Click(object sender, RoutedEventArgs e)
    {
        var menu = new ContextMenu { PlacementTarget = SelectionSummary };
        var list = new ListBox { Width = 330, MaxHeight = 335, MinHeight = 50, Background = Paint("#142532"),
            Foreground = Paint("#DBEAF1"), BorderThickness = new Thickness(0), FontSize = 13 };
        list.ItemsSource = picked.Select(i => MassMode ? massRoster!.Name(i) : Campaign.SeatPath(i)).ToArray();
        list.SelectionChanged += (_, _) =>
        {
            if (list.SelectedIndex < 0) return;
            int id = picked[list.SelectedIndex];
            menu.IsOpen = false;
            if (MassMode) SelectMassRoster(id);
            else SelectFieldUnit(id);
        };
        menu.Items.Add(list);
        menu.IsOpen = true;
    }

    private void VerifyBoxSelection(OperationScenario scenario, MassRoster roster, int first, string? capture)
    {
        static void Check(bool pass, string issue)
        {
            if (!pass) throw new InvalidOperationException("Box selection: " + issue);
        }
        var battle = new MassFieldSimulation(scenario);
        OpenMassWith(new Operations(scenario), roster, battle);
        Check(battle.AutoCommand && AutoCommandBox.IsChecked == true, "new games must enable auto command");
        AutoCommandBox.IsChecked = false;
        int one = roster.RosterByEntity[first], squad = roster.Parent[one];
        int[] ids = roster.EntityIds(squad).Take(4).ToArray();
        var center = new Km(63, 81);
        for (int i = 0; i < ids.Length; i++)
        {
            var member = battle.Units[ids[i]];
            member.Position = member.Destination = center with { X = center.X + i * .017 };
        }
        battle.Run(1);
        TakeMassSeat(squad);
        Map.FrameMapCoordinate(center, 4500);
        RefreshMass();
        UpdateLayout();
        Point a = Map.ViewportPoint(center) - new Vector(14, 18);
        Point b = Map.ViewportPoint(battle.Units[ids[1]].Position) + new Vector(14, 18);
        Check(SelectionNode(MassFieldSimulation.PerSide, true) is null, "opposing unit selectable");
        Check(SelectionNode(roster.EntityIds(roster.TopDivisions[1]).First(), true) is null, "unrelated unit selectable");
        Map.BeginBox(b);
        Map.MoveBox(a);
        Map.FinishBox(a, false);
        Check(picked.SequenceEqual(ids.Take(2).Select(i => roster.RosterByEntity[i])) &&
            Map.MassSoldiers.Count(u => u.Selected) == 2, "reverse drag or highlights");
        Check(!Desk.Pending.Any() && !ids.Any(i => battle.Units[i].Manual), "drag sent a waypoint");
        var third = Map.ViewportPoint(battle.Units[ids[2]].Position);
        Map.BeginBox(third - new Vector(13, 12));
        Map.FinishBox(third + new Vector(13, 12), true);
        Check(picked.Length == 3, "shift drag failed");
        Map.BeginBox(a);
        Map.MoveBox(b);
        Map.CancelBox();
        Map.FinishBox(a, false);
        Map.BeginBox(new(5, 5));
        Map.FinishBox(new(40, 40), false);
        Check(picked.Length == 3 && !Desk.Pending.Any(), "empty or cancelled selection issued an order");
        Point target = Map.ViewportPoint(new(63.02,81.025));
        Map.BeginBox(target);
        Map.FinishBox(target + new Vector(1,1), false);
        Check(Desk.Pending.Count == 3, "click after selection did not dispatch to all three");
        Km p1 = new(63.02, 81.025), p2 = new(63.065, 81.06);
        Check(Map.PendingWaypoints.Count == 1 && Map.PendingWaypoints[0].Distance(p1) < .000001,
            "paused order missing or release jitter moved the pin");
        RouteChain.IsChecked = true;
        RouteChain_Click(this, new());
        Map.OrderAt(Map.ViewportPoint(p2), false);
        Check(Desk.Pending.Count == 6 && Map.PendingWaypoints.Count == 2 &&
            Map.PendingWaypoints[1].Distance(p2) < .000001 && Map.CommandFormation is null, "group chain");
        Map.FrameRoute(false);
        UpdateLayout();
        Map.PreviewRouteAt(new(475, 204));
        UpdateLayout();
        if (capture is not null) SaveView(this, capture + ".routes.png");
        Check(PinVisible(p1, 0xFFD080) && PinVisible(p2, 0xFFD080), "queued pins not rendered");
        EndRouteChain();
        CancelDispatch_Click(this, new());
        Check(Desk.Pending.Count == 3 && Map.PendingWaypoints.Count == 1, "batch recall removed the wrong orders");
        SaveMass();
        LoadMass();
        battle = massField!;
        Check(!battle.AutoCommand && picked.Length == 3 && Desk.Pending.Count == 3, "save/load lost selection or settings");
        battle.Run(CampaignDispatch.Hop);
        Check(ids.Take(3).All(i => battle.Units[i].Manual) && !battle.Units[ids[3]].Manual &&
            ids.Take(3).Select(i => battle.Units[i].Destination).Distinct().Count() == 3, "wrong group moved");
        RefreshMass();
        Check(Map.PendingWaypoints.Count == 0 && Map.CommandWaypoints.Count == 1 &&
            Map.CommandWaypoints[0].Distance(p1) < .000001, "offset replaced the clicked point");
        IssueMassWaypoint(p2, true);
        Map.FrameRoute(false);
        UpdateLayout();
        Check(PinVisible(p1, 0x80F4E0) && PinVisible(p2, 0xFFD080), "active/queued pins not rendered");
        if (capture is not null) SaveView(this, capture + ".mixed.png");
        battle.Run(CampaignDispatch.Hop);
        SaveMass();
        LoadMass();
        battle = massField!;
        Check(Map.CommandWaypoints.Count == 2 && Map.CommandWaypoints[1] == p2 && Map.PendingWaypoints.Count == 0, "active pins lost after load");
        RelayMode.IsChecked = false;
        RelayMode_Click(this, new());
        MassHold(false);
        Check(!FitRoute.IsEnabled && Map.CommandWaypoints.Count == 0, "stale route after stop");
        Check(ids.Take(3).All(i => battle.Units[i].Order == MassOrder.Stop), "direct command missed units");
        SelectBox([squad], true);
        Check(!Multi && massSelection == squad, "nested selection was not deduplicated");
        TakeMassSeat(roster.ArmyGroups[0]);
        Map.FrameMapCoordinate(scenario.Sectors[0].Layout.Center, 220);
        RefreshMass();
        var area = new Rect(new Size(Map.ActualWidth, Map.ActualHeight));
        int[] markers = Map.HitBox(area);
        Check(markers.Length > 1, "formation hit test");
        Map.BeginBox(area.TopLeft);
        Map.FinishBox(area.BottomRight, false);
        Check(Multi && picked.SequenceEqual(markers), "formation selection");
        if (capture is not null)
        {
            Map.ResetMassSymbols();
            RefreshMassView();
            Map.BeginBox(new(75, 84));
            Map.MoveBox(new(335, 303));
            UpdateLayout();
            SaveView(this, capture + ".box.png");
            Map.CancelBox();
            var oldSize = new Size(Width, Height);
            Width = 1024;
            Height = 720;
            UpdateLayout();
            SaveView(this, capture + ".small.png");
            Width = oldSize.Width;
            Height = oldSize.Height;
            UpdateLayout();
            var menu = new StartWindow(scenarios);
            var root = (FrameworkElement)menu.Content;
            root.Measure(new Size(1040,660));
            root.Arrange(new Rect(0,0,1040,660));
            root.UpdateLayout();
            SaveView(root, capture + ".menu.png");
            menu.Close();
        }
        // Verify a group passing through an occupied node can be forwarded in one operation.
        RelayMode.IsChecked = true;
        RelayMode_Click(this, new());
        int platoon = roster.Parent[squad];
        TakeMassSeat(platoon);
        SelectBox(ids.Take(3).Select(id => roster.RosterByEntity[id]).ToArray(), false);
        MassHold();
        TakeMassSeat(squad);
        battle.Run(2);
        Check(Desk.Inbox is not null, "missing bulk inbox");
        Desk.Accept();
        Check(Desk.Inbox is null, "bulk relay required one click per unit");
        battle.Run(2);
        Check(ids.Take(3).All(id => battle.Units[id].Order == MassOrder.Defend), "batch relay not delivered");
        SelectBox(ids.Take(2).Select(id => roster.RosterByEntity[id]).ToArray(), false);
        ExitGroup_Click(this, new());
        Check(!Multi && !Map.GroupSelection, "exit selection");
        SelectMassRoster(one);
        var solo = battle.Units[first];
        solo.Manual = false;
        solo.Order = MassOrder.Move;
        solo.Destination = new(63.7, 81.9);
        RelayMode.IsChecked = false;
        RelayMode_Click(this, new());
        IssueMassWaypoint(p1, true);
        Check(!solo.Route.Contains(new Km(63.7, 81.9)) && Map.CommandWaypoints.SequenceEqual(new[] { p1 }), "auto joined manual route");
        IssueMassWaypoint(p2, true);
        Map.FrameMapCoordinate(p2, 20000);
        RefreshMass();
        UpdateLayout();
        Check(PinVisible(p2, 0x80F4E0), "single pin hidden with offscreen origin");
        IssueMassWaypoint(p1);
        Check(Map.CommandWaypoints.SequenceEqual(new[] { p1 }), "replace left stale pins");
        IssueMassWaypoint(p2, true);
        Map.FrameMapCoordinate(p1, 50);
        RefreshMass();
        UpdateLayout();
        Check(PinVisible(p1, 0x80F4E0) && PinVisible(Map.LocationAt(Map.ViewportPoint(p2) + new Vector(28, 0)), 0x80F4E0),
            "overlapping numbers unreadable after zooming out");
        solo.Position = solo.Pins[0].Stop;
        battle.Run(1);
        RefreshMass();
        Check(Map.CommandWaypoints.SequenceEqual(new[] { p2 }), "passed pin was not retired");
        SelectMassRoster(roster.RosterByEntity[ids[3]]);
        Check(Map.CommandWaypoints.Count == 0 && Map.PendingWaypoints.Count == 0, "route leaked to unrelated selection");
        File.Delete(MassSavePath);

        // Version 3 stored movement nodes but no clicked coordinates.
        string previous = savePath + ".campaign3.gz";
        using (var file = File.Open(previous, FileMode.CreateNew))
        using (var zipped = new System.IO.Compression.GZipStream(file, System.IO.Compression.CompressionLevel.Fastest))
        using (var output = new BinaryWriter(zipped))
        {
            output.Write("SilentCorridor.Campaign.3");
            output.Write(scenario.Id);
            output.Write((byte)battle.PlayerSide);
            output.Write(massSeat);
            output.Write(one);
            MassFieldSimulation.WritePoint(output, Map.CameraCenter);
            output.Write(Map.ViewScale);
            battle.Save(output);
            Desk.Save(output);
        }
        try
        {
            LoadMass();
            Check(Map.CommandWaypoints.SequenceEqual(new[] { solo.Destination }), "legacy route missing");
        }
        finally { File.Delete(previous); }

        bool PinVisible(Km at, int rgb)
        {
            Point point = Map.TranslatePoint(Map.ViewportPoint(at), this);
            var bitmap = new System.Windows.Media.Imaging.RenderTargetBitmap((int)ActualWidth, (int)ActualHeight,
                96, 96, System.Windows.Media.PixelFormats.Pbgra32);
            bitmap.Render(this);
            var pixels = new int[20 * 20];
            bitmap.CopyPixels(new Int32Rect((int)point.X - 10, (int)point.Y - 10, 20, 20), pixels, 80, 0);
            return pixels.Count(pixel => (pixel & 0xFFFFFF) == rgb) > 90;
        }
    }

    internal static void SaveView(FrameworkElement view, string file)
    {
        var bitmap = new System.Windows.Media.Imaging.RenderTargetBitmap((int)view.ActualWidth, (int)view.ActualHeight,
            96, 96, System.Windows.Media.PixelFormats.Pbgra32);
        bitmap.Render(view);
        var encoder = new System.Windows.Media.Imaging.PngBitmapEncoder();
        encoder.Frames.Add(System.Windows.Media.Imaging.BitmapFrame.Create(bitmap));
        using var output = File.Create(file);
        encoder.Save(output);
    }

    private bool ApplyFieldOrder(Func<int, bool> issue)
    {
        if (field is null) return false;
        bool issued = false;
        foreach (int id in Recipients)
        {
            if (!issue(id)) continue;
            field.NoteManualOrder(id);
            issued = true;
        }
        return issued;
    }
}
