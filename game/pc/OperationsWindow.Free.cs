using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;

namespace SilentCorridor;

public partial class OperationsWindow
{
    private bool FreeMode => MassMode && massField?.FreePlay == true;
    private int chosenSite = -1;

    private void SetFreeControls(bool free)
    {
        CancelSiteMode();
        Map.FreeMap = free;
        EnemyLossCount.Visibility = ShowWhen(MassMode);
        chosenSite = -1;
        rows.Clear();
        SectorRows.Children.Clear();
        MarkSite.Visibility = ShowWhen(free);
        LegacyButton.Visibility = ShowWhen(!free);
        ScenarioButton.Content = free ? "操作指南   F1" : "剧本";
        ObjectiveTitle.Text = free ? "我的据点" : "作战目标";
        SiteActions.Visibility = Visibility.Collapsed;
        ViewArea.Content = free ? "附近城镇" : "查看目标区";
        if (free)
        {
            Brief.Text = "左键查看地表和高程。按 G 再左键标记据点，或直接右键下达移动。";
            MapReadout.Text = "G 标记据点   ·   单击地面查看地形   ·   F1 操作指南";
            OrderScroll.ScrollToTop();
        }
    }

    private void MarkSite_Click(object sender, RoutedEventArgs e)
    {
        if (!FreeMode) return;
        if (Map.SitePicking) { CancelSiteMode(); return; }
        EndRouteChain();
        Map.SetMeasuring(false);
        Map.SitePicking = true;
        Map.Cursor = Cursors.Cross;
        MarkSite.Content = "取消标记   Esc";
        MapReadout.Text = "左键放置半径 250 米的据点，按 Esc 取消";
        Map.InvalidateVisual();
    }

    private void CancelSiteMode()
    {
        if (!Map.SitePicking) return;
        Map.SitePicking = false;
        Map.Cursor = Cursors.Arrow;
        MarkSite.Content = "标记据点   G";
        MapReadout.Text = "左键查看地形   ·   G 标记据点";
        Map.InvalidateVisual();
    }

    private void PlaceSite(Km at)
    {
        if (!FreeMode || !Map.SitePicking) return;
        var battle = massField!;
        var site = battle.AddSite(at);
        if (site is null)
        {
            MapReadout.Text = battle.Sites.Count >= MassFieldSimulation.SiteLimit ?
                "据点已满，先移除一个标记" : "请在陆地上选择，距其他标记至少 10 米";
            return;
        }
        CancelSiteMode();
        ChooseSite(battle.Sites.Count - 1, false);
        Notice.Text = $"已标记{site.Name} · 尚未改变部队路线";
    }

    private void ChooseSite(int index, bool focus)
    {
        if (!FreeMode || index < 0 || index >= massField!.Sites.Count) return;
        chosenSite = index;
        var site = massField.Sites[index];
        UpdateSiteRows();
        if (focus) Map.CenterOn(site.Position, Math.Clamp(Map.ViewScale, 180, 850));
        else rows[index].Button.BringIntoView();
        Map.InvalidateVisual();
    }

    private void SiteGo_Click(object sender, RoutedEventArgs e)
    {
        if (!FreeMode || chosenSite < 0) return;
        CancelSiteMode();
        EndRouteChain();
        IssueMassWaypoint(massField!.Sites[chosenSite].Position);
        OrderScroll.ScrollToTop();
    }

    private void SiteRemove_Click(object sender, RoutedEventArgs e)
    {
        if (!FreeMode || chosenSite < 0) return;
        massField!.Sites.RemoveAt(chosenSite);
        chosenSite = Math.Min(chosenSite, massField.Sites.Count - 1);
        rows.Clear();
        SectorRows.Children.Clear();
        UpdateSiteRows();
        Map.InvalidateVisual();
        Notice.Text = "已移除据点标记，单位路线保留";
    }

    private void UpdateSiteRows()
    {
        var battle = massField!;
        var sites = battle.Sites;
        Map.Selected = chosenSite;
        SiteActions.Visibility = ShowWhen(chosenSite >= 0);
        SiteGo.Content = chosenSite < 0 ? "前往据点" : $"前往{sites[chosenSite].Name}";
        ObjectiveCount.Text = $"控制 {sites.Count(s => s.Control == battle.PlayerSide)} / {sites.Count}";
        Brief.Text = sites.Count == 0 ? "左键查看地形与高程。按 G 再点地图，选定自己的据点。也可直接移动，自由探索。" :
            "点击据点定位。半径 250 米内仅一方在场即控制，双方在场为争夺。每 5 秒更新。";
        var areas = new List<MapObjective>(sites.Count);
        for (int i = 0; i < sites.Count; i++)
        {
            var site = sites[i];
            if (rows.Count <= i)
            {
                int index = i;
                var info = battle.InspectTerrain(site.Position);
                var panel = new StackPanel();
                var title = new TextBlock { Text = site.Name, FontSize = 14, FontWeight = FontWeights.SemiBold };
                var surface = new TextBlock { Text = $"{info.Surface}   ·   {info.Height:F0} 米", Foreground = muted, FontSize = 11 };
                var status = new TextBlock { HorizontalAlignment = HorizontalAlignment.Right, VerticalAlignment = VerticalAlignment.Center, FontSize = 12 };
                panel.Children.Add(title);
                panel.Children.Add(surface);
                var grid = new Grid();
                grid.Children.Add(panel);
                grid.Children.Add(status);
                var button = new Button { Style = (Style)FindResource("OpsButton"), Content = grid, Height = 50,
                    HorizontalContentAlignment = HorizontalAlignment.Stretch, Margin = new Thickness(0,0,0,5) };
                button.Click += (_, _) => ChooseSite(index, true);
                rows.Add(new(button, title, surface, status));
                SectorRows.Children.Add(button);
            }
            var row = rows[i];
            row.Button.BorderBrush = chosenSite == i ? accent : inactive;
            string text = site.Contested ? "争夺中" : site.Control is null ? "无人控制" :
                $"{(site.Control == battle.PlayerSide ? "我方" : "对方")}  {site.HeldSeconds} 秒";
            row.Status.Text = text;
            row.Status.Foreground = site.Contested ? accent : site.Control is null ? muted : site.Control == battle.PlayerSide ? green : red;
            areas.Add(new("◆", site.Name, site.Position, site.Outline, text, site.Control switch
            {
                MassSide.Nato => MapAllegiance.Nato,
                MassSide.WarsawPact => MapAllegiance.WarsawPact,
                _ => MapAllegiance.Contested
            }));
        }
        Map.Objectives = areas;
    }

    private void VerifyFreePlay(OperationScenario scenario, MassRoster roster, int member, string? capture)
    {
        static void Check(bool ok, string reason)
        {
            if (!ok) throw new InvalidOperationException("Free play: " + reason);
        }
        var battle = new MassFieldSimulation(scenario, freePlay: true);
        OpenMassWith(new Operations(scenario), roster, battle);
        UpdateLayout();
        Check(FreeMode && Map.Objectives?.Count == 0 && rows.Count == 0 && RequestMission.Visibility == Visibility.Collapsed &&
            MarkSite.Visibility == Visibility.Visible && battle.AutoCommand, "opening state");
        if (capture is not null) SaveView(this, capture + ".free.png");
        int one = roster.RosterByEntity[member];
        int squad = roster.Parent[one], platoon = roster.Parent[squad], company = roster.Parent[platoon];
        TakeMassSeat(company);
        int[] members = roster.EntityIds(company).ToArray();
        var center = new Km(63, 81);
        foreach (int id in members)
        {
            var unit = battle.Units[id];
            unit.Position = unit.Destination = center with { Y = center.Y + (id - members[0]) * .001 };
        }
        battle.Run(1);
        MarkSite_Click(this, new());
        PlaceSite(center);
        Check(battle.Sites.Count == 1 && battle.Sites[0].Control == MassSide.Nato &&
            !Map.SitePicking && !Desk.Pending.Any(), "marking or local control");
        MarkSite_Click(this, new());
        PlaceSite(center);
        Check(Map.SitePicking && battle.Sites.Count == 1, "duplicate marker");
        CancelSiteMode();
        Km a = new(63.45,81.16), b = new(63.72,80.94);
        MarkSite_Click(this, new());
        PlaceSite(a);
        SiteGo_Click(this, new());
        IssueMassWaypoint(b, true);
        var leaders = members.GroupBy(i => i / MassRoster.SlotsPerPlatoon).Select(g => battle.Units[g.First()]).ToArray();
        Check(Map.BranchRoutes.Count == 1 && leaders.Length == 2 && leaders.All(u => u.Route.Count >= 3 && u.Pins.Count == 2 &&
            u.Pins[0].Click == a && u.Pins[1].Click == b) && leaders[0].Route[0] != leaders[1].Route[0], "subgroup planning");
        Map.FrameRoute(false);
        RefreshMass();
        UpdateLayout();
        if (capture is not null) SaveView(this, capture + ".subroutes.png");
        SelectMassRoster(platoon);
        Check(Map.BranchRoutes.Count == 0 && Map.CommandRoute.Contains(battle.Units[roster.EntityIds(platoon).First()].Route[0]), "subroute inspection");
        SelectMassRoster(company);
        TrimRoute_Click(this, new());
        Check(leaders.All(u => u.Pins.Count == 1 && u.Pins[0].Click == a && u.Pins[0].Stop == u.Destination &&
            u.Route.Count == 1), "trim did not retain previous branch bends");
        battle.Run(9);
        RefreshMass();
        SaveMass();
        LoadMass();
        battle = massField!;
        Check(FreeMode && battle.Sites.Count == 2 && battle.Sites[0].HeldSeconds == 10 &&
            Map.CommandWaypoints.SequenceEqual(new[] { a }) && battle.Winner is null, "site save/read");
        ChooseSite(1, false);
        SiteRemove_Click(this, new());
        Check(battle.Sites.Count == 1 && Map.CommandWaypoints.Count == 1, "removing site deleted orders");
        ClearRoute_Click(this, new());
        Check(members.All(i => battle.Units[i].Route.Count == 0 && battle.Units[i].Pins.Count == 0 &&
            battle.Units[i].Destination == battle.Units[i].Position), "clear all failed");
        SelectMassRoster(platoon);
        IssueMassWaypoint(a);
        IssueMassWaypoint(b, true);
        TrimRoute_Click(this, new());
        Check(Desk.Pending.Count == 1 && Map.PendingWaypoints.SequenceEqual(new[] { a }), "queued trim");
        battle.Run(CampaignDispatch.Hop);
        RefreshMass();
        ClearRoute_Click(this, new());
        Check(Desk.Pending.Single().Kind == DispatchKind.ClearPath, "relay bypassed");
        battle.Run(CampaignDispatch.Hop);
        RefreshMass();
        Check(Map.CommandWaypoints.Count == 0 && Map.PendingWaypoints.Count == 0, "clear never arrived");
        var enemy = battle.Units[MassFieldSimulation.PerSide];
        enemy.ClearWaypoints();
        enemy.Position = enemy.Destination = new(center.X + .19, center.Y);
        enemy.Manual = true;
        battle.Run(6);
        Check(battle.Sites[0].Contested && battle.Sites[0].Control is null, "contested site");
        enemy.Position = enemy.Destination = new(95,120);
        battle.Run(100);
        Check(battle.Winner is null && battle.Sites[0].Control == battle.PlayerSide && battle.Sites[0].HeldSeconds >= 90,
            "free play ended on a timer");
        File.Delete(MassSavePath);
    }

    private void ShowFreeGuide()
    {
        bool resume = timer.IsEnabled;
        timer.Stop();
        RefreshMassClock();
        try { FreeGuide(this); }
        finally { if (resume && IsLoaded) ResumeMassTimer(); RefreshMassClock(); }
    }

    internal static void FreeGuide(Window owner)
    {
        var card = new StackPanel { Margin = new Thickness(24) };
        var guide = new Window
        {
            Title = "自由推演 · 操作指南", Owner = owner, Width = 526, SizeToContent = SizeToContent.Height,
            WindowStartupLocation = WindowStartupLocation.CenterOwner, ResizeMode = ResizeMode.NoResize,
            Background = Paint("#10202E"), Foreground = Paint("#E2EEF1"), FontFamily = owner.FontFamily, Content = new ScrollViewer { Content = card, MaxHeight = Math.Min(735, SystemParameters.WorkArea.Height - 60), VerticalScrollBarVisibility = ScrollBarVisibility.Auto }
        };
        card.Children.Add(new TextBlock { Text = "从地图出发", FontSize = 23, FontWeight = FontWeights.SemiBold });
        foreach (var (title, body) in new[]
        {
            ("01   看地图，自己定目标", "左拖平移，滚轮缩放。左键点地面读地形和高程。按 G 再左键标记据点。标记只用于记录控制情况，随时可移除。"),
            ("02   选部队，画路线", "右拖框选，Shift 右拖加选。右栏可筛选装甲、步兵等类别，点「全部」恢复。右键地面重设路线，Shift + 右键追加。也可开启连续追加，Esc 结束。"),
            ("03   查看下级如何走", "下达移动命令后按所属排自动分路，单个单位也会规划。选中下级查看分路。橙色虚线待传，青色实线执行中。点「全线」找回视野外的航点。"),
            ("04   修改命令", "Backspace 删除末点，Delete 清空路线。逐级指挥时待传航点可立即撤掉，已执行路线要等修改指令送达。"),
            ("05   自由推进", "空格暂停或继续，方向键 → 前进一秒。右键倍率按钮可选 1× 至 64×。据点半径 250 米，仅一方在场即控制。无人时恢复空置，无指定胜负和时限。"),
            ("06   接触与报告", "遇敌自动交战，保留移动路线。点地图上的报告标签查看时间与记录位置，×数字表示重叠数量。战况记录显示本次与累计敌军减员。")
        })
        {
            card.Children.Add(new TextBlock { Text = title, Foreground = Paint("#7EE1D3"), FontSize = 15,
                Margin = new Thickness(0,14,0,4), FontWeight = FontWeights.SemiBold });
            card.Children.Add(new TextBlock { Text = body, TextWrapping = TextWrapping.Wrap, FontSize = 13, LineHeight = 20 });
        }
        var close = new Button { Content = "知道了   Esc", IsCancel = true, Foreground = Paint("#10202E"),
            Background = Paint("#8BD7CC"), Padding = new Thickness(12,6,12,6), Margin = new Thickness(0,20,0,0) };
        card.Children.Add(close);
        guide.ShowDialog();
    }
}
