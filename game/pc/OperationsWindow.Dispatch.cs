using System.IO;
using System.Windows;
using System.Windows.Controls;

namespace SilentCorridor;

public partial class OperationsWindow
{
    private CampaignDispatch Desk => massField!.Dispatches!;
    private int lastJournalRevision = -1;
    private CampaignOrder? Outgoing => Desk.Pending.LastOrDefault(d => d.Author == massSeat && (Multi ? pickedRoots.Contains(d.Recipient) : d.Recipient == massSelection));
    private static Visibility ShowWhen(bool visible) => visible ? Visibility.Visible : Visibility.Collapsed;

    private void SendDispatch(DispatchKind kind, Km point = default, int target = -1)
    {
        Notice.Text = Desk.SendMany(Recipients, kind, point, target);
        ForecastResult.Visibility = Visibility.Collapsed;
        RefreshMass();
    }

    private void RefreshDispatchPanel()
    {
        var roster = massRoster!;
        var pending = Desk.Inbox;
        var sent = Outgoing;
        var lines = new List<string>();
        if (pending is not null)
        {
            int count = Desk.Pending.Count(d => d.Waiting && d.At == massSeat && d.Number == pending.Number);
            string recipient = count == 1 ? roster.ShortName(pending.Recipient) : $"{count:N0} 个单位";
            lines.Add($"待处理 · #{pending.Number} {pending.Caption} → {recipient}");
            if (CampaignDispatch.CanDelegate(pending))
                lines.Add($"航点 {pending.Point.X:F2}, {pending.Point.Y:F2} km");
        }
        else if (Desk.Enabled)
        {
            int count = Desk.Pending.Where(d => d.Author == massSeat).Select(d => d.Number).Distinct().Count();
            int delay = (Recipients.Min(roster.Depth) - roster.Depth(massSeat)) * CampaignDispatch.Hop;
            lines.Add((delay == 0 ? "本席直接执行" : $"至所选部队最快 {delay} 秒") +
                (count > 0 ? $" · 已发待办 {count}" : " · 回执逐级返回"));
        }
        else lines.Add("直接指挥 · 即时下达，共享态势");
        if (sent is not null)
        {
            int n = Desk.Pending.Count(d => d.Number == sent.Number);
            lines.Add($"#{sent.Number} {sent.Caption} · " + (n == 1 ? $"发往{roster.ShortName(sent.Recipient)}" : $"{n:N0} 份在途"));
        }
        if (Desk.Preferred >= 0) lines.Add($"空席移动任务交给{roster.ShortName(Desk.Preferred)}");
        DispatchStatus.Text = string.Join("\n", lines);
        DispatchStatus.ToolTip = Desk.Preferred >= 0 ? roster.Name(Desk.Preferred) : null;
        RequestMission.Visibility = ShowWhen(!FreeMode && Desk.Enabled && roster.Parent[massSeat] >= 0 && pending is null);
        RequestMission.Content = $"向上级申请任务 · {game.Scenario.Sectors[selected].Code}";
        RequestMission.IsEnabled = !Desk.Pending.Any(d => d.Recipient == massSeat);
        AcceptDispatch.Visibility = ShowWhen(pending is not null);
        AcceptDispatch.Content = pending?.Recipient == massSeat ? "本部执行" : "继续转发";
        DelegateDispatch.Visibility = ShowWhen(pending is not null && pending.Recipient == massSeat &&
            CampaignDispatch.CanDelegate(pending) && roster.FirstChild[massSeat] >= 0);
        DelegateDispatch.IsEnabled = !Multi && massSelection != massSeat;
        DelegateDispatch.ToolTip = Multi ? "请单选一个下属作为委派对象" : "空席会继续向此下属委派移动任务";
        CancelDispatch.Visibility = ShowWhen(pending is not null || sent is not null);
        CancelDispatch.Content = pending is null ? "撤回末令" : "退回";
        ForgetDelegate.Visibility = ShowWhen(Desk.Preferred >= 0);
        if (lastJournalRevision == Desk.Revision) return;
        lastJournalRevision = Desk.Revision;
        Reports.Children.Clear();
        foreach (var entry in Desk.Log.Reverse().Take(60))
        {
            var time = TimeSpan.FromHours(8).Add(TimeSpan.FromSeconds(entry.Second));
            Reports.Children.Add(new TextBlock
            {
                Text = $"{time:hh\\:mm\\:ss}  {entry.Text}", Foreground = Paint("#B6C8D1"),
                TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 2, 0, 2)
            });
        }
        if (pending is not null)
        {
            Notice.Text = "本席有来令，请在右栏处理";
            OrderScroll.ScrollToTop();
        }
    }

    private void RelayMode_Click(object sender, RoutedEventArgs e)
    {
        if (Desk.Pending.Count != 0)
        {
            RelayMode.IsChecked = Desk.Enabled;
            Notice.Text = "尚有在途命令，请先处理或撤回";
            return;
        }
        Desk.Enabled = RelayMode.IsChecked == true;
        Map.ResetMassSymbols();
        ForecastResult.Visibility = Visibility.Collapsed;
        Notice.Text = Desk.Enabled ? "逐级指挥 · 黄色时钟表示上次送达的位置" : "直接指挥 · 共享本方报告";
        RefreshMass();
    }

    private void RequestMission_Click(object sender, RoutedEventArgs e)
    {
        Notice.Text = Desk.RequestAssignment(selected);
        ForecastResult.Visibility = Visibility.Collapsed;
        RefreshDispatchPanel();
    }

    private void Review_Click(object sender, RoutedEventArgs e)
    {
        bool resume = timer.IsEnabled;
        timer.Stop();
        RefreshMassClock();
        Desk.Capture(massLocations!);
        var frames = Desk.History.ToArray();
        var panel = new DockPanel { Margin = new Thickness(14) };
        var review = new Window
        {
            Owner = this, Title = $"本席回看 · {massRoster!.Name(massSeat)}", Width = 960, Height = 650,
            MinWidth = 670, MinHeight = 430, WindowStartupLocation = WindowStartupLocation.CenterOwner,
            Background = Paint("#13202B"), Foreground = Paint("#DBEBF0"), FontFamily = FontFamily, Content = panel
        };
        var header = new TextBlock { FontSize = 16, Foreground = Paint("#F0CF9F"), TextWrapping = TextWrapping.Wrap };
        var slider = new Slider { Minimum = 0, Maximum = frames.Length - 1, Value = frames.Length - 1,
            TickFrequency = 1, IsSnapToTickEnabled = true, IsMoveToPointEnabled = true, Margin = new Thickness(0,12,0,8) };
        var notes = new TextBlock { TextWrapping = TextWrapping.Wrap, LineHeight = 22 };
        var map = new TheaterMap { DirectOrders = true, MassLayers = true, MassFriendlySide = MassFriendly,
            ClipToBounds = true, ShowEnemyCoverage = false, IsHitTestVisible = false };
        var footer = new DockPanel { Margin = new Thickness(0,8,0,0) };
        var close = new Button { Content = "返回当前时刻", IsCancel = true, Style = (Style)FindResource("AccentButton") };
        DockPanel.SetDock(close, Dock.Right);
        footer.Children.Add(close);
        footer.Children.Add(new TextBlock { Text = "拖动滑块回看本席记录 · 黄色时钟为当时已收到的报告", VerticalAlignment = VerticalAlignment.Center });
        Add(header, Dock.Top);
        Add(slider, Dock.Top);
        Add(footer, Dock.Bottom);
        Add(new ScrollViewer { Content = notes, Height = 94, VerticalScrollBarVisibility = ScrollBarVisibility.Auto }, Dock.Bottom);
        panel.Children.Add(map);
        slider.ValueChanged += (_, _) => Draw();
        review.Loaded += (_, _) => Draw();
        try { review.ShowDialog(); }
        finally
        {
            if (resume && IsLoaded) ResumeMassTimer();
            RefreshMassClock();
        }

        void Add(UIElement element, Dock dock)
        {
            DockPanel.SetDock(element, dock);
            panel.Children.Add(element);
        }

        void Draw()
        {
            int step = (int)slider.Value;
            var frame = frames[step];
            string areas = FreeMode ? "" : string.Join("    ", frame.Areas.Select((text, i) => $"{game.Scenario.Sectors[i].Code} {text}"));
            header.Text = $"{Time(frame.Second)}    {step + 1} / {frames.Length}    本席 {frame.Count:N0} 单元    {areas}";
            notes.Text = string.Join("\n", Desk.Log.Where(m => m.Second <= frame.Second).Reverse().Take(30)
                .Select(m => $"{Time(m.Second)}    {m.Text}"));
            if (notes.Text.Length == 0) notes.Text = "此时本席尚无通信记录";
            map.FreeMap = FreeMode;
            map.Objectives = FreeMode ? [] : massField!.Objectives.Select((o, i) => new MapObjective(game.Scenario.Sectors[i].Code,
                o.Name, o.Position, o.Outline, frame.Areas[i], MapAllegiance.Contested)).ToArray();
            map.FrameObjectives(false);
            if (frame.Position is Km at && (!Terrain.Detailed(at) || !new Rect(map.RenderSize).Contains(map.ViewportPoint(at))))
                map.FrameMapCoordinate(at, 4);
            map.MassSelection = frame.Position;
            map.MassSelectionName = massRoster.ShortName(massSeat);
            var enemy = MassFriendly == MapAllegiance.Nato ? MapAllegiance.WarsawPact : MapAllegiance.Nato;
            var markers = frame.Contacts.Select(c => new MapFormation(null, $"报告 · {frame.Second - c.Second} 秒前",
                map.FieldGrade, c.Position, 0, enemy, UnitSymbol.Infantry, LastKnown: true)).ToList();
            if (frame.Position is { } location) markers.Add(new(1, map.MassSelectionName, map.FieldGrade,
                location, 0, MassFriendly, UnitSymbol.Headquarters));
            map.SetMassSymbols(markers, []);
            map.InvalidateVisual();
        }
        static string Time(int second) => (TimeSpan.FromHours(8) + TimeSpan.FromSeconds(second)).ToString(@"hh\:mm\:ss");
    }

    private void AcceptDispatch_Click(object sender, RoutedEventArgs e)
    {
        Desk.Accept();
        Notice.Text = "来令已处理";
        RefreshMass();
    }

    private void DelegateDispatch_Click(object sender, RoutedEventArgs e)
    {
        Desk.Accept(massSelection);
        Notice.Text = "委派已记录，空席将沿用";
        RefreshMass();
    }

    private void CancelDispatch_Click(object sender, RoutedEventArgs e)
    {
        if (Desk.Inbox is { } pending) Desk.Cancel(pending, "收件席退回");
        else if (Outgoing is { } sent) Desk.Recall(sent.Number);
        Notice.Text = "待办已更新";
        RefreshMass();
    }

    private void ForgetDelegate_Click(object sender, RoutedEventArgs e)
    {
        Desk.Forget();
        RefreshDispatchPanel();
    }

    private void VerifyDispatches(OperationScenario scenario, MassRoster roster, int entity)
    {
        static void Check(bool value, string issue)
        {
            if (!value) throw new InvalidOperationException("Dispatch: " + issue);
        }
        var sim = new MassFieldSimulation(scenario);
        OpenMassWith(new Operations(scenario), roster, sim);
        int single = roster.RosterByEntity[entity], squad = roster.Parent[single], platoon = roster.Parent[squad];
        var point = new Km(56, 96);
        TakeMassSeat(platoon);
        SelectMassRoster(single);
        IssueMassWaypoint(point);
        Check(Desk.Pending.Count == 1 && !sim.Units[entity].Manual, "A remote order executed on send.");
        TakeMassSeat(squad);
        AdvanceMass();
        Check(Desk.Inbox is null, "An order arrived before the hop delay.");
        AdvanceMass();
        Check(Desk.Inbox is not null && AcceptDispatch.IsVisible, "The intermediate seat did not receive its order.");
        SaveMass();
        LoadMass();
        sim = massField!;
        Check(Desk.Enabled && Desk.Inbox?.Recipient == single && massSeat == squad, "Inbox lost on reload.");
        string forecast = ForecastCampaign(CaptureMassSave(), roster);
        Check(forecast.Contains("08:00:32") && !sim.Units[entity].Manual && Desk.Inbox is not null &&
            sim.Ticks == 2, "Forecast affected the live campaign.");
        AcceptDispatch_Click(this, new());
        TakeMassSeat(platoon);
        AdvanceMass();
        Check(!sim.Units[entity].Manual, "Early delivery after a manual relay.");
        AdvanceMass();
        Check(sim.Units[entity].Manual && !Desk.Log.Any(m => m.Text.Contains("回执")), "Relay failed or leaked a receipt.");
        sim.Run(4);
        Check(Desk.Log.Any(m => m.Text.Contains("回执")), "Receipt never reached the sender.");
        SelectMassRoster(squad);
        IssueMassWaypoint(new(62, 73));
        TakeMassSeat(squad);
        sim.Run(2);
        SelectMassRoster(single);
        DelegateDispatch_Click(this, new());
        sim.Run(2);
        Check(Desk.Preferred == single && sim.Units[entity].Destination == new Km(62, 73), "Delegation failed.");
        TakeMassSeat(platoon);
        SelectMassRoster(squad);
        IssueMassWaypoint(new(64, 73));
        IssueMassWaypoint(new(65, 75), append: true);
        SaveMass();
        LoadMass();
        sim = massField!;
        sim.Run(4);
        Check(sim.Units[entity].Destination == new Km(65, 75) && sim.Units[entity].Route.Count > 0 &&
            roster.EntityIds(squad).Where(id => id != entity).All(id => !sim.Units[id].Manual),
            "Vacant seat forgot the delegation or reordered waypoints.");
        SelectMassRoster(single);
        MassHold();
        TakeMassSeat(squad);
        sim.Run(2);
        Check(Desk.Inbox is not null, "No pending order on a staffed intermediate seat.");
        TakeMassSeat(platoon);
        sim.Run(3);
        Check(sim.Units[entity].Order == MassOrder.Defend && Desk.Pending.Count == 0, "Vacant seat left an order stuck.");
        SelectMassRoster(single);
        IssueMassWaypoint(new(60, 68));
        CancelDispatch_Click(this, new());
        sim.Run(5);
        Check(sim.Units[entity].Order == MassOrder.Defend, "Withdrawn order executed.");
        int slot = entity / MassFieldSimulation.BattalionSize;
        int remote = MassFieldSimulation.BattalionsPerSide * 2 - 1;
        Desk.Publish(remote, slot, new(point, sim.Ticks));
        Check(Desk.Known(remote, out bool live)?.Position == point && live, "Local bulletin missing.");
        TakeMassSeat(roster.ArmyGroups[0]);
        Check(Desk.Known(remote, out _) is null, "A higher seat saw an undelivered bulletin.");
        sim.Run(roster.Depth(roster.BattalionId(slot)) * CampaignDispatch.Hop);
        Check(Desk.Known(remote, out live)?.Position == point && !live, "A stale report used a live position.");
        TakeMassSeat(single);
        RequestMission_Click(this, new());
        SaveMass();
        LoadMass();
        sim = massField!;
        sim.Run(4);
        Check(Desk.Inbox?.Recipient == single && Desk.History.Any(), "Fixed seat task or review missing.");
        CancelDispatch_Click(this, new());
        Check(Desk.Inbox is null, "Return failed.");
        Dispatcher.InvokeAsync(() =>
        {
            foreach (Window child in OwnedWindows.Cast<Window>().ToArray())
                if (child.Title.StartsWith("本席回看")) child.Close();
        }, System.Windows.Threading.DispatcherPriority.ApplicationIdle);
        Review_Click(this, new());
        Check(sim.Ticks == massField!.Ticks && massSeat == single, "Review changed the active seat.");
        File.Delete(MassSavePath);
    }

    private async void Forecast_Click(object sender, RoutedEventArgs e)
    {
        if (massFileBusy) return;
        bool resume = timer.IsEnabled;
        timer.Stop();
        massFileBusy = true;
        IsEnabled = false;
        Notice.Text = "正在副本中预演 30 秒…";
        var state = CaptureMassSave();
        var roster = massRoster!;
        try
        {
            string result = await Task.Run(() => ForecastCampaign(state, roster));
            ForecastResult.Text = result;
            ForecastResult.Visibility = Visibility.Visible;
            Notice.Text = "预演结束 · 原局时钟和命令未变";
        }
        catch (Exception error)
        {
            Notice.Text = $"预演失败 · {error.Message}";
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

    private static string ForecastCampaign(MassSaveState state, MassRoster roster)
    {
        // The forecast owns all mutable orders, troops, reports and simulation time.
        using var buffer = new MemoryStream(16 * 1024 * 1024);
        using (var output = new BinaryWriter(buffer, System.Text.Encoding.UTF8, true))
        {
            state.Battle.Save(output);
            state.Battle.Dispatches!.Save(output);
            state.Battle.SaveSites(output);
        }
        buffer.Position = 0;
        using var input = new BinaryReader(buffer);
        var copy = new MassFieldSimulation(state.Scenario) { PlayerSide = state.Side };
        copy.Load(input);
        var desk = copy.Connect(roster, -1, initialReport: false);
        desk.Load(input);
        copy.LoadSites(input);
        copy.Run(30);
        int moving = 0, active = 0;
        foreach (int id in (state.Group ?? [state.Selection]).SelectMany(roster.EntityIds))
        {
            var unit = copy.Units[id];
            if (unit.Strength <= 0) continue;
            active += unit.Personnel;
            if (unit.Position != unit.Destination || unit.Route.Count > 0) moving++;
        }
        var end = TimeSpan.FromHours(8) + TimeSpan.FromSeconds(copy.Ticks);
        string areas = copy.FreePlay ? $"已标记 {copy.Sites.Count} 处 · 我方控制 {copy.Sites.Count(p => p.Control == state.Side)} 处" :
            string.Join("  ", copy.Objectives.Select((area, i) =>
            $"{state.Scenario.Sectors[i].Code} " + (area.Contested ? "争夺" :
                area.Control == state.Side ? $"我方 {area.HeldSeconds}s" : area.Control is null ? "空置" : "对方")));
        string label = state.Group is { } group ? $"{group.Length} 个单位" : roster.ShortName(state.Selection);
        return $"代理预演至 {end:hh\\:mm\\:ss} · {label}\n" +
            $"在队 {active:N0} 人 · {moving:N0} 单元行进\n{areas}";
    }
}
