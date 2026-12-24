using System.IO;
using System.Diagnostics;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Threading;

namespace SilentCorridor;

public partial class MainWindow : Window
{
    private Campaign campaign = Campaign.Create(0);
    private List<Campaign> history = [];
    private readonly DispatcherTimer timer = new() { Interval = TimeSpan.FromMilliseconds(1250) };
    private readonly Km?[] waypoints = new Km?[2];
    private readonly int?[] draftDivisions = new int?[2];
    private readonly string savePath;
    private readonly string? legacySavePath;
    private readonly Brush accent = Brush("#F0C081");
    private readonly Brush muted = Brush("#93ACAD");
    private readonly Brush outline = Brush("#385052");
    private Campaign? forecast;
    private int? review;
    private int selected;
    private int? mapUnit;
    private Km? fieldDraft;
    private bool updating;
    private bool fast;
    private bool plotting;
    private GuideStep guide = new("", "", "");
    private string feedback = "";
    private bool Reviewing => forecast is not null || review.HasValue;

    public MainWindow() : this(null)
    {
    }

    internal MainWindow(string? verificationSavePath)
    {
        string playerDirectory = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "SilentCorridor");
        savePath = verificationSavePath ?? Path.Combine(playerDirectory, "存档", "当前进度.json");
        legacySavePath = verificationSavePath is null ? Path.Combine(playerDirectory, "campaign-v04.json") : null;
        InitializeComponent();
        Map.SelectSite += SelectSite;
        Map.SelectUnit += unit =>
        {
            mapUnit = unit == campaign.Seat ? null : unit;
            Refresh();
        };
        Map.ScaleBandChanged += UpdateMapControls;
        Map.Inspect += at =>
        {
            Coordinates.Text = Terrain.Detailed(at)
                ? $"X {at.X:F2}  /  Y {at.Y:F2} km     高程 {Terrain.Elevation(at)} m     坡度 {Terrain.Slope(at):F1}°"
                : $"{TheaterMap.GeoLabel(at)}   ·   低精度区域";
        };
        Map.Plot += at =>
        {
            plotting = false;
            if (Campaign.Seats[campaign.Seat].Field && campaign.CanMoveField)
            {
                fieldDraft = at;
                feedback = Terrain.Detailed(at) ? "已标记演习区内的位置。"
                    : "已标记低精度区域的位置，部队可继续行进。";
                Refresh();
                return;
            }
            if (!campaign.CanDispatch(selected))
            {
                feedback = Campaign.Seats[campaign.Seat].Field ? "现场作业期间需留在中继站。"
                    : "军席可为尚未派单的站点设经由点。接管组员可直接标记移动目的地。";
                Refresh();
                return;
            }
            waypoints[selected] = at;
            feedback = $"经由点已设在 {at.X:F1}, {at.Y:F1} km。按 Esc 清除。";
            Refresh();
        };
        Map.OpenTheater += () => Theater_Click(this, new());
        timer.Tick += (_, _) => Advance();
        PreviewKeyDown += OnKey;
        Reset(0);
    }

    private static SolidColorBrush Brush(string color) => new((Color)ColorConverter.ConvertFromString(color));

    private void Reset(int scenario)
    {
        timer.Stop();
        campaign = Campaign.Create(scenario);
        history = [campaign.Copy()];
        Array.Clear(waypoints);
        Array.Clear(draftDivisions);
        review = null;
        forecast = null;
        selected = 0;
        mapUnit = null;
        fieldDraft = null;
        plotting = false;
        ManualPanel.IsExpanded = false;
        Coordinates.Text = "200 × 200 公里 · 20 米高程采样";
        feedback = "";
        Refresh();
        Map.Frame(false);
    }

    private void Record()
    {
        var snapshot = campaign.Copy();
        if (history[^1].Minute == snapshot.Minute) history[^1] = snapshot;
        else history.Add(snapshot);
    }

    private void Refresh()
    {
        if (Map is null || history.Count == 0) return;
        var state = forecast ?? (review is int index ? history[index] : campaign);
        int seat = state.Seat;
        updating = true;
        SeatSelect.Content = $"{(Reviewing ? "记录席位" : "切换席位")}  {Campaign.Seats[seat].Name} · {Campaign.Seats[seat].Grade}席  ▾";
        SeatSelect.IsEnabled = !Reviewing;
        SeatSelect.ToolTip = Campaign.SeatPath(seat);
        TakeMapUnit.Visibility = !Reviewing && mapUnit.HasValue ? Visibility.Visible : Visibility.Collapsed;
        if (mapUnit is int unit) TakeMapUnit.Content = $"接管  {Campaign.Seats[unit].Name}";
        ExerciseTitle.Text = $"演习 {state.Definition.Code}  ·  {state.Definition.Name}";
        Clock.Text = Campaign.Time(state.Minute);
        MapMode.Text = forecast is not null ? "预演 / 脚本接管所有席位" : review.HasValue ? "复盘  /  已结算记录" :
            campaign.Finished ? (campaign.Won ? "演习完成" : "演习结束") : timer.IsEnabled ? "演习进行中" : "演习已暂停";
        Map.State = state;
        Map.Selected = selected;
        Map.Waypoint = state.Seat == 0 ? waypoints[selected] : state.Seat == campaign.Seat ? fieldDraft : null;
        Map.UnitDestination = state.FieldDestination(state.Seat);
        Map.IsReview = Reviewing;
        Map.SelectPosition = plotting;
        Map.Cursor = plotting ? Cursors.Cross : Cursors.Arrow;
        Map.InvalidateVisual();
        UpdateMapControls();
        Brief.Text = state.Definition.Brief;
        Timeline.Maximum = Math.Max(1, history.Count - 1);
        Timeline.Value = review ?? history.Count - 1;
        Timeline.IsEnabled = history.Count > 1;
        TimelineLabel.Text = forecast is not null ? $"预演  {Campaign.Time(campaign.Minute)} → {Campaign.Time(state.Minute)}"
            : review.HasValue ? $"复盘  {Campaign.Time(state.Minute)}" : $"演习时间线  ·  {Campaign.Time(campaign.Minute)}";
        TimelineRange.Text = $"08:00 开始   /   {Campaign.Time(state.Definition.Deadline)} 截止";
        Step.IsEnabled = Play.IsEnabled = Preview.IsEnabled = !Reviewing && !campaign.Finished;
        Live.IsEnabled = Reviewing;
        Play.Content = timer.IsEnabled ? "暂停" : "自动推进";
        SeatDescription.Text = state.Seat == 0 ? "军席负责派单和调拨备件。" :
            Campaign.Seats[state.Seat].Field ? "组员负责移动、核验和维修。" :
            $"收令后安排下属执行。本站报告每级延迟 {state.Definition.ReportLag} 分钟。";
        UpdateActions(state);
        UpdateGuide(state);
        ShowReports(state);
        Feedback.Text = feedback;
        updating = false;
    }

    private void UpdateGuide(Campaign state)
    {
        guide = PlayerGuide.Next(state, selected, timer.IsEnabled, Reviewing, forecast is not null, plotting, fieldDraft.HasValue);
        GuideTitle.Text = guide.Title;
        GuideDetail.Text = guide.Detail;
        GuideActionButton.Content = guide.Button;
        GuideActionButton.Visibility = guide.Action.HasValue ? Visibility.Visible : Visibility.Collapsed;
        PlotButton.Visibility = !Reviewing && (campaign.CanDispatch(selected) || campaign.CanMoveField || plotting)
            ? Visibility.Visible : Visibility.Collapsed;
        PlotButton.Content = plotting ? "取消选点" : campaign.Seat == 0 ? "地图选经由点"
            : campaign.Stations.Any(station => station.Team == campaign.Seat && station.Stage == 1)
                ? "地图改经由点" : "选移动位置";
        ManualPanel.Visibility = !Reviewing && !state.Finished ? Visibility.Visible : Visibility.Collapsed;
    }

    private void Guide_Click(object sender, RoutedEventArgs e)
    {
        var step = guide;
        if (step.Site >= 0 && selected != step.Site) SelectSite(step.Site);
        switch (step.Action)
        {
            case GuideAction.Dispatch:
            case GuideAction.Duty:
                ActionOne_Click(sender, e);
                break;
            case GuideAction.Supply:
            case GuideAction.Request:
                ActionTwo_Click(sender, e);
                break;
            case GuideAction.Run:
            case GuideAction.Pause:
                Play_Click(sender, e);
                break;
            case GuideAction.Step:
                Step_Click(sender, e);
                break;
            case GuideAction.Move:
                MoveUnit_Click(sender, e);
                break;
            case GuideAction.Return:
                Live_Click(sender, e);
                break;
        }
    }

    private void Plot_Click(object sender, RoutedEventArgs e)
    {
        if (Reviewing || (!plotting && !campaign.CanDispatch(selected) && !campaign.CanMoveField)) return;
        timer.Stop();
        plotting = !plotting;
        feedback = "";
        Refresh();
    }

    private void UpdateMapControls()
    {
        if (MapTitle is null || TheaterButton is null) return;
        MapTitle.Text = Map.Global ? "世界态势  /  连续地图" : "静默走廊  /  连续地图";
        TheaterButton.BorderBrush = Map.Global ? outline : accent;
        WorldButton.BorderBrush = Map.Global ? accent : outline;
        GridButton.BorderBrush = Map.GridVisible ? accent : outline;
    }

    private void UpdateActions(Campaign state)
    {
        for (int site = 0; site < 2; site++)
        {
            var button = site == 0 ? NorthSite : SouthSite;
            int stage = state.KnownStage(state.Seat, site);
            string status = StationStatus(state, site, stage);
            button.Content = $"{Campaign.Sites[site].Code}   {Campaign.Sites[site].Name}     {status}";
            button.BorderBrush = selected == site ? accent : outline;
            button.Foreground = stage == 5 ? Brush("#A8DEB0") : Brush("#EDF3EF");
        }

        bool enabled = !Reviewing && !state.Finished && state.InScope(state.Seat, selected);
        int statusCode = state.KnownStage(state.Seat, selected);
        string situation = $"{Campaign.Sites[selected].Name}  ·  {StationStatus(state, selected, statusCode)}";
        ActionOne.IsEnabled = ActionTwo.IsEnabled = false;
        DispatchDivision.Visibility = Visibility.Collapsed;
        MoveUnit.Visibility = Visibility.Collapsed;
        if (state.Seat == 0)
        {
            ActionOne.Content = "下达恢复任务";
            ActionTwo.Content = "调拨 1 件备件";
            ActionOne.IsEnabled = enabled && state.CanDispatch(selected);
            ActionTwo.IsEnabled = enabled && state.CanSupply(selected);
            if (ActionOne.IsEnabled)
            {
                DispatchDivision.Visibility = Visibility.Visible;
                DispatchDivision.Content = $"受令单位  {Campaign.Seats[DraftDivision()].Name}  ▾";
            }
            situation += $"   /   库存 {state.Reserve} 件";
            if (state.SuppliesEnRoute(selected)) situation += " · 备件在途";
        }
        else
        {
            bool field = Campaign.Seats[state.Seat].Field;
            var order = state.Inbox(selected);
            if (field)
            {
                ActionOne.Content = order is not null ? "接单出发" : statusCode == 2 ? "现场核验" : "更换模块";
                ActionTwo.Content = "请求备件";
                ActionOne.IsEnabled = enabled && (order is not null || state.CanWork(selected));
                ActionTwo.IsEnabled = enabled && state.CanRequestField(selected);
                var team = state.FieldTeam(state.Seat);
                string area = Terrain.Detailed(team.Position) ? "演习区" : "低精度区域";
                situation += $"   /   随身备件 {team.Stock} 件\n{area} · X {team.Position.X:F1} / Y {team.Position.Y:F1} km";
                if (order is not null) situation += " · 待接单";
                else if (statusCode == 0) situation += " · 等待上级派单";
                MoveUnit.Visibility = Visibility.Visible;
                MoveUnit.IsEnabled = !Reviewing && state.CanMoveField && fieldDraft.HasValue;
                MoveUnit.Content = state.Stations.Any(station => station.Team == state.Seat && station.Stage == 1)
                    ? "将标记设为经由点" : "移动到标记点";
            }
            else
            {
                var choices = state.DelegationChoices(selected, state.Seat);
                ActionOne.Content = "转发任务";
                ActionTwo.Content = choices.Length > 1 ? "选择下属…" : "等待下级回报";
                ActionOne.IsEnabled = enabled && order is not null;
                ActionTwo.IsEnabled = ActionOne.IsEnabled && choices.Length > 1;
                if (order is not null) situation += "   /   待转令";
            }
        }
        Situation.Text = situation;
    }

    private void MoveUnit_Click(object sender, RoutedEventArgs e)
    {
        if (Reviewing || !campaign.CanMoveField || fieldDraft is not Km at) return;
        campaign.MoveField(at);
        fieldDraft = null;
        feedback = "位置指令已生效，推进时间开始移动。";
        Record();
        Refresh();
    }

    private int DraftDivision() => draftDivisions[selected] ?? Campaign.Children[0].First(division =>
        Campaign.IsWithin(division, campaign.Preferences.GetValueOrDefault(selected, Campaign.BranchTeams(selected)[0])));

    private void DispatchDivision_Click(object sender, RoutedEventArgs e)
    {
        int site = selected;
        var menu = new ContextMenu { PlacementTarget = DispatchDivision };
        foreach (int division in Campaign.Children[0])
        {
            var option = new MenuItem { Header = Campaign.Seats[division].Name };
            option.Click += (_, _) =>
            {
                draftDivisions[site] = division;
                Refresh();
            };
            menu.Items.Add(option);
        }
        menu.IsOpen = true;
    }

    private static string StationStatus(Campaign state, int site, int known)
    {
        if (state.Finished && state.Won) return "联络稳定";
        if (!state.InScope(state.Seat, site)) return "席位范围外";
        if (known > 0) return Campaign.StageName(known);
        if (state.Seat == 0) return state.CanDispatch(site) ? "待派单" : "已派单 · 等待回报";
        return Campaign.StageName(known);
    }

    private void ShowReports(Campaign state)
    {
        Reports.Children.Clear();
        foreach (var message in state.Reports(state.Seat).OrderByDescending(item => item.Due)
            .ThenByDescending(item => item.Happened).Take(5))
        {
            var row = new Grid { Margin = new Thickness(0, 5, 0, 4) };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(52) });
            row.ColumnDefinitions.Add(new ColumnDefinition());
            row.Children.Add(new TextBlock { Text = Campaign.Time(message.Due), FontFamily = new FontFamily("Consolas"),
                FontSize = 12, Foreground = muted, Margin = new Thickness(0, 2, 5, 0) });
            var body = new TextBlock { Text = message.Text, TextWrapping = TextWrapping.Wrap, FontSize = 12,
                ToolTip = $"现场时刻 {Campaign.Time(message.Happened)} · 送达 {Campaign.Time(message.Due)}" };
            Grid.SetColumn(body, 1);
            row.Children.Add(body);
            Reports.Children.Add(row);
        }
    }

    private void SelectSite(int site)
    {
        if (selected != site) plotting = false;
        selected = site;
        Refresh();
    }

    private void North_Click(object sender, RoutedEventArgs e) => SelectSite(0);
    private void South_Click(object sender, RoutedEventArgs e) => SelectSite(1);
    private void ChangeSeat(int unit)
    {
        if (Reviewing || unit == campaign.Seat) return;
        campaign.Seat = unit;
        var seat = Campaign.Seats[campaign.Seat];
        mapUnit = null;
        fieldDraft = null;
        plotting = false;
        if (seat.Branch >= 0) selected = seat.Branch;
        timer.Stop();
        feedback = $"已接管{seat.Name}，时间暂停。";
        Record();
        Refresh();
        Map.Frame(true);
    }

    private void TakeMapUnit_Click(object sender, RoutedEventArgs e)
    {
        if (mapUnit is int unit) ChangeSeat(unit);
    }

    private void Seat_Click(object sender, RoutedEventArgs e)
    {
        if (Reviewing) return;
        timer.Stop();
        Refresh();
        var chooser = new Window
        {
            Owner = this, Title = "接管席位", Width = 540, Height = 620,
            MinWidth = 400, MinHeight = 390, WindowStartupLocation = WindowStartupLocation.CenterOwner,
            Background = Brush("#18262E"), Foreground = Brush("#EDF3EF"), FontFamily = FontFamily
        };
        var layout = new DockPanel { Margin = new Thickness(15) };
        var choices = new TreeView
        {
            Background = Brush("#233740"), Foreground = Brush("#EDF3EF"), BorderBrush = outline,
            FontSize = 14, Padding = new Thickness(4)
        };
        var take = new Button { Content = "接管所选席位", Style = (Style)FindResource("Primary"),
            IsEnabled = false, Margin = new Thickness(0, 9, 0, 0), IsDefault = true };
        var note = new TextBlock { Text = $"{Campaign.Seats.Length} 个可接管席位  ·  {Campaign.RosterCaption}",
            Foreground = muted, Margin = new Thickness(0, 0, 0, 10), TextWrapping = TextWrapping.Wrap };
        DockPanel.SetDock(note, Dock.Top);
        DockPanel.SetDock(take, Dock.Bottom);
        layout.Children.Add(note);
        layout.Children.Add(take);
        layout.Children.Add(choices);
        TreeViewItem? current = null;
        choices.Items.Add(UnitNode(0));
        chooser.Content = layout;
        take.Click += (_, _) => Take();
        choices.SelectedItemChanged += (_, _) => take.IsEnabled = choices.SelectedItem is TreeViewItem;
        choices.PreviewKeyDown += (_, args) =>
        {
            if (args.Key != Key.Enter) return;
            Take();
            args.Handled = true;
        };
        chooser.Loaded += (_, _) => { if (current is not null) current.IsSelected = true; };
        chooser.ShowDialog();

        void Take()
        {
            if (choices.SelectedItem is not TreeViewItem { Tag: int id }) return;
            chooser.DialogResult = true;
            ChangeSeat(id);
        }

        TreeViewItem UnitNode(int id)
        {
            var seat = Campaign.Seats[id];
            var child = new TreeViewItem
            {
                Header = $"{seat.Grade}   {seat.Name}    ·    {seat.Code}",
                Tag = id, Foreground = Brush("#EDF3EF"),
                IsExpanded = Campaign.IsWithin(id, campaign.Seat) || seat.Grade == "师"
            };
            if (id == campaign.Seat) current = child;
            foreach (int subordinate in Campaign.Children[id]) child.Items.Add(UnitNode(subordinate));
            return child;
        }
    }

    private void Theater_Click(object sender, RoutedEventArgs e)
    {
        Map.Frame(false);
        Coordinates.Text = "200 × 200 公里 · 20 米高程采样";
    }
    private void World_Click(object sender, RoutedEventArgs e)
    {
        Map.ShowWorld();
        Coordinates.Text = "滚轮连续缩放 · 在中欧标记处可快速聚焦战区";
    }
    private void Fit_Click(object sender, RoutedEventArgs e)
    {
        Map.Frame(true);
    }
    private void Grid_Click(object sender, RoutedEventArgs e)
    {
        Map.GridVisible = !Map.GridVisible;
        Refresh();
    }
    private void Plus_Click(object sender, RoutedEventArgs e) => Map.Magnify(1.26);
    private void Minus_Click(object sender, RoutedEventArgs e) => Map.Magnify(1 / 1.26);

    private void ActionOne_Click(object sender, RoutedEventArgs e)
    {
        if (Reviewing || !ActionOne.IsEnabled) return;
        if (campaign.Seat == 0)
        {
            campaign.Start(selected, waypoints[selected], viaDivision: draftDivisions[selected]);
            waypoints[selected] = null;
            feedback = "恢复任务已发出，下一个时间步送达。";
        }
        else if (campaign.Inbox(selected) is Dispatch order)
        {
            int recipient = Campaign.Seats[campaign.Seat].Field ? -1 : campaign.NextRecipient(order);
            campaign.Forward(order);
            feedback = recipient < 0 ? "任务已接受，推进时间后开始行进。"
                : $"已转发给{Campaign.Seats[recipient].Name}，预计 5 分钟后送达。";
        }
        else if (campaign.CanWork(selected))
        {
            campaign.Work(selected);
            feedback = "已记录现场操作，并沿指挥链发出报告。";
        }
        Record();
        Refresh();
    }

    private void ActionTwo_Click(object sender, RoutedEventArgs e)
    {
        if (Reviewing || !ActionTwo.IsEnabled) return;
        if (campaign.Seat == 0)
        {
            campaign.Supply(selected);
            feedback = "备件已出库，预计 15 分钟送达。";
        }
        else if (campaign.Inbox(selected) is Dispatch order && !Campaign.Seats[campaign.Seat].Field)
        {
            var menu = new ContextMenu();
            foreach (int subordinate in campaign.DelegationChoices(selected, campaign.Seat))
            {
                var item = new MenuItem { Header = Campaign.Seats[subordinate].Name };
                item.Click += (_, _) =>
                {
                    if (Reviewing || campaign.Inbox(order.Site) != order) return;
                    campaign.Forward(order, subordinate);
                    feedback = $"已转交{Campaign.Seats[subordinate].Name}，脚本会沿用此选择。";
                    Record();
                    Refresh();
                };
                menu.Items.Add(item);
            }
            menu.PlacementTarget = ActionTwo;
            menu.IsOpen = true;
            return;
        }
        else
        {
            campaign.Request(selected);
            feedback = "已登记申请。";
        }
        Record();
        Refresh();
    }

    private void Advance()
    {
        if (Reviewing || campaign.Finished) return;
        plotting = false;
        campaign.Tick();
        Record();
        int branch = Campaign.Seats[campaign.Seat].Branch;
        if (branch >= 0 && (campaign.Inbox(branch) is not null || campaign.CanWork(branch)))
        {
            timer.Stop();
            selected = branch;
            feedback = "本席有待处理事项。";
        }
        if (branch < 0)
        {
            int waiting = Enumerable.Range(0, Campaign.Sites.Length).FirstOrDefault(site => campaign.Inbox(site) is not null, -1);
            if (waiting >= 0)
            {
                timer.Stop();
                selected = waiting;
                feedback = "本席有待转发的任务。";
            }
        }
        if (campaign.Finished)
        {
            timer.Stop();
            feedback = campaign.Won ? $"演习完成 · 用时 {campaign.Minute} 分钟" : "演习未达成，可回看各时刻记录。";
        }
        Refresh();
    }

    private void Step_Click(object sender, RoutedEventArgs e)
    {
        timer.Stop();
        Advance();
    }
    private void Play_Click(object sender, RoutedEventArgs e)
    {
        if (campaign.Finished || Reviewing) return;
        if (timer.IsEnabled) timer.Stop();
        else
        {
            if (campaign.Seat == 0 && campaign.Minute == 0 && campaign.Dispatches.Count == 0)
            {
                feedback = "先选一座中继站并点击「下达恢复任务」，再开始计时。";
                Refresh();
                return;
            }
            plotting = false;
            timer.Start();
            feedback = "时间推进中。收到需要本席处理的任务时会暂停。";
        }
        Refresh();
    }
    private void Speed_Click(object sender, RoutedEventArgs e)
    {
        fast = !fast;
        timer.Interval = TimeSpan.FromMilliseconds(fast ? 420 : 1250);
        Speed.Content = fast ? "3×" : "1×";
    }
    private void Preview_Click(object sender, RoutedEventArgs e)
    {
        timer.Stop();
        plotting = false;
        forecast = campaign.Forecast(30);
        feedback = "预演中的操作由脚本代行。";
        Refresh();
    }
    private void Live_Click(object sender, RoutedEventArgs e)
    {
        forecast = null;
        review = null;
        feedback = "";
        Refresh();
    }
    private void Timeline_Changed(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (updating || history.Count < 2) return;
        timer.Stop();
        plotting = false;
        forecast = null;
        int selectedTime = Math.Min((int)Timeline.Value, history.Count - 1);
        review = selectedTime == history.Count - 1 ? null : selectedTime;
        feedback = review.HasValue ? "复盘按当时接管的席位显示已送达报告。" : "";
        Refresh();
    }

    private void Scenario_Click(object sender, RoutedEventArgs e)
    {
        timer.Stop();
        Refresh();
        var chooser = new Window
        {
            Owner = this, Title = "选择演习", Width = 430, SizeToContent = SizeToContent.Height,
            ResizeMode = ResizeMode.NoResize, WindowStartupLocation = WindowStartupLocation.CenterOwner,
            Background = Brush("#18262E"), Foreground = Brush("#EDF3EF")
        };
        var options = new StackPanel { Margin = new Thickness(17) };
        for (int i = 0; i < Campaign.Exercises.Length; i++)
        {
            int scenario = i;
            var item = Campaign.Exercises[scenario];
            var button = new Button { Content = $"开始演习 {item.Code}  ·  {item.Name}", Margin = new Thickness(0, 0, 0, 5) };
            button.Click += (_, _) => { chooser.DialogResult = true; Reset(scenario); };
            options.Children.Add(button);
            options.Children.Add(new TextBlock { Text = item.Brief, TextWrapping = TextWrapping.Wrap,
                Margin = new Thickness(0, 0, 0, 12), Foreground = muted });
        }
        options.Children.Add(new TextBlock { Text = "开启新局会替换当前进度，可先保存。", Foreground = muted });
        chooser.Content = options;
        chooser.ShowDialog();
    }

    private sealed record SaveData(int Version, List<Campaign> History, Km?[] Waypoints);
    private void Save_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(savePath)!);
            File.WriteAllText(savePath + ".tmp", JsonSerializer.Serialize(new SaveData(2, history, waypoints)));
            File.Move(savePath + ".tmp", savePath, true);
            feedback = $"已保存当前进度 · {Campaign.Time(campaign.Minute)}";
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            feedback = $"保存失败：{error.Message}";
        }
        Refresh();
    }

    private void Load_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            string? source = File.Exists(savePath) ? savePath
                : legacySavePath is not null && File.Exists(legacySavePath) ? legacySavePath : null;
            if (source is null)
            {
                feedback = "还没有存档。";
                Refresh();
                return;
            }
            var save = JsonSerializer.Deserialize<SaveData>(File.ReadAllText(source));
            if (save is not { Version: 1 or 2, History.Count: > 0, Waypoints.Length: 2 })
                throw new InvalidDataException("存档版本或内容无效。");
            var restored = save.History[^1];
            if (restored.Seat < 0 || restored.Seat >= Campaign.Seats.Length ||
                restored.Scenario < 0 || restored.Scenario >= Campaign.Exercises.Length)
                throw new InvalidDataException("存档席位或剧本无效。");
            timer.Stop();
            foreach (var snapshot in save.History) snapshot.EnsureRoster();
            history = save.History;
            campaign = restored.Copy();
            save.Waypoints.CopyTo(waypoints, 0);
            Array.Clear(draftDivisions);
            review = null;
            forecast = null;
            selected = Math.Max(0, Campaign.Seats[campaign.Seat].Branch);
            feedback = $"已读取存档 · {Campaign.Time(campaign.Minute)}";
            mapUnit = null;
            fieldDraft = null;
            plotting = false;
            Refresh();
            Map.Frame(true);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or JsonException)
        {
            feedback = $"读档失败：{error.Message}";
        }
        Refresh();
    }

    private void Help_Click(object sender, RoutedEventArgs e)
    {
        timer.Stop();
        Refresh();
        var help = new Window
        {
            Owner = this, Title = "操作指引", Width = 510, SizeToContent = SizeToContent.Height,
            ResizeMode = ResizeMode.NoResize, WindowStartupLocation = WindowStartupLocation.CenterOwner,
            Background = Brush("#18262E"), Foreground = Brush("#EDF3EF"), FontFamily = FontFamily
        };
        var body = new StackPanel { Margin = new Thickness(18) };
        AddHelp("第一次指挥", "跟着右侧「下一步」给两座中继站派单、预拨备件，再开始自动推进。当前席位有待办时自动暂停。");
        AddHelp("切换席位", "点右上方当前席位，展开编制树后接管。中间席位负责转令，组员到站后核验和维修。");
        AddHelp("操作地图", "滚轮缩放、拖动平移、单击查询地形。用下方的选点按钮，再左键点地图，可安排经由点或移动位置。");
        AddHelp("时间与记录", "空格切换暂停和自动推进，右方向键推进 5 分钟。预演、时间线回看都是只读状态，按 Esc 返回演习。");
        var files = new Button { Content = "打开存档文件夹", HorizontalAlignment = HorizontalAlignment.Left, Margin = new Thickness(0, 1, 0, 0) };
        files.Click += (_, _) =>
        {
            string directory = Path.GetDirectoryName(savePath)!;
            Directory.CreateDirectory(directory);
            Process.Start(new ProcessStartInfo(directory) { UseShellExecute = true });
        };
        body.Children.Add(files);
        help.Content = body;
        help.ShowDialog();

        void AddHelp(string title, string text)
        {
            body.Children.Add(new TextBlock { Text = title, FontWeight = FontWeights.SemiBold, Foreground = Brush("#9ED1D6") });
            body.Children.Add(new TextBlock { Text = text, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 4, 0, 12) });
        }
    }

    private void OnKey(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Escape)
        {
            if (Reviewing) Live_Click(this, new());
            else
            {
                plotting = false;
                waypoints[selected] = null;
                fieldDraft = null;
                feedback = "";
                Refresh();
            }
            e.Handled = true;
        }
        else if (e.Key == Key.Space)
        {
            Play_Click(this, new());
            e.Handled = true;
        }
        else if (e.Key == Key.Right && Keyboard.FocusedElement is not Slider)
        {
            Step_Click(this, new());
            e.Handled = true;
        }
    }

    internal void VerifyControls()
    {
        static void Require(bool pass, string issue)
        {
            if (!pass) throw new InvalidOperationException(issue);
        }
        static void Press(Button control)
        {
            Require(control.IsEnabled, $"Control is disabled: {control.Name}");
            control.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        }

        Require(!ManualPanel.IsExpanded && GuideTitle.Text.Contains("白石塔"), "First-time guidance did not start at the first station.");
        Press(GuideActionButton);
        Require(GuideTitle.Text.Contains("南钟台") && GuideActionButton.Content.Equals("向南钟台派单"), "The second dispatch was not obvious.");
        Press(GuideActionButton);
        Require(GuideTitle.Text.Contains("预拨备件"), "The guide did not explain the backup.");
        Press(GuideActionButton);
        Require(GuideActionButton.Content.Equals("开始自动推进"), "The guide did not explain how to start time.");
        Require(campaign.Dispatches.Count == 2 && campaign.Deliveries.Count == 1, "Dispatch buttons did not apply.");
        Press(Preview);
        Require(Clock.Text == "08:30" && campaign.Minute == 0 && !Step.IsEnabled, "Forecast changed the live clock.");
        Require(GuideActionButton.Content.Equals("回到演习"), "Forecast did not explain how to resume.");
        Press(GuideActionButton);
        Press(Step);
        Press(Step);
        Timeline.Value = 0;
        Require(Clock.Text == "08:00" && !Step.IsEnabled && !SeatSelect.IsEnabled, "History controls are out of sync.");
        Press(Live);
        ChangeSeat(14);
        Require(campaign.Seat == 14 && selected == 1 && Clock.Text == "08:10", "Seat selection changed the timeline.");
        Press(WorldButton);
        Press(TheaterButton);
        Save_Click(this, new());
        Require(File.Exists(savePath), "Save control did not write a file.");
        Press(Step);
        Load_Click(this, new());
        Require(campaign.Minute == 10 && campaign.Seat == 14 && history.Count == 3, "Load lost campaign progress.");
        File.Delete(savePath);

        Reset(0);
        ChangeSeat(13);
        Map.Frame(false, false);
        Press(PlotButton);
        Require(Map.SelectPosition && GuideTitle.Text.Contains("地图上选择位置"), "Map selection was not made discoverable.");
        Map.Mark(Map.ViewportPoint(new(-13, 75)));
        Require(!Map.SelectPosition && GuideActionButton.Content.Equals("确认位置指令"), "The selected point did not lead to a movement action.");
        Press(GuideActionButton);
        Require(campaign.FieldDestination(13) is Km outside && outside.X < 0, "The map failed to issue an outside order.");
        for (int n = 0; n < 16 && campaign.FieldDestination(13).HasValue; n++) Press(Step);
        Require(Situation.Text.Contains("低精度区域") && !Terrain.Detailed(campaign.FieldTeam(13).Position),
            "The field seat did not display its outside position.");
        Map.Mark(Map.ViewportPoint(new(14, 75)));
        Press(MoveUnit);
        for (int n = 0; n < 7 && campaign.FieldDestination(13).HasValue; n++) Press(Step);
        Require(Situation.Text.Contains("演习区") && Terrain.Detailed(campaign.FieldTeam(13).Position),
            "The field seat did not return to the detailed terrain.");
    }

    internal void ShowDetailForCapture() => Map.FocusDetailForCapture();
}
