using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;

namespace SilentCorridor;

public partial class OperationsWindow
{
    private bool inheritedPending;

    private void ShowMassRoute(MassEntity? guide)
    {
        // Follow one recipient through the queue. A batch has one copy per recipient.
        var roster = massRoster!;
        var pending = Desk.Pending;
        bool Known(CampaignOrder d) => d.Author == massSeat || d.Waiting && d.At == massSeat;
        CampaignOrder? latest = null;
        for (int i = pending.Count - 1; i >= 0; i--)
        {
            var d = pending[i];
            if (CampaignDispatch.CanDelegate(d) && Known(d) &&
                (SelectedBranch(d.Recipient) || (Multi ? pickedParents.Contains(d.Recipient) : roster.IsWithin(d.Recipient, massSelection))))
            {
                latest = d;
                break;
            }
        }
        inheritedPending = latest is not null && (latest.Author != massSeat || !SelectedBranch(latest.Recipient));
        Map.PendingWaypoints = [];
        if (latest is not null)
        {
            int branch = SelectedBranch(latest.Recipient) ? latest.Recipient :
                Multi ? picked.First(id => roster.IsWithin(latest.Recipient, id)) : massSelection;
            var points = new List<Km>();
            bool replace = false;
            foreach (var d in pending)
            {
                if (!Known(d) || !roster.IsWithin(d.Recipient, branch)) continue;
                if (d.Kind is DispatchKind.Move or DispatchKind.Survey or DispatchKind.Stop or DispatchKind.Hold or DispatchKind.Rally or DispatchKind.ClearPath)
                {
                    points.Clear();
                    replace = true;
                }
                if (CampaignDispatch.CanDelegate(d)) points.Add(d.Point);
            }
            Map.PendingWaypoints = points;
            if (points.Count != 0)
            {
                if (replace) guide = null;
                else
                {
                    var (start, end) = roster.EntityRange(branch);
                    if (guide is null || guide.Id < start || guide.Id >= end || !guide.Manual || guide.Order == MassOrder.Rally)
                    {
                        guide = null;
                        for (int i = start; i < end; i++)
                        {
                            var unit = massField!.Units[i];
                            if (unit.Strength > 0 && unit.Manual && unit.Order != MassOrder.Rally &&
                                (unit.Route.Count > 0 || unit.Position != unit.Destination)) { guide = unit; break; }
                        }
                    }
                }
            }
        }

        Map.BranchRoutes = [];
        // Keep the upper-level view readable. Draw one moving path per immediate child,
        // even if the simulation has thousands of independently planned paths.
        if (guide is { Pins.Count: > 0 } && (Multi || roster.Grade[massSelection] != 6))
        {
            var branches = new List<Km[]>();
            var shown = new HashSet<int> { guide.Id / MassRoster.SlotsPerPlatoon };
            foreach (int child in Multi ? picked : roster.Children(massSelection))
            {
                if (branches.Count == 12) break;
                var (start, end) = roster.EntityRange(child);
                if (shown.Contains(start / MassRoster.SlotsPerPlatoon) && start / MassRoster.SlotsPerPlatoon == (end - 1) / MassRoster.SlotsPerPlatoon)
                    continue;
                for (int i = start; i < end; i++)
                {
                    var unit = massField!.Units[i];
                    if (unit.Strength <= 0 || unit.Pins.Count == 0 ||
                        unit.Route.Count == 0 && unit.Position == unit.Destination) continue;
                    if (unit.Pins[^1].Click == guide.Pins[^1].Click && shown.Add(unit.Id / MassRoster.SlotsPerPlatoon))
                        branches.Add([unit.Position, ..unit.Route, unit.Destination]);
                    break;
                }
            }
            Map.BranchRoutes = branches;
        }
        Map.AutomaticRoute = guide is { Manual: false };
        Map.CommandRouteOrigin = guide?.Position ?? (Map.PendingWaypoints.Count > 0 ? Map.MassSelection : null);
        Map.CommandWaypoints = Map.CommandRoute = [];
        Map.PinStops = [];
        if (guide is not null)
        {
            var path = guide.Route.ToList();
            if (path.Count == 0 || path[^1] != guide.Destination) path.Add(guide.Destination);
            Map.CommandRoute = path;
            if (guide.Pins.Count > 0)
            {
                Map.CommandWaypoints = guide.Pins.Select(p => p.Click).ToArray();
                Map.PinStops = guide.Pins.Select(p => p.Stop).ToArray();
            }
            else if (guide.Manual) Map.CommandWaypoints = [guide.Destination];
        }
        RefreshRouteControls();
    }

    private void RefreshRouteControls()
    {
        Map.RefreshRoutePreview();
        int active = Map.CommandWaypoints.Count, pending = Map.PendingWaypoints.Count;
        RouteList.Content = pending > 0 ? (active > 0 ? $"执行 {active} · 待传 {pending} ▾" : $"待传 {pending} ▾") :
            active > 0 ? $"执行 {active} ▾" : Map.AutomaticRoute ? "自动路线" : "暂无航点";
        RouteList.Foreground = pending > 0 ? accent : active > 0 ? green : muted;
        RouteList.IsEnabled = active + pending > 0;
        FitRoute.IsEnabled = Map.CommandRoute.Count + pending > 0;
        RouteChain.IsEnabled = !Map.PlottingPlan;
        PathEdits.Visibility = ShowWhen(MassMode && FitRoute.IsEnabled);
        TrimRoute.IsEnabled = MassMode && active + pending > 0;
        ClearRoute.IsEnabled = MassMode && FitRoute.IsEnabled;
        var edit = MassMode ? Outgoing?.Kind : null;
        RouteHelp.Text = MassMode && inheritedPending ? "待传航点来自上级，请在原受令单位修改" :
            edit is DispatchKind.ClearPath or DispatchKind.TrimPath ? "修改指令在途 · 推进时间，送达后生效" :
            Map.PlottingPlan ? "右键添加草案航点   ·   紫线表示计划" :
            Map.ChainRoute ? "右键逐点追加   ·   Esc 结束，保留航线" :
            "右键地面重设路线   ·   Shift + 右键追加";
    }

    private void TrimRoute_Click(object sender, RoutedEventArgs e)
    {
        if (!MassMode || !TrimRoute.IsEnabled) return;
        if (inheritedPending) { Notice.Text = "请选中原受令单位，或在收件席退回来令"; return; }
        SendDispatch(DispatchKind.TrimPath);
    }

    private void ClearRoute_Click(object sender, RoutedEventArgs e)
    {
        if (!MassMode || !ClearRoute.IsEnabled) return;
        if (inheritedPending) { Notice.Text = "请选中原受令单位，或在收件席退回来令"; return; }
        EndRouteChain();
        SendDispatch(DispatchKind.ClearPath);
    }

    private void RouteChain_Click(object sender, RoutedEventArgs e)
    {
        CancelSiteMode();
        if (Map.Measuring) Map.SetMeasuring(false);
        Map.ChainRoute = RouteChain.IsChecked == true;
        Map.Cursor = Map.ChainRoute ? Cursors.Cross : Cursors.Arrow;
        RefreshRouteControls();
        Map.InvalidateVisual();
    }

    private void EndRouteChain()
    {
        if (!Map.ChainRoute) return;
        RouteChain.IsChecked = Map.ChainRoute = false;
        Map.Cursor = Cursors.Arrow;
        RefreshRouteControls();
        Map.InvalidateVisual();
    }

    private void FitRoute_Click(object sender, RoutedEventArgs e) => Map.FrameRoute();

    private void RouteList_Click(object sender, RoutedEventArgs e)
    {
        int active = Map.CommandWaypoints.Count;
        var points = Map.CommandWaypoints.Concat(Map.PendingWaypoints).ToArray();
        if (points.Length == 0) return;
        var menu = new ContextMenu { PlacementTarget = RouteList, Placement = PlacementMode.Bottom };
        var list = new ListBox
        {
            MaxHeight = 290, MinWidth = 236, BorderThickness = new Thickness(0),
            Background = Paint("#122432"), Foreground = Paint("#DAE8ED"),
            ItemsSource = points.Select((p, i) =>
                $"{i + 1:00}   {(i < active ? "执行" : "待传")}      {p.X:F3},  {p.Y:F3} km").ToArray()
        };
        list.SelectionChanged += (_, _) =>
        {
            if (list.SelectedIndex < 0) return;
            menu.IsOpen = false;
            Map.CenterOn(points[list.SelectedIndex], Map.ViewScale);
        };
        menu.Items.Add(list);
        menu.IsOpen = true;
    }
}
