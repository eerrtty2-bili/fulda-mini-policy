using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;

namespace SilentCorridor;

public partial class OperationsWindow
{
    private sealed record Rank(string Caption, string? Grade)
    {
        public override string ToString() => Caption;
    }

    private readonly Dictionary<int, TreeViewItem> rosterNodes = [];
    private readonly HashSet<int> expandedRoster = [];

    private bool syncingRoster;
    private bool syncingReaction;
    private ContextMenu? formationChoices;
    private int? rosterParentFilter;

    private void InitializeRoster()
    {
        PersonnelView.Content = MassMode ? "单兵／单车视图" : "单兵视图";
        string[] grades = MassMode ? ["集团军群", "军", "师", "旅", "营", "连", "排", "班", "员"] :
            ["军", "师", "旅团", "营", "连", "排", "班", "员"];
        RosterRank.ItemsSource = new Rank[] { new("随缩放", null) }.Concat(grades.Select(grade =>
            new Rank(grade switch { "旅团" or "旅" => "旅／团", "员" => MassMode ? "单兵／单车" : "单兵", _ => grade }, grade))).ToArray();
    }

    private void ResetRoster()
    {
        syncingRoster = true;
        rosterParentFilter = null;
        Map.DisplayGrade = null;
        expandedRoster.Clear();
        rosterNodes.Clear();
        RosterRank.SelectedIndex = 0;
        RosterSearch.Clear();
        RosterPanel.Visibility = field is null ? Visibility.Collapsed : Visibility.Visible;
        if (RosterToggle is not null) RosterToggle.BorderBrush = RosterPanel.Visibility == Visibility.Visible ? accent : inactive;
        syncingRoster = false;
        UpdateRoster();
    }

    private static string UnitCaption(int id)
    {
        var seat = Campaign.Seats[id];
        return $"{(seat.Field ? "单兵" : seat.Grade)}  {seat.Name}  ·  {seat.Code}";
    }

    private void UpdateRoster()
    {
        if (field is null || syncingRoster) return;
        string search = RosterSearch.Text.Trim();
        int root = rosterParentFilter ?? game.State.Seat;
        var seats = RosterOrder(root).ToArray();
        var matches = seats.Where(id =>
        {
            var seat = Campaign.Seats[id];
            return search.Length == 0 || seat.Code.Contains(search, StringComparison.OrdinalIgnoreCase) ||
                Campaign.SeatPath(id).Contains(search, StringComparison.OrdinalIgnoreCase);
        }).ToArray();
        var shown = search.Length == 0 ? seats.ToHashSet() :
            seats.Where(id => matches.Any(match => Campaign.IsWithin(id, match))).ToHashSet();
        syncingRoster = true;
        RosterTree.Items.Clear();
        rosterNodes.Clear();
        if (shown.Contains(root)) RosterTree.Items.Add(Node(root));
        syncingRoster = false;
        SyncRosterSelection();

        TreeViewItem Node(int id)
        {
            var item = new TreeViewItem
            {
                Header = new TextBlock
                {
                    Text = UnitCaption(id),
                    FontSize = 12,
                    TextTrimming = TextTrimming.CharacterEllipsis,
                    ToolTip = Campaign.SeatPath(id)
                },
                Tag = id, Foreground = Paint("#DDEAF2"),
                IsExpanded = search.Length > 0 || id == root || expandedRoster.Contains(id) || Campaign.Seats[id].Grade == "师"
            };
            rosterNodes.Add(id, item);
            foreach (int child in Campaign.Children[id].Where(shown.Contains))
                item.Items.Add(Node(child));
            item.Expanded += (sender, args) => { if (ReferenceEquals(sender, args.OriginalSource) && search.Length == 0) expandedRoster.Add(id); };
            item.Collapsed += (sender, args) => { if (ReferenceEquals(sender, args.OriginalSource) && search.Length == 0) expandedRoster.Remove(id); };
            return item;
        }
    }

    private static IEnumerable<int> RosterOrder(int root)
    {
        yield return root;
        foreach (int child in Campaign.Children[root])
        foreach (int id in RosterOrder(child))
            yield return id;
    }

    private void SyncRosterSelection()
    {
        if (field is null) return;
        syncingRoster = true;
        if (rosterNodes.TryGetValue(fieldCommand, out var entry))
        {
            for (int ancestor = Campaign.Seats[fieldCommand].Parent; ancestor >= 0 && rosterNodes.TryGetValue(ancestor, out var node); ancestor = Campaign.Seats[ancestor].Parent)
                node.IsExpanded = true;
            entry.IsSelected = true;
            entry.BringIntoView();
        }
        var seat = Campaign.Seats[fieldCommand];
        RosterParent.IsEnabled = seat.Parent >= 0 && Campaign.IsWithin(game.State.Seat, seat.Parent);
        RosterChildren.IsEnabled = rosterParentFilter.HasValue || Campaign.Children[fieldCommand].Length > 0;
        RosterChildren.Content = rosterParentFilter.HasValue ? "全部编制" : "聚焦本部";
        RosterExpander.Header = rosterParentFilter is int parent ? $"{Campaign.Seats[parent].Name} · 下属" : "部队编制";
        syncingRoster = false;
    }

    private void RosterFilter_Changed(object sender, TextChangedEventArgs e)
    {
        if (MassMode)
        {
            if (syncingRoster || massRoster is null || string.IsNullOrWhiteSpace(RosterSearch.Text)) return;
            int found = massRoster.Find(RosterSearch.Text.Trim(), massSeat);
            if (found >= 0) SelectMassRoster(found);
            else Notice.Text = "本席下属没有匹配的部队";
            return;
        }
        if (syncingRoster || field is null) return;
        if (!string.IsNullOrWhiteSpace(RosterSearch.Text)) rosterParentFilter = null;
        UpdateRoster();
        RefreshRosterScale();
    }

    private void RosterRank_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (syncingRoster || (field is null && !MassMode)) return;
        Map.DisplayGrade = (RosterRank.SelectedItem as Rank)?.Grade;
        if (MassMode)
        {
            if (Map.DisplayGrade == "员" && Map.FieldGrade != "员") FocusMass(personnel: true);
            RefreshMassView();
            return;
        }
        RefreshRosterScale();
        Map.InvalidateVisual();
    }

    private void RefreshRosterScale()
    {
        if (field is not null && RosterScaleLabel is not null)
        {
            RosterScaleLabel.Text = $"地图：{(Map.FieldGrade == "员" ? "单兵" : Map.FieldGrade)} · " +
                (rosterNodes.Count == 0 ? "无匹配部队" : $"编制树 {rosterNodes.Count} 项");
            RosterScaleLabel.ToolTip = "随缩放时按比例尺自动切换军／师／旅团／营／连／排／班／单兵；" +
                "也可在下拉框锁定显示层级。最放大时始终显示单兵。";
        }
    }

    private void PersonnelView_Click(object sender, RoutedEventArgs e)
    {
        if (MassMode) { FocusMass(personnel: true); return; }
        if (field is not null) Map.ShowPersonnel(field.Position(fieldCommand));
    }

    private void EnemyCoverage_Changed(object sender, RoutedEventArgs e)
    {
        if (Map is null || EnemyCoverage is null) return;
        Map.ShowEnemyCoverage = EnemyCoverage.IsChecked == true;
        Map.InvalidateVisual();
    }

    private void RosterExpander_Collapsed(object sender, RoutedEventArgs e)
    {
        // Keep the panel and its header visible. Hiding it here made the only way back
        // to the roster disappear for first-time players.
        RosterPanel.Visibility = Visibility.Visible;
        if (RosterToggle is not null) RosterToggle.BorderBrush = accent;
    }

    private void RosterTree_Changed(object sender, RoutedPropertyChangedEventArgs<object> e)
    {
        if (MassMode)
        {
            if (!syncingRoster && e.NewValue is TreeViewItem { Tag: int massId })
                SelectMassRoster(massId);
            return;
        }
        if (!syncingRoster && e.NewValue is TreeViewItem { Tag: int id }) SelectFieldUnit(id);
    }

    private void RosterTree_DoubleClick(object sender, MouseButtonEventArgs e)
    {
        if (e.OriginalSource is DependencyObject source && ItemsControl.ContainerFromElement(null, source) is TreeViewItem { IsSelected: true })
            LocateField_Click(sender, e);
    }

    private void RosterParent_Click(object sender, RoutedEventArgs e)
    {
        if (MassMode)
        {
            int massParent = massRoster!.Parent[massSelection];
            if (massParent >= 0 && massRoster.IsWithin(massSeat, massParent)) SelectMassRoster(massParent);
            return;
        }
        int parent = Campaign.Seats[fieldCommand].Parent;
        if (parent < 0) return;
        if (!rosterNodes.ContainsKey(parent))
        {
            rosterParentFilter = null;
            RosterSearch.Clear();
            UpdateRoster();
        }
        SelectFieldUnit(parent);
    }

    private void RosterChildren_Click(object sender, RoutedEventArgs e)
    {
        if (MassMode)
        {
            if (massTreeNodes.TryGetValue(massSelection, out var node)) node.IsExpanded = true;
            return;
        }
        rosterParentFilter = rosterParentFilter.HasValue ? null : fieldCommand;
        RosterSearch.Clear();
        UpdateRoster();
    }

    private void OpenFormationChoices(IReadOnlyList<MapFormation> hits)
    {
        if (!MassMode && field is null) return;
        formationChoices = new ContextMenu { PlacementTarget = Map, Placement = PlacementMode.MousePoint };
        foreach (var hit in hits.Take(18))
        {
            if (hit.Id is not int id) continue;
            var item = MassMode
                ? new MenuItem { Header = massRoster!.Name(massRoster.RosterByMapId[id]) }
                : new MenuItem { Header = UnitCaption(id), ToolTip = Campaign.SeatPath(id) };
            item.Click += (_, _) => SelectFieldUnit(id);
            formationChoices.Items.Add(item);
        }
        if (hits.Count > 18)
        {
            var rest = new MenuItem { Header = "打开编制面板查找更多" };
            rest.Click += ChooseField_Click;
            formationChoices.Items.Add(rest);
        }
        formationChoices.IsOpen = true;
    }

    private void SyncReaction(IEnumerable<FieldUnit> group)
    {
        var reactions = group.Select(unit => unit.Reaction).Distinct().Take(2).ToArray();
        syncingReaction = true;
        FieldReactionBox.SelectedIndex = reactions.Length == 1 ? (int)reactions[0] : -1;
        FieldReactionBox.ToolTip = reactions.Length > 1 ? "下属单位采用不同规则。选择新规则会统一设置。" :
            "自主行动保留原航点。手动攻击、清理和守备按命令执行。";
        syncingReaction = false;
    }

    private void FieldReaction_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (syncingReaction || FieldReactionBox.SelectedIndex < 0 || field is null) return;
        if (Recipients.Select(id => field.SetReaction(id, (FieldReaction)FieldReactionBox.SelectedIndex)).Count(updated => updated) > 0)
            Notice.Text = Multi ? "已更新编组的自主行动" : $"已更新{Campaign.Seats[fieldCommand].Name}的自主行动";
        Refresh();
    }
}
