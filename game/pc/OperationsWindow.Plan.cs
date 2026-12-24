using System.Windows;
using System.Windows.Controls;

namespace SilentCorridor;

public partial class OperationsWindow
{
    private FieldCommandPlan? openPlan;
    private bool planSyncing;
    private sealed record PlanRecipient(int Id)
    {
        public override string ToString() => UnitCaption(Id);
    }

    private FieldPlanPhase? DisplayedPhase => openPlan is { } plan && (uint)PlanPhases.SelectedIndex < plan.Phases.Count
        ? plan.Phases[PlanPhases.SelectedIndex] : null;

    private FieldPlanBranch? DisplayedBranch => PlanRecipients.SelectedItem is PlanRecipient recipient
        ? DisplayedPhase?.Branches.FirstOrDefault(branch => branch.Recipient == recipient.Id) : null;

    private void ResetPlanEditor()
    {
        openPlan = null;
        Map.PlottingPlan = false;
        Map.DraftPlanRoutes = [];
        FieldPlanPanel.Visibility = Visibility.Collapsed;
    }

    private void FieldPlan_Click(object sender, RoutedEventArgs e)
    {
        if (field is null || !FieldBattle.CanPlan(fieldCommand)) return;
        if (openPlan?.Owner == fieldCommand)
        {
            ResetPlanEditor();
            Refresh();
            return;
        }
        timer.Stop();
        openPlan = field.OpenPlan(fieldCommand);
        planSyncing = true;
        PlanRecipients.ItemsSource = Campaign.Children[fieldCommand].Select(id => new PlanRecipient(id)).ToArray();
        PlanRecipients.SelectedIndex = 0;
        planSyncing = false;
        int firstPending = openPlan.Phases.FindIndex(phase => phase.Status is FieldPhaseStatus.Draft or FieldPhaseStatus.Running);
        UpdatePhaseList(firstPending < 0 ? openPlan.Phases.Count - 1 : firstPending);
        Refresh();
    }

    private void UpdatePhaseList(int selectedPhase)
    {
        planSyncing = true;
        PlanPhases.ItemsSource = Enumerable.Range(1, openPlan!.Phases.Count).Select(index => $"第 {index} 阶段").ToArray();
        PlanPhases.SelectedIndex = selectedPhase;
        planSyncing = false;
    }

    private void RefreshPlanPanel()
    {
        if (openPlan is not null && openPlan.Owner != fieldCommand) ResetPlanEditor();
        FieldPlanButton.Visibility = FieldBattle.CanPlan(fieldCommand) ? Visibility.Visible : Visibility.Collapsed;
        FieldPlanButton.Content = openPlan is null ? "指挥方案" : "收起指挥方案";
        if (openPlan is null || DisplayedPhase is not { } phase) return;
        FieldPlanPanel.Visibility = Visibility.Visible;
        bool draft = phase.Status == FieldPhaseStatus.Draft && field is { Finished: false };
        var branch = DisplayedBranch;
        if (!draft) Map.PlottingPlan = false;
        planSyncing = true;
        PlanGuard.IsChecked = branch?.GuardOnArrival == true;
        planSyncing = false;
        PlanGuard.IsEnabled = PlanPlot.IsEnabled = draft && PlanRecipients.SelectedIndex >= 0;
        PlanErase.IsEnabled = draft && branch is not null;
        PlanPlot.Content = Map.PlottingPlan ? "结束布点" : "在地图布点";
        PlanApply.Content = phase.Status == FieldPhaseStatus.Running ? "停止本阶段" : "下达本阶段";
        PlanApply.IsEnabled = phase.Status == FieldPhaseStatus.Running || field!.CanStartPhase(openPlan, PlanPhases.SelectedIndex);
        string status = phase.Status switch
        {
            FieldPhaseStatus.Draft => Map.PlottingPlan ? "在地图上右键添加航点。紫线是草案。" : "先选下属编队，再到地图布点。",
            FieldPhaseStatus.Running => "阶段执行中",
            FieldPhaseStatus.Complete => "阶段已完成",
            _ => "阶段结束，部分单位未到达"
        };
        PlanStatus.Text = string.Join("\n", new[] { status }.Concat(phase.Branches.Where(item => item.Waypoints.Count > 0)
            .Select(item => phase.Status == FieldPhaseStatus.Draft
                ? $"{Campaign.Seats[item.Recipient].Name} · {item.Waypoints.Count} 航点{(item.GuardOnArrival ? " · 到达后守备" : "")}"
                : $"{Campaign.Seats[item.Recipient].Name} · 到达 {item.Arrived} / 途中 {item.Pending.Count} / 中断 {item.Interrupted}")));
        Map.DraftPlanRoutes = draft ? phase.Branches.Where(item => item.Waypoints.Count > 0)
            .Select(item => item.Waypoints.Prepend(field!.Position(item.Recipient)).ToArray()).ToArray() : [];
    }

    private void PlanSelection_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (planSyncing || openPlan is null) return;
        Refresh();
    }

    private void PlanAddPhase_Click(object sender, RoutedEventArgs e)
    {
        if (openPlan is null || field is not { Finished: false }) return;
        openPlan.Phases.Add(new());
        Map.PlottingPlan = false;
        UpdatePhaseList(openPlan.Phases.Count - 1);
        Refresh();
    }

    private void PlanPlot_Click(object sender, RoutedEventArgs e)
    {
        if (DisplayedPhase?.Status != FieldPhaseStatus.Draft) return;
        EndRouteChain();
        Map.PlottingPlan = !Map.PlottingPlan;
        Refresh();
    }

    private void AddPlanPoint(Km point)
    {
        if (DisplayedPhase is not { Status: FieldPhaseStatus.Draft } phase ||
            PlanRecipients.SelectedItem is not PlanRecipient recipient) return;
        var branch = DisplayedBranch;
        if (branch is null)
        {
            branch = new() { Recipient = recipient.Id, GuardOnArrival = PlanGuard.IsChecked == true };
            phase.Branches.Add(branch);
        }
        branch.Waypoints.Add(point);
        Refresh();
    }

    private void PlanGuard_Changed(object sender, RoutedEventArgs e)
    {
        if (planSyncing || DisplayedPhase is not { Status: FieldPhaseStatus.Draft } phase ||
            PlanRecipients.SelectedItem is not PlanRecipient recipient) return;
        var branch = DisplayedBranch;
        if (branch is null)
        {
            branch = new() { Recipient = recipient.Id };
            phase.Branches.Add(branch);
        }
        branch.GuardOnArrival = PlanGuard.IsChecked == true;
        Refresh();
    }

    private void PlanErase_Click(object sender, RoutedEventArgs e)
    {
        if (DisplayedPhase is not { Status: FieldPhaseStatus.Draft } phase || DisplayedBranch is not { } branch) return;
        phase.Branches.Remove(branch);
        Refresh();
    }

    private void PlanApply_Click(object sender, RoutedEventArgs e)
    {
        if (field is null || openPlan is null || DisplayedPhase is not { } phase) return;
        Map.PlottingPlan = false;
        if (phase.Status == FieldPhaseStatus.Running)
        {
            field.CancelPhase(phase);
            Notice.Text = "已停止本阶段尚在执行的命令";
        }
        else if (field.StartPhase(openPlan, PlanPhases.SelectedIndex))
        {
            Notice.Text = "已下达本阶段 · 推进时间执行";
            game.State.Journal.Add(new(field.State.Seconds / Operations.SecondsPerTurn,
                $"{Campaign.Seats[openPlan.Owner].Name} · 下达第 {PlanPhases.SelectedIndex + 1} 阶段", field.State.Seconds));
        }
        else Notice.Text = "阶段未下达：请检查可用部队、路线和正在执行的方案";
        Refresh();
    }
}
