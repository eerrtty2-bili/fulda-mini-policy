using System.Diagnostics;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;

namespace SilentCorridor;

public partial class OperationsWindow
{
    private long lastClockSample;
    private double stepCredit;

    private void ResetPacing()
    {
        stepCredit = 0;
        lastClockSample = Stopwatch.GetTimestamp();
    }

    private void ResumeMassTimer()
    {
        ResetPacing();
        timer.Interval = TimeSpan.FromSeconds(1d / CampaignSpeeds[massSpeed]);
        timer.Start();
    }

    private void SetMassSpeed(int index)
    {
        massSpeed = index;
        int speed = CampaignSpeeds[index];
        ResetPacing();
        timer.Interval = TimeSpan.FromSeconds(1d / speed);
        FieldSpeed.Content = $"{speed}×";
        RefreshMassClock();
    }

    private void SpeedMenu_Click(object sender, MouseButtonEventArgs e)
    {
        if (!MassMode) return;
        var menu = new ContextMenu { PlacementTarget = FieldSpeed, Placement = PlacementMode.Top };
        foreach (int speed in CampaignSpeeds)
        {
            var item = new MenuItem { Header = $"{speed}×", IsChecked = CampaignSpeeds[massSpeed] == speed };
            item.Click += (_, _) => SetMassSpeed(Array.IndexOf(CampaignSpeeds, speed));
            menu.Items.Add(item);
        }
        menu.IsOpen = true;
        e.Handled = true;
    }

    internal async Task<string> MeasureMassClock()
    {
        OpenMassPreview();
        UpdateLayout();
        var watch = new Stopwatch();
        var rates = new List<string>();
        foreach (int speed in new[] { 4, 16, 32, 64 })
        {
            SetMassSpeed(Array.IndexOf(CampaignSpeeds, speed));
            int at = massField!.Ticks;
            watch.Restart();
            ResumeMassTimer();
            await Task.Delay(3100);
            timer.Stop();
            watch.Stop();
            int advanced = massField.Ticks - at;
            if (advanced <= 0) throw new InvalidOperationException($"Clock stalled at {speed}×");
            rates.Add($"{speed}×: {advanced} ticks / {watch.Elapsed.TotalSeconds:F2}s = {advanced / watch.Elapsed.TotalSeconds:F1}×");
        }
        return string.Join(Environment.NewLine, rates);
    }

    private void TickMassClock()
    {
        int speed = CampaignSpeeds[massSpeed];
        if (speed <= 4) { AdvanceMass(); return; }
        long now = Stopwatch.GetTimestamp();
        // Count wall time, including work on the previous tick. Cap debt after a stall.
        stepCredit = Math.Min(5, stepCredit + Stopwatch.GetElapsedTime(lastClockSample, now).TotalSeconds * speed);
        lastClockSample = now;
        int advanced = 0;
        while (timer.IsEnabled && stepCredit >= 1 && advanced < 4)
        {
            AdvanceMass(render: false);
            stepCredit--;
            advanced++;
            if (Stopwatch.GetElapsedTime(now).TotalMilliseconds >= 22) break;
        }
        if (!timer.IsEnabled) return;
        if (advanced > 0) RefreshMass(advancing: true);
        double remaining = (1 - stepCredit) / speed - Stopwatch.GetElapsedTime(now).TotalSeconds;
        timer.Interval = TimeSpan.FromSeconds(Math.Max(.001, remaining));
    }
}
