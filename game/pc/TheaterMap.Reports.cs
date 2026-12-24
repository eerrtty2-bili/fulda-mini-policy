using System.Windows;
using System.Windows.Media;

namespace SilentCorridor;

internal readonly record struct MapReport(int Slot, Km Position, int Age, bool Live, bool Engaged)
{
    internal string State => Engaged ? (Live ? "交战" : "交战报告") : Live ? "侦察" : "位置报告";
}

internal sealed partial class TheaterMap
{
    internal IReadOnlyList<MapReport> Reports { get; set; } = [];
    internal event Action<IReadOnlyList<MapReport>>? ReportsChosen;

    internal sealed record ReportStack(Point Anchor, Rect Badge, List<MapReport> Items);

    // Group only in screen space. No geographic averaging or removal of coincident reports.
    internal List<ReportStack> ReportStacks()
    {
        var stacks = new List<ReportStack>();
        foreach (var report in Reports)
        {
            Point p = Screen(report.Position);
            if (!new Rect(RenderSize).Contains(p)) continue;
            ReportStack? owner = null;
            foreach (var stack in stacks)
                if (Math.Abs(stack.Anchor.X - p.X) < 37 && Math.Abs(stack.Anchor.Y - p.Y) < 29)
                {
                    owner = stack;
                    break;
                }
            if (owner is not null) { owner.Items.Add(report); continue; }
            stacks.Add(new(p, Rect.Empty, [report]));
        }
        for (int i = 0; i < stacks.Count; i++)
        {
            var stack = stacks[i];
            double width = stack.Items.Count == 1 ? 58 : 84;
            var anchor = stack.Anchor;
            double left = Math.Clamp(anchor.X - width / 2, 1, Math.Max(1, ActualWidth - width - 1));
            Rect badge = Rect.Empty;
            for (int n = 0; n < 10; n++)
            {
                double y = anchor.Y + (n % 2 == 0 ? -39 - n / 2 * 22 : 18 + n / 2 * 22);
                if (y < 1 || y + 20 > ActualHeight - 1) continue;
                var candidate = new Rect(left, y, width, 20);
                bool overlaps = false;
                for (int j = 0; j < i; j++)
                    if (stacks[j].Badge.IntersectsWith(candidate)) { overlaps = true; break; }
                if (overlaps) continue;
                badge = candidate;
                break;
            }
            if (badge.IsEmpty) badge = new Rect(left, Math.Max(0, anchor.Y - 39), width, 20);
            stacks[i] = stack with { Badge = badge };
        }
        return stacks;
    }

    internal bool InspectReports(Point point, bool includeAnchor)
    {
        if (!MassLayers || Reports.Count == 0 || IsReview) return false;
        var hit = ReportStacks().LastOrDefault(stack => stack.Badge.Contains(point) ||
            includeAnchor && stack.Items.Any(item => (Screen(item.Position) - point).Length <= 14));
        if (hit is null) return false;
        ReportsChosen?.Invoke(hit.Items);
        return true;
    }

    private void DrawReports(DrawingContext dc)
    {
        if (Reports.Count == 0) return;
        foreach (var stack in ReportStacks())
        {
            var items = stack.Items;
            var lead = items.MaxBy(item => (item.Live, item.Engaged, -item.Age));
            string color = lead.Live ? lead.Engaged ? "#FFA570" : "#FF938B" : "#F5CD88";
            Rect badge = stack.Badge;
            var pointer = new Point(badge.Left + badge.Width / 2, badge.Top + 10);
            Line(dc, pointer, stack.Anchor, "#BF111F2A", 2.5);
            Line(dc, pointer, stack.Anchor, color, 1);
            foreach (var item in items)
            {
                Point p = Screen(item.Position);
                string tint = item.Live ? "#FF958D" : "#F4CA82";
                dc.DrawEllipse(null, Stroke("#BC0F202B", 3), p, 12, 12);
                dc.DrawEllipse(null, Stroke(tint, 1.25), p, 12, 12);
            }
            for (int n = Math.Min(items.Count - 1, 2); n >= 0; n--)
            {
                Rect layer = badge;
                layer.Offset(n * 2, n * 2);
                dc.DrawRoundedRectangle(Brush("#F510202B"), Stroke(color, 1), layer, 4, 4);
            }
            string caption = lead.State + (items.Count > 1 ? $" ×{items.Count}" : "");
            Label(dc, new(badge.Left + (lead.State.Length == 2 ? 16 : 6), badge.Top + 2), caption, 11, color);
        }
    }
}
