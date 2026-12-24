using System.Windows;
using System.Windows.Media;
using System.Windows.Documents;
using System.Windows.Input;

namespace SilentCorridor;

internal sealed partial class TheaterMap
{
    private bool chainRoute;
    private RoutePreview? preview;
    internal bool ChainRoute
    {
        get => chainRoute;
        set
        {
            chainRoute = value;
            if (!value) HidePreview();
        }
    }

    private void HidePreview()
    {
        if (preview is null) return;
        AdornerLayer.GetAdornerLayer(this)?.Remove(preview);
        preview = null;
    }

    protected override void OnMouseLeave(MouseEventArgs e)
    {
        HidePreview();
        base.OnMouseLeave(e);
    }

    internal void PreviewRouteAt(Point pointer)
    {
        if (!ChainRoute || !DirectOrders || IsReview || Measuring || PlottingPlan || down.HasValue || boxStart.HasValue) return;
        if (preview is null && AdornerLayer.GetAdornerLayer(this) is { } layer)
        {
            preview = new(this) { IsHitTestVisible = false, ClipToBounds = true };
            layer.Add(preview);
        }
        preview?.Update(pointer);
    }

    // Pointer feedback should not invalidate the map's terrain tiles.
    private sealed class RoutePreview(TheaterMap map) : Adorner(map)
    {
        private Point point;
        public void Update(Point p)
        {
            point = p;
            InvalidateVisual();
        }

        protected override void OnRender(DrawingContext dc)
        {
            var end = map.Ground(point);
            Km? from = map.PendingWaypoints.Count > 0 ? map.PendingWaypoints[^1] :
                map.CommandWaypoints.Count > 0 ? map.CommandWaypoints[^1] :
                map.MassLayers ? map.MassSelection : map.CommandRouteOrigin ?? map.orderedFormation?.Position;
            bool valid = !map.MassLayers || WorldLand.Contains(end);
            string color = valid ? "#C5FFF5" : "#FFAF94";
            int number = map.CommandWaypoints.Count + map.PendingWaypoints.Count + 1;
            string text = valid ? $"航点 {number}" : "海域不可选";
            if (valid && from.HasValue)
            {
                Point start = map.ScreenRaw(MapDistance.NearestCopy(from.Value, map.GroundRaw(point)));
                Vector leg = point - start;
                if (leg.Length > 20)
                {
                    leg.Normalize();
                    map.Line(dc, start + leg * 12, point - leg * 7, "#A710202B", 3);
                    map.Line(dc, start + leg * 12, point - leg * 7, color, 1);
                }
                text += "   ·   " + MapDistance.PreciseCaption(MapDistance.Between(from.Value, end));
            }
            dc.DrawEllipse(null, map.Stroke(RouteInk, 3), point, 7, 7);
            dc.DrawEllipse(null, map.Stroke(color, 1.4), point, 7, 7);
            var label = new FormattedText(text, System.Globalization.CultureInfo.CurrentCulture,
                FlowDirection.LeftToRight, map.font, 12, map.Brush(color), VisualTreeHelper.GetDpi(this).PixelsPerDip);
            double width = label.Width + 18;
            double x = Math.Max(2, point.X + width + 18 < ActualWidth ? point.X + 14 : point.X - width - 14);
            double y = Math.Max(2, point.Y > 42 ? point.Y - 36 : point.Y + 12);
            dc.DrawRoundedRectangle(map.Brush("#EE10202B"), map.Stroke(color, 1), new Rect(x, y, width, 25), 4, 4);
            dc.DrawText(label, new(x + 9, y + 4));
        }
    }

    internal bool AutomaticRoute { get; set; }
    internal IReadOnlyList<Km> PendingWaypoints { get; set; } = [];
    internal IReadOnlyList<Km[]> BranchRoutes { get; set; } = [];
    internal IReadOnlyList<Km> PinStops { get; set; } = [];
    private Pen? queuedPen;
    private const string Executing = "#80F4E0", Queued = "#FFD080", RouteInk = "#10202B";

    internal void RefreshRoutePreview() => preview?.InvalidateVisual();

    internal void FrameRoute(bool animate = true)
    {
        var points = CommandRoute.Concat(CommandWaypoints).Concat(PendingWaypoints).Concat(BranchRoutes.SelectMany(p => p));
        if (CommandRouteOrigin is Km start) points = points.Prepend(start);
        var path = points.ToArray();
        if (path.Length == 0) return;
        for (int i = 1; i < path.Length; i++)
            path[i] = MapDistance.NearestCopy(path[i], path[0]);
        double left = path.Min(p => p.X), right = path.Max(p => p.X);
        double top = path.Min(p => p.Y), bottom = path.Max(p => p.Y);
        double scale = Math.Min(ActualWidth * .72 / Math.Max(.001, right - left),
            ActualHeight * .72 / Math.Max(.001, bottom - top));
        MoveCamera(new((left + right) / 2, (top + bottom) / 2), Math.Clamp(scale, WorldScale, MaxScale), animate);
    }

    private void DrawRouteOverlay(DrawingContext dc)
    {
        if (ChainRoute)
        {
            dc.DrawRoundedRectangle(Brush("#EF10202B"), Stroke(Executing, 1), new Rect(14, 14, 186, 30), 5, 5);
            Label(dc, new(26, 20), "连续追加   ·   右键布点   Esc 结束", 11, Executing);
        }
        if (CommandRoute.Count + CommandWaypoints.Count + PendingWaypoints.Count == 0) return;
        if (queuedPen is null)
        {
            queuedPen = new Pen(Brush(Queued), 2.4) { DashStyle = new DashStyle([3, 2], 0) };
            queuedPen.Freeze();
        }
        // Origins survive changes in map scale and symbol aggregation.
        Km? previous = CommandRouteOrigin ?? orderedFormation?.Position;
        void Segment(Km next, bool pending)
        {
            if (previous is Km from)
            {
                Km a = MapDistance.NearestCopy(from, center);
                Km b = MapDistance.NearestCopy(next, a);
                DrawLeg(dc, ScreenRaw(a), ScreenRaw(b), pending);
                Km copy = MapDistance.NearestCopy(next, center);
                if (Math.Abs(copy.X - b.X) > 1)
                    DrawLeg(dc, ScreenRaw(MapDistance.NearestCopy(from, copy)), ScreenRaw(copy), pending);
            }
            previous = next;
        }
        foreach (var path in BranchRoutes)
        {
            for (int i = 1; i < path.Length; i++)
            {
                Km a = MapDistance.NearestCopy(path[i - 1], center);
                Km b = MapDistance.NearestCopy(path[i], a);
                Line(dc, ScreenRaw(a), ScreenRaw(b), "#A8122C39", 3.2);
                Line(dc, ScreenRaw(a), ScreenRaw(b), "#C9A1E9F2", 1.45);
            }
        }
        foreach (var node in CommandRoute) Segment(node, false);
        foreach (var node in PendingWaypoints) Segment(node, true);
        if (AutomaticRoute && previous is Km end)
            dc.DrawEllipse(Brush("#9ABACF"), Stroke(RouteInk, 1), Screen(end), 4, 4);

        var used = new HashSet<(int, int)>();
        int active = CommandWaypoints.Count;
        for (int i = 0; i < active + PendingWaypoints.Count; i++)
        {
            string color = i < active ? Executing : Queued;
            Point point = Screen(i < active ? CommandWaypoints[i] : PendingWaypoints[i - active]);
            if (i < PinStops.Count)
            {
                Point stop = Screen(PinStops[i]);
                if ((stop - point).Length > 10)
                {
                    Line(dc, stop, point, color, 1);
                    dc.DrawEllipse(Brush(color), Stroke(RouteInk, 1), stop, 3, 3);
                }
            }
            if (point.X < -1 || point.Y < -1 || point.X > ActualWidth + 1 || point.Y > ActualHeight + 1) continue;
            string text = (i + 1).ToString();
            double radius = Math.Max(10, 4 + text.Length * 3.5);
            Point label = PlaceNumber(point, radius, used);
            if ((label - point).Length > radius)
            {
                Line(dc, point, label, RouteInk, 3);
                Line(dc, point, label, color, 1.4);
                dc.DrawEllipse(Brush(color), Stroke(RouteInk, 1), point, 3, 3);
            }
            dc.DrawEllipse(Brush(color), Stroke(RouteInk, 2), label, radius, 10);
            Label(dc, label - new Vector(text.Length * 3.35, 7.5), text, 12, RouteInk, true);
        }
    }

    private Point PlaceNumber(Point point, double radius, HashSet<(int, int)> used)
    {
        double x = Math.Clamp(point.X, radius + 2, Math.Max(radius + 2, ActualWidth - radius - 2));
        double y = Math.Clamp(point.Y, 12, Math.Max(12, ActualHeight - 12));
        for (int i = 0; i < 49; i++)
        {
            int n = (i + 1) / 2;
            int dx = i == 0 ? 0 : (n - 1) % 4 + 1;
            int dy = i == 0 ? 0 : (n - 1) / 4;
            double cx = x + (i % 2 == 0 ? -dx : dx) * 28;
            double cy = y + (dy % 2 == 0 ? dy / 2 : -(dy + 1) / 2) * 24;
            if (cx < radius || cy < 10 || cx > ActualWidth - radius || cy > ActualHeight - 10) continue;
            int u = (int)(cx / 12), v = (int)(cy / 11);
            if (used.Contains((u, v))) continue;
            for (int j = -1; j <= 1; j++)
                for (int k = -1; k <= 1; k++) used.Add((u + j, v + k));
            return new(cx, cy);
        }
        return new(x, y);
    }

    private void DrawLeg(DrawingContext dc, Point a, Point b, bool pending)
    {
        // Clip before dashing. A long off-screen leg can be millions of pixels at street zoom.
        Vector d = b - a;
        double lo = 0, hi = 1;
        bool Clip(double p, double delta, double max)
        {
            if (delta == 0) return p >= -5 && p <= max + 5;
            double x = (-5 - p) / delta, y = (max + 5 - p) / delta;
            lo = Math.Max(lo, Math.Min(x, y));
            hi = Math.Min(hi, Math.Max(x, y));
            return lo <= hi;
        }
        if (!Clip(a.X, d.X, ActualWidth) || !Clip(a.Y, d.Y, ActualHeight)) return;
        b = a + hi * d;
        a += lo * d;
        if (AutomaticRoute && !pending)
        {
            Line(dc, a, b, "#ADABC9D8", 1.5);
            return;
        }
        Line(dc, a, b, "#DA10202B", 4.6);
        dc.DrawLine(pending ? queuedPen : Stroke(Executing, 2.4), a, b);
        if ((b - a).Length < 54) return;
        Point mid = a + (b - a) * .55;
        d.Normalize();
        Vector normal = new(-d.Y, d.X);
        for (int side = -1; side <= 1; side += 2)
        {
            Point tip = mid + d * 4, tail = mid - d * 3 + normal * (side * 4);
            Line(dc, tail, tip, RouteInk, 4);
            Line(dc, tail, tip, pending ? Queued : Executing, 2);
        }
    }
}
