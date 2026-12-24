using System.Windows;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Media;

namespace SilentCorridor;

internal sealed partial class TheaterMap
{
    internal event Action<int[], bool>? BoxSelected;
    internal Func<int, bool, int?>? SelectionNode { get; set; }
    internal bool GroupSelection { get; set; }
    private Point? boxStart;
    private SelectionOverlay? overlay;
    private bool dragged;

    protected override void OnMouseRightButtonDown(MouseButtonEventArgs e)
    {
        if (SitePicking) { e.Handled = true; return; }
        if (!DirectOrders || Measuring || IsReview || BoxSelected is null || down.HasValue) return;
        if (CaptureMouse()) BeginBox(e.GetPosition(this));
        e.Handled = true;
    }

    internal void BeginBox(Point point)
    {
        HidePreview();
        animation.Stop();
        boxStart = point;
        dragged = false;
    }

    private Point Constrain(Point p) => new(Math.Clamp(p.X, 0, ActualWidth), Math.Clamp(p.Y, 0, ActualHeight));

    internal void MoveBox(Point point)
    {
        if (boxStart is not Point start) return;
        if (!dragged && (point - start).Length < 6) return;
        dragged = true;
        Cursor = Cursors.Cross;
        if (overlay is null && AdornerLayer.GetAdornerLayer(this) is { } layer)
        {
            overlay = new SelectionOverlay(this);
            layer.Add(overlay);
        }
        overlay?.Update(new Rect(start, Constrain(point)));
    }

    internal void FinishBox(Point point, bool append)
    {
        if (boxStart is not Point start) return;
        bool select = dragged || (point - start).Length >= 6;
        CancelBox();
        if (!DirectOrders || Measuring || IsReview) return;
        if (!select)
        {
            if (new Rect(RenderSize).Contains(point)) OrderAt(start, append);
            return;
        }
        var hits = HitBox(new Rect(start, Constrain(point)));
        BoxSelected?.Invoke(hits, append);
    }

    internal int[] HitBox(Rect bounds)
    {
        var hits = new HashSet<int>();
        if (SelectionNode is null) return [];
        foreach (var formation in VisibleFormations())
            if (formation.Allegiance == FriendlySide && formation.Id is int id &&
                bounds.Contains(FormationPoint(formation)) && SelectionNode(id, false) is int node)
                hits.Add(node);
        if (MassLayers)
            foreach (var member in MassSoldiers)
                if (member.Side == FriendlySide && bounds.Contains(Screen(member.Position)) &&
                    SelectionNode(member.Id, true) is int node) hits.Add(node);
        return hits.Order().ToArray();
    }

    internal bool CancelBox()
    {
        if (!boxStart.HasValue) return false;
        ResetBox();
        if (IsMouseCaptured) ReleaseMouseCapture();
        Cursor = SelectPosition || Measuring || ChainRoute || SitePicking ? Cursors.Cross : Cursors.Arrow;
        return true;
    }

    private void ResetBox()
    {
        boxStart = null;
        dragged = false;
        if (overlay is null) return;
        AdornerLayer.GetAdornerLayer(this)?.Remove(overlay);
        overlay = null;
    }

    // Render independently so pointer movement never rebuilds terrain or formation drawings.
    private sealed class SelectionOverlay : Adorner
    {
        private readonly TheaterMap map;
        private Rect area;
        public SelectionOverlay(TheaterMap map) : base(map)
        {
            this.map = map;
            IsHitTestVisible = false;
            ClipToBounds = true;
            SnapsToDevicePixels = true;
        }

        public void Update(Rect rect)
        {
            area = rect;
            InvalidateVisual();
        }

        protected override void OnRender(DrawingContext dc)
        {
            int count = map.HitBox(area).Length;
            dc.DrawRectangle(map.Brush("#324ADECF"), map.Stroke("#152930", 3), area);
            dc.DrawRectangle(null, map.Stroke("#85FFDD", 1.4), area);
            foreach (Point corner in new[] { area.TopLeft, area.TopRight, area.BottomLeft, area.BottomRight })
                dc.DrawRectangle(map.Brush("#DAFFF3"), null, new Rect(corner.X - 2, corner.Y - 2, 4, 4));
            string text = Keyboard.Modifiers.HasFlag(ModifierKeys.Shift) ? $"追加  +{count}" : $"框内  {count}  个单位";
            var line = new FormattedText(text, System.Globalization.CultureInfo.CurrentCulture,
                FlowDirection.LeftToRight, map.font, 13, map.Brush("#A7FFE4"), VisualTreeHelper.GetDpi(this).PixelsPerDip);
            double w = line.Width + 22;
            double x = Math.Clamp(area.Left, 2, Math.Max(2, ActualWidth - w - 2));
            double y = Math.Max(2, area.Top >= 32 ? area.Top - 31 : Math.Min(ActualHeight - 30, area.Bottom + 4));
            dc.DrawRoundedRectangle(map.Brush("#F20C292A"), map.Stroke("#7AF2D1", 1), new Rect(x,y,w,26), 4,4);
            dc.DrawText(line, new Point(x+11, y+4));
        }
    }
}
