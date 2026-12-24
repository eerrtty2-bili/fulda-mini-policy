using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;

namespace SilentCorridor;

internal static class CommandSeatPicker
{
    public static int? Show(Window owner, int current, int root, bool assignment)
    {
        var dialog = new Window
        {
            Owner = owner, Title = assignment ? "指定受令单位" : "接管指挥席位",
            Width = 525, Height = 590, MinWidth = 410, MinHeight = 390,
            WindowStartupLocation = WindowStartupLocation.CenterOwner,
            Background = Paint("#162330"), Foreground = Paint("#E6EDF3"), FontFamily = owner.FontFamily
        };
        var content = new DockPanel { Margin = new Thickness(15) };
        var heading = new TextBlock
        {
            Text = assignment ? "选择本席下属。命令将沿编制逐级传递。" : "接管任一席位，继续当前战役和时间线。",
            Foreground = Paint("#ABBFCE"), Margin = new Thickness(0, 0, 0, 11)
        };
        DockPanel.SetDock(heading, Dock.Top);
        content.Children.Add(heading);
        var confirm = new Button
        {
            Content = assignment ? "指定受令单位" : "接管选中席位", IsEnabled = false,
            IsDefault = true, Margin = new Thickness(0, 10, 0, 0),
            Style = (Style)owner.FindResource("AccentButton")
        };
        DockPanel.SetDock(confirm, Dock.Bottom);
        content.Children.Add(confirm);
        var tree = new TreeView
        {
            Background = Paint("#1D2D3C"), BorderBrush = Paint("#384E60"),
            Foreground = Paint("#E6EDF3"), Padding = new Thickness(5), FontSize = 14
        };
        content.Children.Add(tree);
        TreeViewItem? active = null;
        int? result = null;
        tree.Items.Add(Node(root));
        dialog.Content = content;
        tree.SelectedItemChanged += (_, _) => confirm.IsEnabled = Allowed();
        tree.PreviewKeyDown += (_, e) =>
        {
            if (e.Key == Key.Enter && Allowed()) { Accept(); e.Handled = true; }
            if (e.Key == Key.Escape) { dialog.Close(); e.Handled = true; }
        };
        confirm.Click += (_, _) => Accept();
        tree.MouseDoubleClick += (_, _) => Accept();
        dialog.Loaded += (_, _) =>
        {
            if (active is null) return;
            active.IsSelected = true;
            active.BringIntoView();
        };
        dialog.ShowDialog();
        return result;

        bool Allowed() => tree.SelectedItem is TreeViewItem { Tag: int id } && (!assignment || id != root);

        void Accept()
        {
            if (!Allowed()) return;
            result = (int)((TreeViewItem)tree.SelectedItem).Tag;
            dialog.DialogResult = true;
        }

        TreeViewItem Node(int id)
        {
            var seat = Campaign.Seats[id];
            var node = new TreeViewItem
            {
                Header = $"{seat.Grade}   {seat.Name}    ·    {seat.Code}",
                Tag = id, IsExpanded = id == root || Campaign.IsWithin(id, current) || seat.Grade == "师",
                Foreground = Paint("#E6EDF3")
            };
            if (id == current) active = node;
            foreach (int child in Campaign.Children[id]) node.Items.Add(Node(child));
            return node;
        }
    }

    private static SolidColorBrush Paint(string color) => new((Color)ColorConverter.ConvertFromString(color));
}
