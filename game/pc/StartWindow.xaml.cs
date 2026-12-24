using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media.Imaging;

namespace SilentCorridor;

public partial class StartWindow : Window
{
    private readonly IReadOnlyList<OperationScenario> scenarios;

    internal StartWindow(IReadOnlyList<OperationScenario> scenarios)
    {
        this.scenarios = scenarios;
        InitializeComponent();
        string artwork = GameFiles.BaseMap("europe-terrain.jpg");
        if (File.Exists(artwork)) Backdrop.Source = new BitmapImage(new Uri(artwork));
    }

    private async void StartCampaign(object sender, RoutedEventArgs e)
    {
        var scenario = scenarios.FirstOrDefault(item => item.Mass);
        if (scenario is null)
        {
            Status.Text = "缺少灰河走廊剧本。";
            return;
        }

        var side = Enum.Parse<MassSide>((string)((Button)sender).Tag);
        NatoButton.IsEnabled = PactButton.IsEnabled = GuideButton.IsEnabled = false;
        Status.Text = "正在载入战役地图和编制…";
        try
        {
            var (roster, simulation) = await Task.Run(() =>
            {
                TheaterMap.PreloadBaseLayers();
                return (new MassRoster(), new MassFieldSimulation(scenario, freePlay: true));
            });
            if (!IsLoaded) return;
            var window = new OperationsWindow(scenarios);
            window.OpenMassWith(new Operations(scenario), roster, simulation, side);
            Open(window);
            Status.Text = "右键拖动框选部队    ·    空格暂停或继续";
        }
        catch (Exception error)
        {
            Status.Text = $"载入失败 · {error.Message}";
        }
        finally
        {
            NatoButton.IsEnabled = PactButton.IsEnabled = GuideButton.IsEnabled = true;
        }
    }

    private void Guide_Click(object sender, RoutedEventArgs e) => OperationsWindow.FreeGuide(this);

    private void Open(Window window)
    {
        Hide();
        try
        {
            window.Owner = this;
            window.ShowDialog();
        }
        finally
        {
            if (IsLoaded) Show();
        }
    }
}
