namespace SilentCorridor;

internal sealed class CampaignTerrain(CampaignCatalog catalog)
{
    private const double SampleKm = .25;
    private readonly Dictionary<(int X, int Y), (CampaignSurface Surface, double Speed)> regional = [];
    private readonly CampaignSurface open = catalog.Surface("open_farmland");
    private readonly CampaignSurface roads = catalog.Surface("road");
    private readonly CampaignSurface urban = catalog.Surface("urban");
    private readonly CampaignSurface forest = catalog.Surface("forest");

    internal double Rate(Km point, TownGround? town, FormationRole role)
    {
        var (_, speed) = Regional(point);
        if (town is not null)
        {
            var surface = LocalSurface(point, town);
            double local = surface.Movement * (surface == urban && role == FormationRole.Armor ? .92 : 1);
            double blend = town.InteriorWeight(point);
            speed += (local - speed) * blend;
        }
        return speed;
    }

    internal double Exposure(Km point, TownGround? town)
    {
        var (surface, _) = Regional(point);
        return town is null ? surface.Exposure :
            surface.Exposure + (LocalSurface(point, town).Exposure - surface.Exposure) * town.InteriorWeight(point);
    }

    internal (string Surface, double Height, double? Exposure) Inspect(Km point, TownGround? town)
    {
        point = MapDistance.Wrap(point);
        if (!WorldLand.Contains(point)) return ("海域 · 陆军不可通行", 0, null);
        double exposure = Exposure(point, town);
        if (town is not null)
            return (LocalSurface(point, town).Label, town.Height(point), exposure);
        string surface = Terrain.Detailed(point) ? Regional(point).Surface.Label : "世界概略地表";
        return (surface, Terrain.InterpolatedElevation(point), exposure);
    }

    private CampaignSurface LocalSurface(Km point, TownGround town)
    {
        if (town.IsStreet(point)) return roads;
        return town.SurfaceAt(point) switch
        {
            TownSurface.Yard => urban,
            TownSurface.Grove => forest,
            _ => open
        };
    }

    private (CampaignSurface Surface, double Speed) Regional(Km point)
    {
        if (!Terrain.Detailed(point)) return (open, open.Movement);
        var cell = ((int)(point.X / SampleKm), (int)(point.Y / SampleKm));
        if (!regional.TryGetValue(cell, out var sample))
        {
            Km at = new((cell.Item1 + .5) * SampleKm, (cell.Item2 + .5) * SampleKm);
            int height = Terrain.Elevation(at);
            double slope = Terrain.Slope(at);
            double river = 104 + 11 * Math.Sin(at.Y / 25) + 4.5 * Math.Sin(at.Y / 9.5);
            double bank = Math.Abs(at.X - river);
            double basinX = (at.X - 122) / 2.85, basinY = (at.Y - 150) / 1.53;
            double basin = basinX * basinX + basinY * basinY;
            string id = bank < .24 || basin < .85 ? "river" :
                bank < 1.35 || basin < 1.25 ? "marsh" :
                height >= 610 || slope >= 12 ? "mountain" :
                height >= 415 ? "forest" : "open_farmland";

            var surface = catalog.Surface(id);
            sample = (surface, surface.Movement * (1 - Math.Min(.22, slope / 100)));
            regional.Add(cell, sample);
        }

        double edge = Math.Min(Math.Min(point.X, 200 - point.X), Math.Min(point.Y, 200 - point.Y));
        return (sample.Surface, open.Movement + (sample.Speed - open.Movement) * Math.Clamp(edge, 0, 1));
    }
}
