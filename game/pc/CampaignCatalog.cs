using System.IO;
using System.Text.Json;

namespace SilentCorridor;

internal enum FormationRole { Mechanized, Armor }
internal enum PersonnelDuty { Infantry, Armor, Recon, Command, Support }

internal readonly record struct CampaignSlot(PersonnelDuty Duty, int Personnel, int CrewOffset)
{
    internal const int TankCrew = 4;
    internal const int TanksPerPlatoon = 2;

    internal static CampaignSlot For(PersonnelDuty company, int slotInPlatoon)
    {
        if (company != PersonnelDuty.Armor) return new(company, 1, 0);
        if (slotInPlatoon >= TankCrew * TanksPerPlatoon) return new(PersonnelDuty.Support, 1, 0);
        int offset = slotInPlatoon % TankCrew;
        return new(PersonnelDuty.Armor, offset == 0 ? TankCrew : 0, offset);
    }
}

internal sealed record CampaignFormationProfile(string Id, string Label, MassSide Faction, FormationRole Role,
    string Country, string Source, PersonnelDuty[] CompanyDuties, string[] Equipment);
internal sealed record CampaignEquipment(string Id, string Label, MassSide Faction, string Category,
    string Country, string Period, string Source, bool ReferenceOnly);
internal sealed record CampaignSurface(string Id, string Label, double Movement, double Exposure = 1);

internal sealed class CampaignCatalog
{
    private static readonly Lazy<CampaignCatalog> Default = new(() => Read(GameFiles.CampaignCatalog));
    internal static CampaignCatalog Instance => Default.Value;

    private readonly CampaignFormationProfile[][] templates;
    private readonly Dictionary<string, CampaignEquipment> equipment;
    private readonly Dictionary<string, CampaignSurface> terrain;

    private CampaignCatalog(CatalogData data)
    {
        if (data.Schema != 2 || data.Formations is null || data.Equipment is null || data.Terrain is null ||
            data.Formations.Any(item => string.IsNullOrWhiteSpace(item.Id) || string.IsNullOrWhiteSpace(item.Label) ||
                !Enum.IsDefined(item.Faction) || !Enum.IsDefined(item.Role) || item.Equipment is null ||
                string.IsNullOrWhiteSpace(item.Country) || !ValidSource(item.Source) ||
                item.CompanyDuties is null || item.CompanyDuties.Length != MassRoster.CompaniesPerBattalion ||
                item.CompanyDuties.Any(duty => !Enum.IsDefined(duty))) ||
            data.Equipment.Any(item => string.IsNullOrWhiteSpace(item.Id) || string.IsNullOrWhiteSpace(item.Label) ||
                !Enum.IsDefined(item.Faction) || string.IsNullOrWhiteSpace(item.Category) || string.IsNullOrWhiteSpace(item.Country) ||
                string.IsNullOrWhiteSpace(item.Period) || !ValidSource(item.Source)) ||
            data.Terrain.Any(item => string.IsNullOrWhiteSpace(item.Id) || !double.IsFinite(item.Movement) ||
                item.Movement is < .4 or > 1.25 || !double.IsFinite(item.Exposure) || item.Exposure is < .5 or > 1) ||
            !Unique(data.Formations.Select(item => item.Id)) || !Unique(data.Equipment.Select(item => item.Id)) ||
            !Unique(data.Terrain.Select(item => item.Id)))
            throw new InvalidDataException("中欧战役配置的版本、名称或参数无效。");

        templates = Enum.GetValues<MassSide>().Select(side => data.Formations.Where(item => item.Faction == side).ToArray()).ToArray();
        equipment = data.Equipment.ToDictionary(item => item.Id, StringComparer.Ordinal);
        terrain = data.Terrain.ToDictionary(item => item.Id, StringComparer.Ordinal);
        if (templates.Any(group => group.Length == 0) ||
            data.Formations.Any(item => item.Equipment.Any(id => !equipment.TryGetValue(id, out var piece) ||
                piece.Faction != item.Faction || piece.Country != item.Country || piece.ReferenceOnly)) ||
            new[] { "open_farmland", "forest", "urban", "road", "river", "marsh", "mountain" }.Any(id => !terrain.ContainsKey(id)))
            throw new InvalidDataException("中欧战役配置缺少阵营模板、装备引用或地表项。");

        static bool ValidSource(string source) => Uri.TryCreate(source, UriKind.Absolute, out var uri) &&
            uri.Scheme == Uri.UriSchemeHttps;

        static bool Unique(IEnumerable<string> ids)
        {
            var seen = new HashSet<string>(StringComparer.Ordinal);
            return ids.All(seen.Add);
        }
    }

    internal int TemplateCount => templates.Sum(side => side.Length);
    internal int EquipmentCount => equipment.Count;
    internal int SurfaceCount => terrain.Count;

    internal CampaignFormationProfile Formation(MassSide side, int division)
    {
        var choices = templates[(int)side];
        return choices[division % choices.Length];
    }

    internal CampaignSurface Surface(string id) => terrain[id];
    internal IEnumerable<CampaignEquipment> Equipment(CampaignFormationProfile formation) =>
        formation.Equipment.Select(id => equipment[id]);

    internal static string DutyLabel(PersonnelDuty duty) => duty switch
    {
        PersonnelDuty.Infantry => "机械化步兵", PersonnelDuty.Armor => "装甲",
        PersonnelDuty.Recon => "侦察", PersonnelDuty.Command => "指挥通信", _ => "勤务保障"
    };

    private static CampaignCatalog Read(string file)
    {
        var data = JsonSerializer.Deserialize<CatalogData>(File.ReadAllText(file), OperationScenarios.Json) ??
            throw new InvalidDataException("中欧战役配置为空。");
        return new(data);
    }

    private sealed record CatalogData(int Schema, CampaignFormationProfile[] Formations,
        CampaignEquipment[] Equipment, CampaignSurface[] Terrain);
}
