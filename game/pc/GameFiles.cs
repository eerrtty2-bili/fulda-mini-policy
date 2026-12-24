using System.IO;

namespace SilentCorridor;

internal static class GameFiles
{
    private static string MapRoot { get; } = FindMaps();
    public static string Scenarios => Path.GetFullPath(Path.Combine(MapRoot, "..", "剧本"));
    public static string CampaignCatalog => Path.GetFullPath(Path.Combine(MapRoot, "..", "规则", "central-europe.json"));

    private static string FindMaps()
    {
        string directory = AppContext.BaseDirectory;
        string adjacent = Path.GetFullPath(Path.Combine(directory, "..", "数据", "地图"));
        return Directory.Exists(adjacent) ? adjacent : Path.Combine(directory, "数据", "地图");
    }

    public static string BaseMap(string name) => Path.Combine(MapRoot, "底图", name);
    public static string Detail(int x, int y) => Path.Combine(MapRoot, "细节瓦片", $"terrain-{x}-{y}.jpg");
    public static string Elevation(int x, int y) => Path.Combine(MapRoot, "高程", $"height-{x}-{y}.bin.gz");

    public static void CheckMaps()
    {
        foreach (string name in new[] { "world.png", "region.png", "terrain-overview.jpg" }) Require(BaseMap(name));
    }

    private static void Require(string path)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException($"找不到地图文件。请把「程序」和「数据」保留在发行版目录内。\n\n缺少文件：{path}", path);
    }
}
