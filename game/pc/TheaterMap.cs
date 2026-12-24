using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

namespace SilentCorridor;

internal sealed class TileCache<TKey, TValue>(int limit) where TKey : notnull
{
    private readonly Dictionary<TKey, (TValue Value, LinkedListNode<TKey> Age)> entries = [];
    private readonly LinkedList<TKey> recent = [];

    public bool TryGet(TKey key, out TValue value)
    {
        if (entries.TryGetValue(key, out var entry))
        {
            recent.Remove(entry.Age);
            recent.AddFirst(entry.Age);
            value = entry.Value;
            return true;
        }
        value = default!;
        return false;
    }

    public void Add(TKey key, TValue value)
    {
        entries.Add(key, (value, recent.AddFirst(key)));
        if (recent.Count > limit)
        {
            entries.Remove(recent.Last!.Value);
            recent.RemoveLast();
        }
    }
}

internal readonly record struct TerrainTile(int Column, int Row, int Pixels);
internal sealed record TerrainImage(BitmapImage Image, long LoadedAt)
{
    public double Fade => Math.Clamp(Stopwatch.GetElapsedTime(LoadedAt).TotalMilliseconds / 180, 0, 1);
}

internal sealed class TerrainTileImages(Action redraw)
{
    private const int SimultaneousLoads = 2;
    private readonly TileCache<TerrainTile, TerrainImage> half = new(10);
    private readonly TileCache<TerrainTile, TerrainImage> full = new(6);
    private readonly HashSet<TerrainTile> loading = [];
    private readonly HashSet<TerrainTile> unavailable = [];

    public (TerrainImage? Image, TerrainImage? Backdrop) Request(int column, int row, bool fullResolution)
    {
        var desired = new TerrainTile(column, row, fullResolution ? Terrain.TileSamples : Terrain.TileSamples / 2);
        var fallback = desired with { Pixels = fullResolution ? Terrain.TileSamples / 2 : Terrain.TileSamples };
        bool fallbackReady = Cache(fallback).TryGet(fallback, out var lower);
        if (Cache(desired).TryGet(desired, out var image)) return (image, fallbackReady ? lower : null);
        if ((!fallbackReady || fullResolution) && loading.Count < SimultaneousLoads &&
            !unavailable.Contains(desired) && loading.Add(desired))
            _ = Load(desired);
        return (fallbackReady ? lower : null, null);
    }

    public bool HasFullResolution(int column, int row) =>
        full.TryGet(new(column, row, Terrain.TileSamples), out var image) &&
        image.Image.IsFrozen && image.Image.PixelWidth == Terrain.TileSamples;

    private TileCache<TerrainTile, TerrainImage> Cache(TerrainTile tile) => tile.Pixels == Terrain.TileSamples ? full : half;

    private async Task Load(TerrainTile tile)
    {
        try
        {
            var image = await Task.Run(() => TheaterMap.Bitmap(
                GameFiles.Detail(tile.Column, tile.Row), tile.Pixels));
            Cache(tile).Add(tile, new TerrainImage(image, Stopwatch.GetTimestamp()));
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or NotSupportedException or
            FileFormatException or System.Runtime.InteropServices.COMException)
        {
            unavailable.Add(tile);
            Debug.WriteLine(error.Message);
        }
        finally
        {
            loading.Remove(tile);
            redraw();
        }
    }
}

internal sealed class MapDetailCache<TKey, TValue>(int limit, Action redraw)
    where TKey : notnull where TValue : class
{
    private readonly TileCache<TKey, TValue> ready = new(limit);
    private readonly HashSet<TKey> failed = [];
    private bool loading;

    public TValue? Request(TKey key, Func<TValue> build)
    {
        if (ready.TryGet(key, out var detail)) return detail;
        if (!loading && !failed.Contains(key)) _ = Load(key, build);
        return null;
    }

    private async Task Load(TKey key, Func<TValue> build)
    {
        loading = true;
        try { ready.Add(key, await Task.Run(build)); }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or NotSupportedException or InvalidOperationException)
        {
            failed.Add(key);
            Debug.WriteLine(error.Message);
        }
        finally
        {
            loading = false;
            redraw();
        }
    }
}

internal static class Terrain
{
    public const int Tiles = 5;
    public const int TileSamples = 2000;
    public const int TileKm = 40;
    private static readonly TileCache<(int Column, int Row), byte[]> Elevations = new(8);
    private static readonly Dictionary<(int Column, int Row), Lazy<byte[]?>> LoadingElevations = [];
    private static readonly HashSet<(int Column, int Row)> FailedElevations = [];

    private static byte[]? ElevationTile(int column, int row)
    {
        var key = (column, row);
        Lazy<byte[]?> pending;
        lock (Elevations)
        {
            if (Elevations.TryGet(key, out var cached)) return cached;
            if (FailedElevations.Contains(key)) return null;
            if (!LoadingElevations.TryGetValue(key, out pending!))
                LoadingElevations.Add(key, pending = new(() => ReadTile(column, row)));
        }
        var heights = pending.Value;
        lock (Elevations)
        {
            if (LoadingElevations.TryGetValue(key, out var current) && current == pending)
            {
                LoadingElevations.Remove(key);
                if (heights is not null) Elevations.Add(key, heights);
                else FailedElevations.Add(key);
            }
        }
        return heights;
    }

    private static byte[]? ReadTile(int column, int row, byte[]? buffer = null)
    {
        try
        {
            using var stream = File.OpenRead(GameFiles.Elevation(column, row));
            using var compressed = new GZipStream(stream, CompressionMode.Decompress);
            var heights = buffer ?? new byte[TileSamples * TileSamples * 2];
            compressed.ReadExactly(heights);
            return heights;
        }
        catch (Exception error) when (error is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            Debug.WriteLine($"Elevation {column}/{row}: {error.Message}");
            return null;
        }
    }

    public static bool Detailed(Km at) => at.X is >= 0 and < 200 && at.Y is >= 0 and < 200;

    public static int Elevation(Km at)
    {
        if (!Detailed(at)) return CoarseHeight(at);
        int x = (int)(at.X * TileSamples / TileKm), y = (int)(at.Y * TileSamples / TileKm);
        return Sample(x, y);
    }

    private static int Sample(int x, int y)
    {
        var heights = ElevationTile(x / TileSamples, y / TileSamples);
        return heights is null ? CoarseHeight(new(x * (double)TileKm / TileSamples, y * (double)TileKm / TileSamples)) :
            SampleTile(heights, x % TileSamples, y % TileSamples);
    }

    private static int SampleTile(byte[] heights, int x, int y)
    {
        int index = (y * TileSamples + x) * 2;
        return heights[index] | heights[index + 1] << 8;
    }

    private static int CoarseHeight(Km at) =>
        180 + (int)(65 * Math.Sin(at.X / 63 + at.Y / 90) + 40 * Math.Sin(at.Y / 38 - at.X / 129));

    public static double InterpolatedElevation(Km at)
    {
        if (!Detailed(at)) return CoarseHeight(at);
        const int last = Tiles * TileSamples - 1;
        double px = Math.Min(last, at.X * TileSamples / TileKm), py = Math.Min(last, at.Y * TileSamples / TileKm);
        int x = (int)px, y = (int)py;
        int right = Math.Min(last, x + 1), bottom = Math.Min(last, y + 1);
        double tx = px - x, ty = py - y;
        return (Sample(x, y) * (1 - tx) + Sample(right, y) * tx) * (1 - ty) +
            (Sample(x, bottom) * (1 - tx) + Sample(right, bottom) * tx) * ty;
    }

    // A full overview touches every tile once. Keep it out of the working set used by the simulation.
    internal static Func<Km, double> OverviewSampler()
    {
        const int step = 25, width = TileSamples / step;
        var grid = new int[Tiles * width + 1, Tiles * width + 1];
        var scratch = new byte[TileSamples * TileSamples * 2];
        for (int row = 0; row < Tiles; row++)
        for (int col = 0; col < Tiles; col++)
        {
            var tile = ReadTile(col, row, scratch);
            for (int y = 0; y < width + (row == Tiles - 1 ? 1 : 0); y++)
            for (int x = 0; x < width + (col == Tiles - 1 ? 1 : 0); x++)
            {
                int i = col * width + x, j = row * width + y;
                grid[i, j] = tile is null ? CoarseHeight(new(i * .5, j * .5)) :
                    SampleTile(tile, Math.Min(TileSamples - 1, x * step), Math.Min(TileSamples - 1, y * step));
            }
        }
        return point => grid[(int)Math.Round(point.X * 2), (int)Math.Round(point.Y * 2)];
    }

    internal static Func<Km, double> ContourSampler(int column, int row)
    {
        var heights = ElevationTile(column, row);
        if (heights is null) return point => CoarseHeight(point);
        return point =>
        {
            int x = (int)Math.Round((point.X - column * TileKm) * TileSamples / TileKm);
            int y = (int)Math.Round((point.Y - row * TileKm) * TileSamples / TileKm);
            if (x is >= 0 and < TileSamples && y is >= 0 and < TileSamples) return SampleTile(heights, x, y);
            return Sample(Math.Clamp(column * TileSamples + x, 0, Tiles * TileSamples - 1),
                Math.Clamp(row * TileSamples + y, 0, Tiles * TileSamples - 1));
        };
    }

    public static double Slope(Km at)
    {
        double sample = Detailed(at) ? .08 : 1.0;
        double minX = Detailed(at) ? Math.Max(0, at.X - sample) : at.X - sample;
        double maxX = Detailed(at) ? Math.Min(199.999, at.X + sample) : at.X + sample;
        double minY = Detailed(at) ? Math.Max(0, at.Y - sample) : at.Y - sample;
        double maxY = Detailed(at) ? Math.Min(199.999, at.Y + sample) : at.Y + sample;
        double dx = (Elevation(at with { X = maxX }) - Elevation(at with { X = minX })) / Math.Max(1, (maxX - minX) * 1000);
        double dy = (Elevation(at with { Y = maxY }) - Elevation(at with { Y = minY })) / Math.Max(1, (maxY - minY) * 1000);
        return Math.Atan(Math.Sqrt(dx * dx + dy * dy)) * 180 / Math.PI;
    }

    public static double Movement(Km from, Km toward) =>
        Math.Max(.72, 1 - Slope(from.Approach(toward, Math.Min(.5, 5 / Math.Max(1, from.Distance(toward))))) * .014);
}

internal enum MapAllegiance { Nato, WarsawPact, Contested }
internal enum UnitSymbol { Infantry, Armor, Headquarters, Recon, Support }

internal sealed record MapObjective(string Code, string Name, Km Position, IReadOnlyList<Km> Outline, string Status, MapAllegiance Allegiance);
internal sealed record MapFormation(int? Id, string Name, string Grade, Km Position, int Depth, MapAllegiance Allegiance,
    UnitSymbol Symbol, int? Sector = null, bool InContact = false, int Men = 0, bool LastKnown = false);
internal sealed record TownMapUnit(int? Id, Km Position, bool Soldier, bool Selected, bool Opposing, string Name,
    IReadOnlyList<Km>? Route, int? Target, int Resolve);
internal sealed record TownMapCommand(Km Position, bool Append, TownMapUnit? Contact = null);
internal sealed record MassMapSoldier(int Id, Km Position, MapAllegiance Side, UnitSymbol Symbol, bool Selected = false,
    int Battalion = 0, int Company = 0, int Platoon = 0, int Squad = 0);

internal sealed partial class TheaterMap : FrameworkElement
{
    private static readonly Lazy<BitmapImage> theaterOverview = new(() => Bitmap(GameFiles.BaseMap("terrain-overview.jpg")));
    private static readonly Lazy<BitmapImage> regionalOverview = new(() => Bitmap(GameFiles.BaseMap("region.png")));
    private readonly BitmapImage terrain = theaterOverview.Value;
    private readonly TerrainTileImages terrainTiles;
    private readonly BitmapImage world = WorldLand.Map;
    private readonly BitmapImage region = regionalOverview.Value;
    private static readonly Lazy<BitmapImage> regionalAtlas = new(() =>
    {
        try { return Bitmap(GameFiles.BaseMap("central-europe-atlas.jpg")); }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or NotSupportedException or
            FileFormatException or System.Runtime.InteropServices.COMException)
        {
            Debug.WriteLine(error.Message);
            return regionalOverview.Value;
        }
    });
    private readonly MapDetailCache<(string Town, int Pixels), BitmapSource> townSurfaces;
    private readonly Dictionary<string, SolidColorBrush> colors = [];
    private readonly Dictionary<(string Color, double Width), Pen> pens = [];
    private readonly Dictionary<(string Value, double Size, string Color, bool Numbers, double Dpi), DrawingGroup> labels = [];
    private readonly Dictionary<(string Name, string Grade, MapAllegiance Side, UnitSymbol Symbol, bool Current, bool Caption, double Dpi), DrawingGroup> formationSymbols = [];
    private readonly Typeface font = new(new FontFamily("Microsoft YaHei UI"), FontStyles.Normal, FontWeights.Medium, FontStretches.Normal);
    private readonly Typeface mono = new(new FontFamily("Cascadia Mono, Consolas"), FontStyles.Normal, FontWeights.SemiBold, FontStretches.Normal);
    private Point? down;
    private Point last;
    private bool moved;
    private Km center = new(103, 100);
    private double scale = 1;
    private static readonly Km WorldTopLeft = MapDistance.WorldTopLeft;
    private static readonly Km WorldBottomRight = MapDistance.WorldBottomRight;
    private readonly DispatcherTimer animation = new() { Interval = TimeSpan.FromMilliseconds(16) };
    private readonly DispatcherTimer tileAnimation = new() { Interval = TimeSpan.FromMilliseconds(16) };
    private readonly Stopwatch animationTime = new();
    private Km startCenter;
    private Km targetCenter;
    private double startScale;
    private double targetScale;
    private double duration;
    private int lastFrameBand = -1;
    private double lastGridSpacing = -1;
    private TownLayout? nearbyTown;
    private bool framed;
    private bool awaitInitialFrame = true;
    private bool fadingTiles;
    private const double MaxScale = 20000;
    private sealed record TownMotion(Km Previous, Km Position, long Started);
    private readonly Dictionary<int, TownMotion> townMotions = [];
    private string? drawingTown;
    private readonly Km[][] roads =
    [
        [new(0,96),new(24,91),new(54,92),new(79,101),new(102,96),new(116,93),new(144,100),new(166,98),new(200,88)],
        [new(62,0),new(70,28),new(57,55),new(64,73),new(54,92),new(75,129),new(64,158),new(52,185),new(53,200)],
        [new(64,73),new(82,61),new(105,66),new(119,70),new(137,65),new(159,59),new(188,61),new(200,65)],
        [new(75,129),new(90,125),new(98,132),new(118,129),new(142,135),new(163,141),new(181,133),new(200,135)],
        [new(129,0),new(124,27),new(130,43),new(137,65),new(116,93),new(121,106),new(118,129),new(134,159),new(152,180),new(150,200)]
    ];
    private readonly Dictionary<string, DrawingGroup> townDrawings = [];
    private readonly MapDetailCache<string, DrawingGroup> townContours;
    private readonly MapDetailCache<(int Column, int Row, int Chunk), DrawingGroup> detailedContours;
    private DrawingGroup? theaterContours;
    private readonly Dictionary<(bool Hostile, UnitSymbol Symbol), DrawingGroup> massSoldierGlyphs = [];
    private bool requestedTheaterContours;

    public Campaign State { get; set; } = Campaign.Create(0);
    public int Selected { get; set; }
    public int? CommandFormation { get; set; }
    public bool Global => scale * 200 < 95;
    public bool TownDetail => Scale >= 620;
    public bool TownApproach => Scale >= 420;
    public bool ChooseTownDestination { get; set; }
    public bool ContoursVisible { get; set; } = true;
    public TownLayout? FocusTown { get; set; }
    public IReadOnlyList<TownMapUnit> TownUnits { get; private set; } = [];

    public void SetTownUnits(IReadOnlyList<TownMapUnit> units)
    {
        if (drawingTown != FocusTown?.Id)
        {
            townMotions.Clear();
            drawingTown = FocusTown?.Id;
        }
        foreach (var unit in units)
        {
            if (unit.Id is not int id) continue;
            if (!townMotions.TryGetValue(id, out var motion))
                townMotions[id] = new(unit.Position, unit.Position, Stopwatch.GetTimestamp());
            else if (motion.Position != unit.Position)
                townMotions[id] = new(TownScreenPosition(unit with { Position = motion.Position }), unit.Position, Stopwatch.GetTimestamp());
        }
        TownUnits = units;
    }

    private Km TownScreenPosition(TownMapUnit unit)
    {
        if (unit.Id is not int id || !townMotions.TryGetValue(id, out var motion) || motion.Previous == motion.Position)
            return unit.Position;
        double progress = Math.Min(1, Stopwatch.GetElapsedTime(motion.Started).TotalMilliseconds / 185);
        if (progress < 1) fadingTiles = true;
        return motion.Previous.Approach(motion.Position, progress);
    }
    public Km CameraCenter => MapDistance.Wrap(center);
    public double ViewScale => Scale;
    internal IReadOnlyList<MassMapSoldier> MassSoldiers { get; private set; } = [];
    private IReadOnlyList<MassMapSoldier> outgoingSoldiers = [];
    private IReadOnlyList<MapFormation> outgoingFormations = [];
    private string? shownMassGrade;
    private long massZoomTransition;
    private const double MassFadeSeconds = .15;

    internal void ResetMassSymbols()
    {
        shownMassGrade = null;
        outgoingFormations = [];
        outgoingSoldiers = [];
        massZoomTransition = 0;
        MassSoldiers = [];
    }

    internal void SetMassSymbols(IEnumerable<MapFormation> formations, IReadOnlyList<MassMapSoldier> soldiers)
    {
        string grade = FieldGrade;
        if (shownMassGrade is not null && shownMassGrade != grade)
        {
            outgoingFormations = rosterFormations.Concat(fieldContacts).ToArray();
            outgoingSoldiers = MassSoldiers;
            massZoomTransition = Stopwatch.GetTimestamp();
        }
        shownMassGrade = grade;
        SetFormations(formations);
        MassSoldiers = soldiers;
    }
    public TownLayout? NearbyTown => nearbyTown;
    public bool GridVisible { get; set; } = true;
    public Km? Waypoint { get; set; }
    public Km? UnitDestination { get; set; }
    internal bool FreeMap { get; set; }
    internal bool SitePicking { get; set; }
    internal event Action<Km>? SitePicked;
    public bool IsReview { get; set; }
    public bool SelectPosition { get; set; }
    public IReadOnlyList<MapObjective>? Objectives { get; set; }
    private readonly MapFormation[][] formationLevels = [[], [], [], [], [], [], [], []];
    private MapFormation[] sharedFormations = [];
    private MapFormation[] fieldContacts = [];
    private MapFormation[] rosterFormations = [];
    private MapFormation? orderedFormation;
    public bool DirectOrders { get; set; }
    public string? DisplayGrade { get; set; }
    public bool ShowEnemyCoverage { get; set; } = true;
    public bool MassLayers { get; set; }
    public MapAllegiance MassFriendlySide { get; set; } = MapAllegiance.Nato;
    private MapAllegiance FriendlySide => MassLayers ? MassFriendlySide : MapAllegiance.Nato;
    private MapAllegiance EnemySide => FriendlySide == MapAllegiance.Nato ? MapAllegiance.WarsawPact : MapAllegiance.Nato;
    public string MassGrade => Scale switch
    {
        < 1.8 => "集团军群", < 4.5 when !FreeMap || Scale < 2.2 => "军", < 10 => "师", < 26 => "旅", < 75 => "营",
        < 230 => "连", < 580 => "排", < 1600 => "班", _ => "员"
    };
    internal HashSet<int> PartialFormations { get; set; } = [];
    public HashSet<int> HighlightFormations { get; set; } = [];
    public Km? MassSelection { get; set; }
    public string? MassSelectionName { get; set; }
    public int? MassSelectionEntity { get; set; }
    public bool ShowLegend { get; set; }
    public bool PlottingPlan { get; set; }
    public IReadOnlyList<Km[]> DraftPlanRoutes { get; set; } = [];
    public IReadOnlyList<(Km Start, Km End)> ContactFront { get; set; } = [];
    private int lastFieldLayer = -1;
    private static readonly string[] FieldGrades = ["军", "师", "旅团", "营", "连", "排", "班", "员"];
    private static int GradeIndex(string grade) => grade is "旅" or "团" ? 2 : grade == "集团军群" ? 8 : Array.IndexOf(FieldGrades, grade);
    private int AutomaticFieldLayer
    {
        get
        {
            int layer = Scale switch
            {
                >= 2200 => 7, >= 660 => 6, >= 260 => 5, >= 95 => 4,
                >= 30 => 3, >= 9.5 => 2, >= 3.6 => 1, _ => 0
            };
            int root = rosterFormations.FirstOrDefault(formation => formation.Depth == 0) is { } formation
                ? GradeIndex(formation.Grade) : 0;
            return Math.Max(root, layer);
        }
    }
    public string FieldGrade => MassLayers
        ? DisplayGrade == "员" && Scale < 580 ? MassGrade : DisplayGrade ?? MassGrade
        : Scale >= 5200 ? "员" : DisplayGrade ?? FieldGrades[AutomaticFieldLayer];
    public IReadOnlyList<Km> CommandRoute { get; set; } = [];
    public IReadOnlyList<Km> CommandWaypoints { get; set; } = [];
    public Km? CommandRouteOrigin { get; set; }
    public Km? MassOrderOrigin { get; set; }
    public Km? MassOrderTarget { get; set; }
    private Km[] coverageCenters = [];
    private RangeArc[] coverageArcs = [];
    private Km[] enemyCoverageCenters = [];
    private RangeArc[] enemyCoverageArcs = [];

    public void SetCommandCoverage(IEnumerable<Km> members)
    {
        var centers = members.ToArray();
        if (coverageCenters.SequenceEqual(centers)) return;
        coverageCenters = centers;
        coverageArcs = [];
    }

    public void SetEnemyCoverage(IEnumerable<Km> members)
    {
        var centers = members.ToArray();
        if (enemyCoverageCenters.SequenceEqual(centers)) return;
        enemyCoverageCenters = centers;
        enemyCoverageArcs = [];
    }

    public void ShowPersonnel(Km position) => MoveCamera(position, MaxScale, true);
    private static readonly double[] FormationScales = [0, 1.5, 5, 12, 27, 58, 126, 260];
    private int deepestFormation;
    public void SetFormations(IEnumerable<MapFormation> formations)
    {
        var entries = formations.ToArray();
        fieldContacts = DirectOrders ? entries.Where(formation => formation.Allegiance == EnemySide).ToArray() : [];
        rosterFormations = DirectOrders ? entries.Where(formation => formation.Allegiance == FriendlySide).ToArray() : [];
        orderedFormation = DirectOrders && CommandFormation.HasValue ? entries.FirstOrDefault(formation => formation.Id == CommandFormation) : null;
        if (MassLayers) return;
        sharedFormations = entries.Where(formation => formation.Allegiance == MapAllegiance.WarsawPact
            ? !DirectOrders : formation.Depth == 0).ToArray();
        var friendlySubordinates = entries.Where(formation => formation.Depth > 0 && formation.Allegiance == MapAllegiance.Nato).ToArray();
        for (int depth = 0; depth < formationLevels.Length; depth++)
            formationLevels[depth] = friendlySubordinates.Where(formation => formation.Depth == depth).ToArray();
        deepestFormation = Array.FindLastIndex(formationLevels, list => list.Length > 0);
    }

    public bool Measuring { get; private set; }
    private Km? measureStart;
    private Km? measureEnd;
    public event Action<int>? SelectSite;
    public event Action<Km>? Plot;
    public event Action<Km>? Inspect;
    public event Action? OpenTheater;
    public event Action? ScaleBandChanged;
    public event Action<int>? SelectUnit;
    public event Action<int>? MassSoldierSelected;
    public event Action<int>? MassSoldierCommand;
    public event Action? CameraChanged;
    public event Action<IReadOnlyList<MapFormation>>? ChooseFormation;
    public event Action<int>? SelectTownUnit;
    public event Action<TownMapCommand>? TownCommand;
    public event Action<MapFormation>? FormationCommand;
    public event Action<Km, bool>? FieldWaypoint;
    public event Action<MapFormation>? InspectFormation;
    public event Action<string>? MeasurementChanged;

    public TheaterMap()
    {
        terrainTiles = new(Redraw);
        townSurfaces = new(6, Redraw);
        townContours = new(6, Redraw);
        detailedContours = new(12, Redraw);
        animation.Tick += (_, _) => UpdateCamera();
        tileAnimation.Tick += (_, _) => InvalidateVisual();
        Unloaded += (_, _) => { animation.Stop(); tileAnimation.Stop(); };
        SizeChanged += (_, _) =>
        {
            if (!awaitInitialFrame || ActualWidth < 5 || ActualHeight < 5) return;
            awaitInitialFrame = false;
            if (Objectives is null) Frame(false, false);
            else FrameObjectives(false);
        };

        void Redraw()
        {
            if (IsLoaded) InvalidateVisual();
        }
    }

    public static string GeoLabel(Km at)
    {
        var (lat, lon) = MapDistance.Coordinates(at);
        return $"{(lat >= 0 ? "北" : "南")}纬 {Math.Abs(lat):F2}° / {(lon >= 0 ? "东" : "西")}经 {Math.Abs(lon):F2}°";
    }

    internal static BitmapImage Bitmap(string path, int decodeWidth = 0)
    {
        using var stream = File.OpenRead(path);
        var img = new BitmapImage();
        img.BeginInit();
        img.CacheOption = BitmapCacheOption.OnLoad;
        if (decodeWidth > 0) img.DecodePixelWidth = decodeWidth;
        img.StreamSource = stream;
        img.EndInit();
        img.Freeze();
        return img;
    }

    internal static void PreloadBaseLayers()
    {
        _ = theaterOverview.Value;
        _ = regionalAtlas.Value;
        _ = WorldLand.Map;
    }

    private double Zoom => Scale / TheaterScale;
    private double TheaterScale => Math.Max(.1, Math.Min(ActualWidth, ActualHeight) / 200);
    private double WorldScale => Math.Max(.0005, Math.Min(
        (ActualWidth - 40) / (WorldBottomRight.X - WorldTopLeft.X),
        (ActualHeight - 40) / (WorldBottomRight.Y - WorldTopLeft.Y)));
    private double Scale => scale;
    private Point ScreenRaw(Km p) => new(ActualWidth / 2 + (p.X - center.X) * Scale, ActualHeight / 2 + (p.Y - center.Y) * Scale);
    private Point Screen(Km p) => ScreenRaw(MapDistance.NearestCopy(p, center));
    private Km GroundRaw(Point p) => new(center.X + (p.X - ActualWidth / 2) / Scale, center.Y + (p.Y - ActualHeight / 2) / Scale);
    private Km Ground(Point p) => MapDistance.Wrap(GroundRaw(p));

    public void Frame(bool seat, bool animate = true)
    {
        if (ActualWidth < 5 || ActualHeight < 5) return;
        var focus = new Km(100, 100);
        double nextScale = TheaterScale;
        if (seat && Campaign.Seats[State.Seat].Branch >= 0)
        {
            var home = State.KnownUnitPosition(State.Seat, State.Seat);
            var site = Campaign.Sites[Campaign.Seats[State.Seat].Branch].Position;
            var positions = Campaign.Children[State.Seat].Select(id => State.KnownUnitPosition(State.Seat, id))
                .Append(home).Append(site).ToArray();
            double minX = positions.Min(p => p.X), maxX = positions.Max(p => p.X);
            double minY = positions.Min(p => p.Y), maxY = positions.Max(p => p.Y);
            focus = new((minX + maxX) / 2, (minY + maxY) / 2);
            nextScale = Math.Min(ActualWidth / Math.Max(40, maxX - minX + 30), ActualHeight / Math.Max(40, maxY - minY + 30));
        }
        MoveCamera(focus, nextScale, animate);
    }

    public void ShowWorld() => MoveCamera(WorldTopLeft.Approach(WorldBottomRight, .5), WorldScale, true);

    public void FrameTown(TownLayout town, bool animate = true) =>
        MoveCamera(town.Center, Math.Clamp(Math.Min(ActualWidth * 1000 / (town.LengthMeters + 195),
            ActualHeight * 1000 / (town.WidthMeters + 210)), 720, MaxScale), animate);

    public void FrameEncounter(TownLayout town, Km formation, bool animate)
    {
        if (formation.Distance(town.Center) > 1)
        {
            FrameTown(town, animate);
            return;
        }
        double left = Math.Min(town.Center.X - .30, formation.X - .15);
        double right = Math.Max(town.Center.X + .30, formation.X + .15);
        double top = Math.Min(town.Center.Y - .20, formation.Y - .15);
        double bottom = Math.Max(town.Center.Y + .20, formation.Y + .15);
        MoveCamera(new((left + right) / 2, (top + bottom) / 2),
            Math.Clamp(Math.Min(ActualWidth / (right - left), ActualHeight / (bottom - top)), 620, MaxScale), animate);
    }

    public void CenterOn(Km location, double pixelsPerKm) => MoveCamera(location, pixelsPerKm, true);

    public void FrameObjectives(bool animate = true, Km? around = null, double zoom = 1)
    {
        if (FreeMap) { Frame(false, animate); return; }
        if (ActualWidth < 5 || ActualHeight < 5 || Objectives is not { Count: > 0 } areas) return;
        var edges = areas.SelectMany(area => area.Outline).ToArray();
        double left = Math.Min(15, edges.Min(point => point.X));
        double right = Math.Max(183, edges.Max(point => point.X));
        double top = edges.Min(point => point.Y) - 12;
        double bottom = edges.Max(point => point.Y) + 12;
        MoveCamera(around ?? new((left + right) / 2, (top + bottom) / 2),
            Math.Min(ActualWidth / (right - left), ActualHeight / (bottom - top)) * zoom, animate);
    }

    public void Magnify(double factor) => ZoomAt(factor, new(ActualWidth / 2, ActualHeight / 2));

    private void ZoomAt(double factor, Point anchor)
    {
        var previousCenter = animation.IsEnabled ? targetCenter : center;
        double previousScale = animation.IsEnabled ? targetScale : scale;
        double next = Math.Clamp(previousScale * factor, WorldScale, MaxScale);
        double delta = 1 / previousScale - 1 / next;
        var offset = anchor - new Point(ActualWidth / 2, ActualHeight / 2);
        MoveCamera(new(previousCenter.X + offset.X * delta, previousCenter.Y + offset.Y * delta), next, true, 150);
    }

    private static Km Bounded(Km position) => new(position.X,
        Math.Clamp(position.Y, WorldTopLeft.Y, WorldBottomRight.Y));

    private void MoveCamera(Km to, double nextScale, bool animate, double? durationMs = null)
    {
        to = MapDistance.NearestCopy(to, center);
        if (!framed || !animate)
        {
            framed = true;
            animation.Stop();
            center = Bounded(to);
            scale = nextScale;
            Redraw();
            return;
        }
        startCenter = center;
        startScale = scale;
        targetCenter = Bounded(to);
        targetScale = nextScale;
        duration = durationMs ?? Math.Clamp(270 + 85 * Math.Abs(Math.Log(targetScale / startScale)), 270, 750);
        animationTime.Restart();
        animation.Start();
    }

    private void UpdateCamera()
    {
        double t = Math.Min(1, animationTime.Elapsed.TotalMilliseconds / duration);
        double progress = t * t * (3 - 2 * t);
        scale = startScale * Math.Pow(targetScale / startScale, progress);
        double range = 1 / startScale - 1 / targetScale;
        double panProgress = Math.Abs(range) < 1e-8 ? progress : (1 / startScale - 1 / scale) / range;
        center = startCenter.Approach(targetCenter, Math.Clamp(panProgress, 0, 1));
        if (t >= 1) animation.Stop();
        Redraw();
    }

    private void Redraw()
    {
        int band = Global ? 0 : TownDetail ? 4 : Scale >= 420 ? 3 : Zoom < 1 ? 1 : 2;
        TownLayout? closest = null;
        if (TownApproach)
        {
            var at = CameraCenter;
            var candidate = TownLayouts.Nearest(at);
            if (candidate.Center.Distance(at) <= .65) closest = candidate;
        }
        double grid = TownApproach ? GridSpacing : -1;
        int fieldLayer = DirectOrders ? GradeIndex(FieldGrade) : -1;
        if (lastFrameBand != band || nearbyTown != closest || lastGridSpacing != grid || lastFieldLayer != fieldLayer)
        {
            lastFrameBand = band;
            lastFieldLayer = fieldLayer;
            nearbyTown = closest;
            lastGridSpacing = grid;
            ScaleBandChanged?.Invoke();
        }
        CameraChanged?.Invoke();
        preview?.InvalidateVisual();
        InvalidateVisual();
    }

    protected override void OnMouseWheel(MouseWheelEventArgs e)
    {
        if (boxStart.HasValue) { e.Handled = true; return; }
        ZoomAt(Math.Pow(1.38, e.Delta / 120.0), e.GetPosition(this));
        e.Handled = true;
    }

    protected override void OnMouseLeftButtonDown(MouseButtonEventArgs e)
    {
        animation.Stop();
        if (CancelBox()) { e.Handled = true; return; }
        HidePreview();
        down = last = e.GetPosition(this);
        moved = false;
        CaptureMouse();
        e.Handled = true;
    }

    protected override void OnMouseMove(MouseEventArgs e)
    {
        if (boxStart.HasValue)
        {
            if (e.RightButton == MouseButtonState.Pressed) MoveBox(e.GetPosition(this));
            else CancelBox();
            e.Handled = true;
            return;
        }
        if (ChainRoute) PreviewRouteAt(e.GetPosition(this));
        if (down is not Point start || e.LeftButton != MouseButtonState.Pressed) return;
        var now = e.GetPosition(this);
        if ((now - start).Length > 4 || moved)
        {
            center = Bounded(new(center.X + (last.X - now.X) / Scale, center.Y + (last.Y - now.Y) / Scale));
            Redraw();
            last = now;
            moved = true;
            Cursor = Cursors.SizeAll;
        }
    }

    protected override void OnMouseLeftButtonUp(MouseButtonEventArgs e)
    {
        if (down is null) return;
        down = null;
        ReleaseMouseCapture();
        Cursor = SelectPosition || Measuring || ChainRoute || SitePicking ? Cursors.Cross : Cursors.Arrow;
        var point = e.GetPosition(this);
        if (moved) return;
        if (SitePicking && FreeMap)
        {
            if (new Rect(RenderSize).Contains(point)) SitePicked?.Invoke(Ground(point));
            return;
        }
        if (Measuring)
        {
            MeasureAt(point);
            return;
        }
        if (!DirectOrders && TownDetail && FocusTown is not null && NearbyTown?.Id == FocusTown.Id)
        {
            if (ChooseTownDestination)
            {
                TownCommand?.Invoke(new(Ground(point), false));
                return;
            }
            var local = TownHit(point, false);
            if (local?.Id is int townUnit)
            {
                SelectTownUnit?.Invoke(townUnit);
                return;
            }
            Inspect?.Invoke(Ground(point));
            return;
        }
        if (SelectPosition)
        {
            Mark(point);
            Inspect?.Invoke(Ground(point));
            return;
        }
        if (!MassLayers && Global && MapDistance.NearestCopy(Ground(point), new(100, 100)).Distance(new(100, 100)) * Scale <= 26)
        {
            OpenTheater?.Invoke();
            return;
        }
        if ((!Global || MassLayers) && Objectives is { } areas)
        {
            Km ground = Ground(point);
            int match = Enumerable.Range(0, areas.Count)
                .Where(index => (ObjectivePoint(areas[index]) - point).Length <= 15 ||
                    FreeMap && new Rect(ObjectivePoint(areas[index]) - new Vector(9,12),new Size(89, index == Selected ? 40 : 24)).Contains(point) ||
                    TownGround.Contains(areas[index].Outline, ground))
                .OrderBy(index => ground.Distance(areas[index].Position)).FirstOrDefault(-1);
            if (InspectReports(point, false)) return;
            if (MassLayers && MassSoldierHit(point, FriendlySide) is { } soldier)
            {
                MassSoldierSelected?.Invoke(soldier.Id);
                return;
            }
            if (DirectOrders && SelectAt(point)) return;
            if (InspectReports(point, true)) return;
            var unit = FormationHit(point, DirectOrders ? EnemySide : null);
            if (unit is { Id: int id, Allegiance: MapAllegiance.Nato })
            {
                SelectUnit?.Invoke(id);
                return;
            }
            if (unit is not null)
            {
                InspectFormation?.Invoke(unit);
                return;
            }
            else if (match >= 0) SelectSite?.Invoke(match);
        }
        else if (!Global)
        {
            bool siteHit = false;
            for (int i = 0; i < Campaign.Sites.Length; i++)
                if ((Screen(Campaign.Sites[i].Position) - point).Length < 17)
                {
                    SelectSite?.Invoke(i);
                    siteHit = true;
                    break;
                }
            if (!siteHit)
            {
                var hit = VisibleUnits().Where(unit => unit.Opacity >= .45)
                    .Select(unit => (unit.Id, Distance: (Screen(State.KnownUnitPosition(State.Seat, unit.Id)) - point).Length))
                    .Where(unit => unit.Distance < 15).OrderBy(unit => unit.Distance).ToArray();
                if (hit.Length > 0) SelectUnit?.Invoke(hit[0].Id);
            }
        }
        var at = Ground(point);
        Inspect?.Invoke(at);
    }

    protected override void OnLostMouseCapture(MouseEventArgs e)
    {
        down = null;
        Cursor = SelectPosition || Measuring || ChainRoute || SitePicking ? Cursors.Cross : Cursors.Arrow;
        ResetBox();
        base.OnLostMouseCapture(e);
    }

    protected override void OnMouseRightButtonUp(MouseButtonEventArgs e)
    {
        var point = e.GetPosition(this);
        if (DirectOrders && BoxSelected is not null)
        {
            FinishBox(point, Keyboard.Modifiers.HasFlag(ModifierKeys.Shift));
            e.Handled = true;
            return;
        }
        if (!Measuring && DirectOrders)
            OrderAt(point, Keyboard.Modifiers.HasFlag(ModifierKeys.Shift));
        else if (!Measuring && TownDetail && FocusTown is not null && NearbyTown?.Id == FocusTown.Id)
            CommandAt(point, Keyboard.Modifiers.HasFlag(ModifierKeys.Shift));
        else if (!Measuring && Objectives is not null && VisibleFormations()
            .Where(formation => formation.Allegiance == MapAllegiance.WarsawPact)
            .MinBy(formation => (Screen(formation.Position) - point).Length) is MapFormation opponent &&
            (Screen(opponent.Position) - point).Length <= 15)
            FormationCommand?.Invoke(opponent);
        else if (!Measuring) Mark(point);
        e.Handled = true;
    }

    internal void Mark(Point viewportPoint)
    {
        if (!IsReview && Ground(viewportPoint) is var at && at == Bounded(at)) Plot?.Invoke(at);
    }

    internal void CommandAt(Point point, bool append) =>
        TownCommand?.Invoke(new(Ground(point), append, TownHit(point, true)));

    private double MassSoldierGlyphScale => Math.Clamp(Scale / 5200, .31, .86);

    private MassMapSoldier? MassSoldierHit(Point point, MapAllegiance side)
    {
        MassMapSoldier? best = null;
        double limit = Math.Max(5, 10 * MassSoldierGlyphScale);
        double nearestSquared = limit * limit;
        foreach (var soldier in MassSoldiers)
        {
            if (soldier.Side != side) continue;
            double distanceSquared = (Screen(soldier.Position) - point).LengthSquared;
            if (distanceSquared >= nearestSquared) continue;
            nearestSquared = distanceSquared;
            best = soldier;
        }
        return best;
    }

    internal void OrderAt(Point point, bool append)
    {
        if (!PlottingPlan && !append && !ChainRoute)
        {
            if (MassLayers && MassSoldierHit(point, EnemySide) is { } soldier)
            {
                MassSoldierCommand?.Invoke(soldier.Id);
                return;
            }
            if (FormationHit(point, EnemySide) is MapFormation enemy)
            {
                FormationCommand?.Invoke(enemy);
                return;
            }
            if (!MassLayers && ObjectiveHit(point) is int sector && sector >= 0)
            {
                var contact = VisibleFormations().FirstOrDefault(formation => formation.Allegiance == MapAllegiance.WarsawPact &&
                    formation.Sector == sector && !formation.Id.HasValue);
                contact ??= new MapFormation(null, Objectives![sector].Name, "区域", Objectives[sector].Position, 0,
                    MapAllegiance.WarsawPact, UnitSymbol.Infantry, sector);
                FormationCommand?.Invoke(contact);
                return;
            }
        }
        FieldWaypoint?.Invoke(Ground(point), append || ChainRoute && (CommandWaypoints.Count > 0 || PendingWaypoints.Count > 0));
    }

    private int ObjectiveHit(Point point)
    {
        if (Objectives is null) return -1;
        for (int index = 0; index < Objectives.Count; index++)
        {
            MapObjective area = Objectives[index];
            Point marker = ObjectivePoint(area);
            if ((marker - point).Length <= 17) return index;
            var label = new FormattedText(area.Name, CultureInfo.GetCultureInfo("zh-CN"), FlowDirection.LeftToRight,
                font, 13, Brushes.White, VisualTreeHelper.GetDpi(this).PixelsPerDip);
            var bounds = new Rect(marker + new Vector(14, -12), new Size(label.Width, label.Height));
            bounds.Inflate(2, 2);
            if (bounds.Contains(point)) return index;
        }
        return -1;
    }

    private MapFormation? FormationHit(Point point, MapAllegiance? side) => VisibleFormations()
        .Where(formation => side is null || formation.Allegiance == side)
        .Select(formation => (Formation: formation, Distance: FormationHitDistance(formation, point)))
        .Where(hit => hit.Distance <= 14).OrderBy(hit => hit.Distance).FirstOrDefault().Formation;

    private double FormationHitDistance(MapFormation formation, Point cursor)
    {
        Point position = FormationPoint(formation);
        double distance = (position - cursor).Length;
        if (!DirectOrders || formation.Allegiance != MapAllegiance.WarsawPact || formation.Id.HasValue || distance <= 14)
            return distance;
        var label = new FormattedText(formation.Name, CultureInfo.GetCultureInfo("zh-CN"), FlowDirection.LeftToRight,
            font, 10, Brushes.White, VisualTreeHelper.GetDpi(this).PixelsPerDip);
        var bounds = new Rect(position + FormationCaptionOffset(formation), new Size(label.Width, label.Height));
        bounds.Inflate(2, 2);
        return bounds.Contains(cursor) ? 14 : distance;
    }

    internal bool SelectAt(Point point)
    {
        var hits = VisibleFormations()
            .Where(formation => formation.Allegiance == FriendlySide && formation.Id.HasValue)
            .Select(formation => (Formation: formation, Distance: (FormationPoint(formation) - point).Length))
            .Where(hit => hit.Distance <= 14).OrderBy(hit => hit.Distance)
            .ThenBy(hit => hit.Formation.Id).ToArray();
        if (hits.Length == 0) return false;
        if (hits.Length == 1 || hits[0].Distance < 6 && hits[1].Distance > 10)
            SelectUnit?.Invoke(hits[0].Formation.Id!.Value);
        else
            ChooseFormation?.Invoke(hits.Select(hit => hit.Formation).ToArray());
        return true;
    }

    private IEnumerable<MapFormation> FieldSymbols()
    {
        int layer = GradeIndex(MassLayers ? shownMassGrade ?? MassGrade : FieldGrade);
        foreach (var formation in rosterFormations)
            if (GradeIndex(formation.Grade) == layer || formation.Id == CommandFormation)
                yield return formation;
        foreach (var contact in fieldContacts)
            if (MassLayers ? GradeIndex(contact.Grade) == layer || contact.Id == CommandFormation : contact.Id.HasValue == (layer == 7))
                yield return contact;
    }

    internal IReadOnlyList<MapFormation> ShownFieldSymbols() => FieldSymbols().ToArray();

    internal Point ViewportPoint(Km location) => Screen(location);
    internal Km LocationAt(Point point) => Ground(point);
    internal void FrameMapCoordinate(Km location, double pixelsPerKm) => MoveCamera(location, pixelsPerKm, false);

    internal void FocusDetailForCapture() => MoveCamera(new(102, 96), 86, false);

    public void SetMeasuring(bool enabled)
    {
        CancelBox();
        HidePreview();
        Measuring = enabled;
        measureStart = measureEnd = null;
        Cursor = enabled ? Cursors.Cross : Cursors.Arrow;
        MeasurementChanged?.Invoke(enabled ? "在地图上点选起点，再点选终点。" : "");
        InvalidateVisual();
    }

    internal void MeasureAt(Point point)
    {
        Km position = Bounded(Ground(point));
        if (measureStart is not Km start || measureEnd.HasValue)
        {
            measureStart = position;
            measureEnd = null;
            MeasurementChanged?.Invoke("起点已选。再点选终点。");
        }
        else
        {
            measureEnd = position;
            MeasurementChanged?.Invoke($"测距  {MapDistance.PreciseCaption(MapDistance.Between(start, position))}  ·  点地图重新测量");
        }
        InvalidateVisual();
    }

    private SolidColorBrush Brush(string hex)
    {
        if (colors.TryGetValue(hex, out var existing)) return existing;
        var result = new SolidColorBrush((Color)ColorConverter.ConvertFromString(hex));
        result.Freeze();
        colors.Add(hex, result);
        return result;
    }

    private Pen Stroke(string hex, double width)
    {
        if (pens.TryGetValue((hex, width), out var existing)) return existing;
        var result = new Pen(Brush(hex), width);
        result.Freeze();
        pens.Add((hex, width), result);
        return result;
    }

    private void Label(DrawingContext dc, Point p, string value, double size, string color, bool numbers = false)
    {
        if (p.X < -165 || p.Y < -40 || p.X > ActualWidth + 5 || p.Y > ActualHeight + 5) return;
        double dpi = VisualTreeHelper.GetDpi(this).PixelsPerDip;
        var key = (value, size, color, numbers, dpi);
        if (!labels.TryGetValue(key, out var drawing))
        {
            if (labels.Count >= 512) labels.Clear();
            var text = new FormattedText(value, CultureInfo.GetCultureInfo("zh-CN"), FlowDirection.LeftToRight,
                numbers ? mono : font, size, Brush(color), dpi);
            drawing = new DrawingGroup();
            using (var context = drawing.Open()) context.DrawText(text, new Point(0, 0));
            drawing.Freeze();
            labels.Add(key, drawing);
        }
        dc.PushTransform(new TranslateTransform(p.X, p.Y));
        dc.DrawDrawing(drawing);
        dc.Pop();
    }

    private void Line(DrawingContext dc, Point a, Point b, string color, double width = 1) => dc.DrawLine(Stroke(color, width), a, b);
    private void Route(DrawingContext dc, IEnumerable<Km> positions, string color, double width)
    {
        using var points = positions.GetEnumerator();
        if (!points.MoveNext()) return;
        Km anchor = MapDistance.NearestCopy(points.Current, center);
        Point previous = ScreenRaw(anchor);
        var pen = Stroke(color, width);
        while (points.MoveNext())
        {
            anchor = MapDistance.NearestCopy(points.Current, anchor);
            Point next = ScreenRaw(anchor);
            dc.DrawLine(pen, previous, next);
            previous = next;
        }
    }

    private void DrawSettlements(DrawingContext dc)
    {
        double labelsVisible = Blend(Scale, 6, 12);
        if (labelsVisible <= 0) return;
        foreach (var town in TownLayouts.All)
        {
            Point position = Screen(town.Center);
            double radius = Scale * (MassLayers ? .52 : .42);
            if (position.X < -radius || position.X > ActualWidth + radius || position.Y < -radius || position.Y > ActualHeight + radius) continue;
            double detailsVisible = Blend(Scale, 34, 116);
            if (detailsVisible > 0)
            {
                dc.PushOpacity(detailsVisible);
                dc.PushTransform(new MatrixTransform(Scale / 1000, 0, 0, Scale / 1000, position.X, position.Y));
                if (MassLayers)
                {
                    var ground = TownGround.For(town);
                    var surface = townSurfaces.Request((town.Id, 255), () => CreateTownSurfaceImage(town, ground, 255));
                    if (Scale >= 1000)
                        surface = townSurfaces.Request((town.Id, 1020), () => CreateTownSurfaceImage(town, ground, 1020)) ?? surface;
                    if (surface is not null) dc.DrawImage(surface, new Rect(-510, -510, 1020, 1020));
                }
                dc.DrawDrawing(TownDrawing(town));
                dc.Pop();
                dc.Pop();
            }
            dc.PushOpacity(labelsVisible * (1 - Blend(Scale, 360, 720)));
            Label(dc, position + new Vector(5, -17), town.Name, 11, "#E8D6B5");
            dc.Pop();
        }
    }

    private static BitmapSource CreateTownSurfaceImage(TownLayout town, TownGround ground, int size)
    {
        double sample = 1.02 / size;
        double middle = (size - 1) / 2d;
        var pixels = new byte[size * size * 4];
        for (int y = 0; y < size; y++)
        for (int x = 0; x < size; x++)
        {
            Km at = new(town.Center.X + (x - middle) * sample, town.Center.Y + (y - middle) * sample);
            var surface = ground.SurfaceAt(at);
            (int r, int g, int b) = surface switch
            {
                TownSurface.Yard => (125, 117, 91),
                TownSurface.Grove => (66, 98, 66),
                TownSurface.Meadow => (112, 130, 91),
                _ => (137, 131, 87)
            };

            double slope = ground.Height(at with { X = at.X + .004, Y = at.Y + .004 }) -
                ground.Height(at with { X = at.X - .004, Y = at.Y - .004 });
            double shade = 1 - Math.Clamp(slope * .11, -.25, .25);
            int grain = (x * 73856093 ^ y * 19349663) & 15;
            double bands = surface == TownSurface.Field
                ? Math.Sin((town.LocalMeters(at).Along + 3 * Math.Sin(y * sample * 20)) * .45) * 3 : 0;
            if (surface == TownSurface.Grove)
                shade += .085 * Math.Sin((x * 1.22 + y * .46) * sample * 250) *
                    Math.Cos((x * .33 - y * 1.07) * sample * 250);
            int position = (y * size + x) * 4;
            pixels[position] = Channel(b);
            pixels[position + 1] = Channel(g);
            pixels[position + 2] = Channel(r);
            int border = Math.Min(Math.Min(x, size - 1 - x), Math.Min(y, size - 1 - y));
            pixels[position + 3] = (byte)Math.Min(255, border * sample * 3500);

            byte Channel(int color) => (byte)Math.Clamp(color * shade + (grain - 7) * .85 + bands, 0, 255);
        }

        var image = BitmapSource.Create(size, size, 96, 96, PixelFormats.Bgra32, null, pixels, size * 4);
        image.Freeze();
        return image;
    }

    private DrawingGroup TownDrawing(TownLayout town)
    {
        if (townDrawings.TryGetValue(town.Id, out var existing)) return existing;
        var drawing = new DrawingGroup();
        Point Local(Km p) => new((p.X - town.Center.X) * 1000, (p.Y - town.Center.Y) * 1000);
        var (buildings, streets) = TownLayouts.Drawables(town);
        using (var dc = drawing.Open())
        {
            foreach (var street in streets)
            {
                Point start = Local(street.Start), end = Local(street.End);
                Line(dc, start, end, "#696B52", street.WidthMeters + 3);
                Line(dc, start, end, "#C3B294", street.WidthMeters);
                Line(dc, start, end, "#68DFD0AA", .55);
            }
            foreach (var building in buildings)
            {
                Point origin = Local(building.Position);
                double w = building.WidthMeters, h = building.LengthMeters;
                dc.PushTransform(new RotateTransform(town.Axis * 180 / Math.PI, origin.X, origin.Y));
                var footprint = new Rect(origin.X - w / 2, origin.Y - h / 2, w, h);
                var shadow = footprint;
                shadow.Offset(2, 3);
                dc.DrawRectangle(Brush("#88172025"), null, shadow);
                dc.DrawRectangle(Brush(building.Color switch { 0 => "#8F8677", 1 => "#79655A", _ => "#787F79" }),
                    Stroke("#1C2528", 1.0), footprint);
                Line(dc, new(origin.X, footprint.Top), new(origin.X, footprint.Bottom), "#706154", .75);
                dc.Pop();
            }
        }
        drawing.Freeze();
        townDrawings.Add(town.Id, drawing);
        return drawing;
    }

    private static double Blend(double value, double start, double end)
    {
        double t = Math.Clamp((value - start) / (end - start), 0, 1);
        return t * t * (3 - 2 * t);
    }

    private static Point Europe(Rect frame) =>
        new(frame.X + frame.Width * 189.7 / 360, frame.Y + frame.Height * 39.5 / 180);

    private void DrawWorld(DrawingContext dc)
    {
        foreach (double offset in VisibleWorldOffsets())
        {
            var frame = new Rect(ScreenRaw(WorldTopLeft with { X = WorldTopLeft.X + offset }),
                ScreenRaw(WorldBottomRight with { X = WorldBottomRight.X + offset }));
            DrawImagePart(dc, world, frame, Rect.Intersect(frame, new Rect(RenderSize)));
            double grid = GridVisible ? 1 - Blend(Scale, .23, .55) : 0;
            if (grid > 0)
            {
                dc.PushOpacity(grid);
                for (int index = 0; index < 12; index++)
                {
                    double x = frame.X + index * frame.Width / 12;
                    Line(dc, new(x, frame.Top), new(x, frame.Bottom), "#385B6E6A");
                }
                for (int index = 1; index < 6; index++)
                {
                    double y = frame.Y + index * frame.Height / 6;
                    Line(dc, new(frame.Left, y), new(frame.Right, y), "#385B6E6A");
                }
                dc.Pop();
            }
        }
    }

    private IEnumerable<double> VisibleWorldOffsets()
    {
        double width = MapDistance.WorldWidth;
        double min = GroundRaw(new(0, 0)).X;
        double max = GroundRaw(new(ActualWidth, 0)).X;
        for (double copy = Math.Floor((min - WorldTopLeft.X) / width); copy <= Math.Floor((max - WorldTopLeft.X) / width); copy++)
            yield return copy * width;
    }

    private void DrawWorldMarker(DrawingContext dc)
    {
        double opacity = 1 - Blend(Scale, .25, .70);
        if (opacity <= 0) return;
        dc.PushOpacity(opacity);
        foreach (double offset in VisibleWorldOffsets())
        {
            var marker = ScreenRaw(new(100 + offset, 100));
            dc.DrawEllipse(Brush("#30F1BA75"), Stroke("#F1BA75", 1), marker, 22, 22);
            dc.DrawEllipse(Brush("#F1BA75"), null, marker, 4, 4);
            Label(dc, marker + new Vector(28, -12), "静默走廊", 14, "#FFE1AC");
        }
        dc.Pop();
    }

    private Rect LocalBounds(Km min, Km max)
    {
        // Both corners must come from the same world copy.
        double copyOffset = MapDistance.NearestCopy(100, center.X) - 100;
        return new Rect(ScreenRaw(min with { X = min.X + copyOffset }),
            ScreenRaw(max with { X = max.X + copyOffset }));
    }

    private void DrawLocal(DrawingContext dc, Rect rect)
    {
        var visible = Rect.Intersect(rect, new Rect(RenderSize));
        if (visible.IsEmpty) return;
        DrawImagePart(dc, terrain, rect, visible);
        double tileSize = Terrain.TileKm * Scale;
        double tilePixels = tileSize * VisualTreeHelper.GetDpi(this).DpiScaleX;
        double sharpness = Blend(tilePixels, 500, 740);
        if (sharpness > 0)
        {
            int startX = Math.Clamp((int)((visible.Left - rect.Left) / tileSize), 0, Terrain.Tiles - 1);
            int endX = Math.Clamp((int)Math.Ceiling((visible.Right - rect.Left) / tileSize) - 1, 0, Terrain.Tiles - 1);
            int startY = Math.Clamp((int)((visible.Top - rect.Top) / tileSize), 0, Terrain.Tiles - 1);
            int endY = Math.Clamp((int)Math.Ceiling((visible.Bottom - rect.Top) / tileSize) - 1, 0, Terrain.Tiles - 1);
            int visibleTiles = (endX - startX + 1) * (endY - startY + 1);
            bool fullResolution = tilePixels > 900 && visibleTiles <= 6;
            if (visibleTiles > 10) sharpness = 0;
            for (int y = startY; y <= endY; y++)
            for (int x = startX; x <= endX; x++)
            {
                var tile = new Rect(rect.Left + x * tileSize, rect.Top + y * tileSize, tileSize, tileSize);
                Rect piece = Rect.Intersect(tile, visible);
                if (piece.IsEmpty || sharpness <= 0) continue;
                var (image, backdrop) = terrainTiles.Request(x, y, fullResolution);
                double clarity = sharpness * (image?.Fade ?? 0);
                if (image is not null && image.Fade < 1) fadingTiles = true;
                if (clarity < 1 && backdrop is not null) DrawImagePart(dc, backdrop.Image, tile, piece);
                if (image is not null && clarity > 0)
                {
                    dc.PushOpacity(clarity);
                    DrawImagePart(dc, image.Image, tile, piece);
                    dc.Pop();
                }
            }
        }
        if (Objectives is null) dc.DrawRectangle(Brush("#2B233343"), null, rect);
        else
        {
            double dim = 1 - Blend(Scale, 140, 640);
            if (dim > .001) dc.DrawRectangle(new SolidColorBrush(Color.FromArgb((byte)(100 * dim), 0x13, 0x18, 0x29)), null, rect);
        }
        double details = Blend(Scale, .30, .77);
        if (details <= 0) return;
        dc.PushOpacity(details);
        var width = Math.Max(.66, Math.Round(Scale * .016, 1));
        double routeOpacity = 1 - Blend(Scale, 190, 540);
        if (routeOpacity > 0)
        {
            dc.PushOpacity(routeOpacity);
            foreach (var road in roads)
            {
                Route(dc, road, "#8E22302D", width + .55);
                Route(dc, road, "#A5B0A786", width);
            }
            dc.Pop();
        }
        DrawSettlements(dc);
        if (GridVisible) DrawAdaptiveGrid(dc);

        MapText(dc, new(44, 54), "北岭山地");
        MapText(dc, new(122, 115), "灰河谷地");
        MapText(dc, new(155, 156), "南钟丘陵");
        MapText(dc, new(91, 47), "西岸平原");

        for (int index = 0; Objectives is null && index < Campaign.Sites.Length; index++)
        {
            var station = Campaign.Sites[index];
            var point = Screen(station.Position);
            bool enabled = State.InScope(State.Seat, index);
            int stage = enabled ? State.KnownStage(State.Seat, index) : 0;
            string color = !enabled ? "#95A8A1" : stage == 5 ? "#A3D7AB" : "#F5CA8B";
            if (index == Selected)
                dc.DrawEllipse(Brush("#30F6D092"), Stroke(color, 1), point, 19, 19);
            dc.DrawRoundedRectangle(Brush("#E21B292B"), Stroke(color, 1.4), new Rect(point.X - 9, point.Y - 9, 18, 18), 3, 3);
            dc.DrawEllipse(Brush(color), null, point, 3, 3);
            Label(dc, point + new Vector(24, -18), station.Name, 15, "#F7E8CF");
            Label(dc, point + new Vector(25, 4), station.Code, 10, color, true);
        }
        dc.Pop();
    }

    private static readonly double[] GridWidths = [20, 10, 5, 2, 1, .5, .25, .1, .05, .025, .01];
    internal double GridSpacing => GridWidths.MinBy(km => Math.Abs(Math.Log(km * Scale / 72)));

    private void DrawAdaptiveGrid(DrawingContext dc)
    {
        double desired = 72 / Scale;
        double coarse = GridWidths[0], fine = GridWidths[^1];
        for (int i = 0; i < GridWidths.Length - 1; i++)
        {
            if (GridWidths[i] >= desired && GridWidths[i + 1] <= desired)
            {
                coarse = GridWidths[i];
                fine = GridWidths[i + 1];
                break;
            }
        }
        double transition = 1 - Blend(Math.Log(desired), Math.Log(fine), Math.Log(coarse));
        if (transition < 1) DrawGrid(dc, coarse, 1 - transition);
        if (transition > 0) DrawGrid(dc, fine, transition);
    }

    private void DrawGrid(DrawingContext dc, double step, double opacity)
    {
        double longitudeOffset = MapDistance.NearestCopy(100, center.X) - 100;
        Km min = GroundRaw(new(0, 0));
        Km max = GroundRaw(new(ActualWidth, ActualHeight));
        double startX = longitudeOffset + Math.Floor((min.X - longitudeOffset) / step) * step;
        double startY = Math.Floor(min.Y / step) * step;
        string ink = Scale >= 620 ? "#52E5E7D5" : "#29DDE4C2";
        dc.PushOpacity(opacity);
        for (double n = startX; n <= max.X; n += step)
            Line(dc, ScreenRaw(new(n, min.Y)), ScreenRaw(new(n, max.Y)), ink);
        for (double n = startY; n <= max.Y; n += step)
            Line(dc, ScreenRaw(new(min.X, n)), ScreenRaw(new(max.X, n)), ink);
        dc.Pop();
    }

    private void DrawObjectives(DrawingContext dc)
    {
        if (Objectives is not { } areas) return;
        for (int i = 0; i < areas.Count; i++)
        {
            var area = areas[i];
            bool active = Selected == i;
            Point origin = Screen(area.Position);
            Point p = ObjectivePoint(area);
            string accent = area.Allegiance switch
            {
                MapAllegiance.Nato => "#78C9F5",
                MapAllegiance.WarsawPact => "#FF9993",
                _ => "#DCC7A0"
            };
            var outline = Polygon(area.Outline);
            var bounds = outline.Bounds;
            if (!bounds.IntersectsWith(new Rect(RenderSize))) continue;
            double ring = Blend(Math.Max(bounds.Width, bounds.Height), 18, 42);
            if (ring > 0)
            {
                dc.PushOpacity(ring);
                dc.DrawGeometry(Brush(area.Allegiance switch
                {
                    MapAllegiance.Nato => "#263B97CC",
                    MapAllegiance.WarsawPact => "#30C94C46",
                    _ => "#20C99D55"
                }),
                    Stroke(accent, active ? 1.05 : .7), outline);
                dc.Pop();
            }
            if (FreeMap) continue;
            dc.DrawRoundedRectangle(Brush("#EC11202A"), Stroke(accent, active ? 1.3 : .9),
                new Rect(p.X - 9, p.Y - 9, 18, 18), 3, 3);
            Label(dc, p + new Vector(-4, -8), area.Code, 11, accent, true);
            if (MassLayers)
                dc.DrawRoundedRectangle(Brush("#DF10232F"), null, new Rect(p.X + 11, p.Y - 12, area.Name.Length * 13 + 10, 22), 3, 3);
            Label(dc, p + new Vector(15, -10), area.Name, 13, "#F4F2EA");
            if (DirectOrders && (p - origin).Length > 12) Line(dc, p + new Vector(0, 9), origin, accent, .7);
            if (active && !DirectOrders) Label(dc, p + new Vector(14, 6), area.Status, 11, accent);
        }
    }

    private Point ObjectivePoint(MapObjective area)
    {
        Point origin = Screen(area.Position);
        if (FreeMap) return origin + new Vector(origin.X > ActualWidth - 98 ? -78 : 0, origin.Y < 64 ? 48 : -48);
        return origin + new Vector(0, DirectOrders ? -24 * (1 - Blend(Scale, 45, 110)) : 0);
    }

    private void DrawSiteLabels(DrawingContext dc)
    {
        if (Objectives is not { } areas) return;
        for (int i = 0; i < areas.Count; i++)
        {
            var site = areas[i];
            Point p = ObjectivePoint(site), anchor = Screen(site.Position);
            if (!new Rect(RenderSize).Contains(anchor)) continue;
            string color = site.Allegiance switch
            {
                MapAllegiance.Nato => "#90D9FF",
                MapAllegiance.WarsawPact => "#FFACA4",
                _ => "#FFDC98"
            };
            bool active = Selected == i;
            Line(dc, p, anchor, "#AB10202B", 2.2);
            Line(dc, p, anchor, color, .9);
            dc.DrawRoundedRectangle(Brush("#F310202B"), Stroke(color, active ? 1.5 : .8),
                new Rect(p.X - 9, p.Y - 12, 89, active ? 40 : 24), 4, 4);
            Label(dc, p + new Vector(-1, -9), "◆  " + site.Name, 12, color);
            if (active) Label(dc, p + new Vector(-1, 7), site.Status, 11, "#ECF5F8");
        }
    }

    private Point FormationPoint(MapFormation formation)
    {
        Point anchor = Screen(formation.Position);
        if (!MassLayers && DirectOrders && formation.Allegiance == MapAllegiance.WarsawPact && formation.Id is null)
        {
            double offset = 1 - Blend(Scale, 45, 110);
            return anchor + new Vector(15 * offset, 12 * offset);
        }
        return anchor;
    }

    private (int Far, int Near, double Progress) FormationBlend()
    {
        int deepest = deepestFormation;
        if (deepest <= 1) return (Math.Max(deepest, 0), Math.Max(deepest, 0), 0);
        for (int depth = 1; depth < deepest; depth++)
        {
            if (Scale > FormationScales[depth + 1]) continue;
            double fraction = Blend(Math.Log(Scale), Math.Log(FormationScales[depth]), Math.Log(FormationScales[depth + 1]));
            return (depth, depth + 1, fraction);
        }
        return (deepest, deepest, 0);
    }

    private IEnumerable<MapFormation> VisibleFormations()
    {
        var (far, near, progress) = FormationBlend();
        if (Global && !MassLayers) return [];
        return DirectOrders ? FieldSymbols() : sharedFormations.Concat(formationLevels[progress < .5 ? far : near]);
    }

    private void DrawMassLayers(DrawingContext dc)
    {
        double progress = massZoomTransition == 0 ? 1 :
            Math.Clamp(Stopwatch.GetElapsedTime(massZoomTransition).TotalSeconds / MassFadeSeconds, 0, 1);
        if (progress < 1)
        {
            fadingTiles = true;
            DrawFormationGroup(dc, outgoingFormations, 1 - progress);
            DrawMassSoldiers(dc, outgoingSoldiers, 1 - progress);
        }
        else
        {
            outgoingFormations = [];
            outgoingSoldiers = [];
        }
        DrawFormationGroup(dc, rosterFormations.Concat(fieldContacts), progress);
        DrawMassSoldiers(dc, MassSoldiers, progress);
    }

    private void DrawMassSoldiers(DrawingContext dc, IReadOnlyList<MassMapSoldier> soldiers, double opacity)
    {
        if (soldiers.Count == 0 || opacity <= 0) return;
        dc.PushOpacity(opacity);
        double markerScale = MassSoldierGlyphScale;
        foreach (var soldier in soldiers)
        {
            Point point = Screen(soldier.Position);
            if (point.X < -9 || point.X > ActualWidth + 9 || point.Y < -9 || point.Y > ActualHeight + 9) continue;
            if (GroupSelection && soldier.Selected)
            {
                double radius = 5.5 + 5 * markerScale;
                dc.DrawRoundedRectangle(Brush("#30FFD078"), Stroke("#14212B", 3),
                    new Rect(point.X - radius, point.Y - radius * .8, 2 * radius, 1.6 * radius), 2, 2);
                dc.DrawRoundedRectangle(null, Stroke("#FFDA82", 1.6),
                    new Rect(point.X - radius, point.Y - radius * .8, 2 * radius, 1.6 * radius), 2, 2);
            }
            dc.PushTransform(new MatrixTransform(markerScale, 0, 0, markerScale, point.X, point.Y));
            dc.DrawDrawing(MassSoldierGlyph(soldier));
            dc.Pop();
        }
        dc.Pop();
    }

    private DrawingGroup MassSoldierGlyph(MassMapSoldier soldier)
    {
        bool hostile = soldier.Side == MapAllegiance.WarsawPact;
        var key = (hostile, soldier.Symbol);
        if (massSoldierGlyphs.TryGetValue(key, out var glyph)) return glyph;
        var drawing = new DrawingGroup();
        using (var dc = drawing.Open())
        {
            string accent = hostile ? "#FF9A94" : "#8BCFFF";
            if (hostile)
                dc.DrawGeometry(Brush("#E951292E"), Stroke(accent, 1.3), HostileFrame);
            else
                dc.DrawRectangle(Brush("#E9143851"), Stroke(accent, 1.3), new Rect(-7, -5, 14, 10));
            DrawUnitType(dc, soldier.Symbol, accent, 4, 3);
        }
        drawing.Freeze();
        massSoldierGlyphs.Add(key, drawing);
        return drawing;
    }

    private void DrawUnitType(DrawingContext dc, UnitSymbol symbol, string accent, double width, double height)
    {
        var pen = Stroke(accent, 1.15);
        switch (symbol)
        {
            case UnitSymbol.Armor:
                dc.DrawEllipse(null, pen, new(), width, height * .68);
                break;
            case UnitSymbol.Recon:
                dc.DrawLine(pen, new(-width, height), new(width, -height));
                break;
            case UnitSymbol.Support:
                dc.DrawLine(pen, new(-width, 0), new(width, 0));
                dc.DrawLine(pen, new(0, -height), new(0, height));
                break;
            case UnitSymbol.Headquarters:
                dc.DrawRectangle(null, pen, new Rect(-width / 2, -height, width, height));
                dc.DrawLine(pen, new(-width / 2, 0), new(-width / 2, height));
                break;
            default:
                dc.DrawLine(pen, new(-width, -height), new(width, height));
                dc.DrawLine(pen, new(-width, height), new(width, -height));
                break;
        }
    }

    private void DrawFormations(DrawingContext dc)
    {
        if (DirectOrders)
        {
            DrawFormationGroup(dc, FieldSymbols(), 1);
            return;
        }
        var (far, near, progress) = FormationBlend();
        DrawFormationGroup(dc, sharedFormations, 1);
        DrawFormationGroup(dc, formationLevels[far], 1 - progress);
        if (far != near) DrawFormationGroup(dc, formationLevels[near], progress);
    }

    private void DrawFormationGroup(DrawingContext dc, IEnumerable<MapFormation> group, double opacity)
    {
        if (opacity <= 0) return;
        dc.PushOpacity(opacity);
        foreach (var formation in group)
        {
            var p = FormationPoint(formation);
            if (p.X < -55 || p.X > ActualWidth + 55 || p.Y < -40 || p.Y > ActualHeight + 40) continue;
            if (formation.LastKnown)
            {
                dc.DrawEllipse(Brush("#66222C34"), Stroke("#DFB677", 1), p, 8, 8);
                dc.DrawLine(Stroke("#DFB677", 1), p, p + new Vector(0, -5));
                dc.DrawLine(Stroke("#DFB677", 1), p, p + new Vector(4, 1));
                if (Scale >= 5 && (!MassLayers || IsReview)) Label(dc, p + new Vector(12, -7), formation.Name, 10, "#E4C28A");
                continue;
            }
            bool hostile = formation.Allegiance == EnemySide;
            bool selected = !hostile && formation.Id.HasValue && formation.Id == CommandFormation;
            bool current = !MassLayers && !hostile && (DirectOrders ? selected : formation.Depth == 0);
            if (GroupSelection && !hostile && formation.Id is int keyId && HighlightFormations.Contains(keyId))
            {
                var border = new Rect(p.X - 16, p.Y - 13, 32, 26);
                dc.DrawRoundedRectangle(Brush("#30FFD078"), Stroke("#14212B", 3.5), border, 3, 3);
                dc.DrawRoundedRectangle(null, Stroke("#FFDA82", 2), border, 3, 3);
            }
            else if (formation.Id is int id && HighlightFormations.Contains(id) && !selected)
            {
                if (MassLayers)
                    dc.DrawLine(Stroke("#D2E2DF", 1.5), p + new Vector(-5, 14), p + new Vector(5, 14));
                else
                {
                    dc.DrawRoundedRectangle(null, Stroke("#F0CF9F", 2.2), new Rect(p.X - 15, p.Y - 12, 30, 24), 3, 3);
                    dc.DrawEllipse(Brush("#33F0CF9F"), Stroke("#F0CF9F", 1), p, 18, 18);
                }
            }
            if (MassLayers && GroupSelection && formation.Id is int parentId && PartialFormations.Contains(parentId))
                dc.DrawRoundedRectangle(Brush("#FFDA82"), Stroke("#162633", 1), new Rect(p.X - 9, p.Y + 12, 18, 4), 2, 2);
            if (formation.InContact && (Scale >= 115 || current))
                dc.DrawEllipse(null, Stroke("#F2B363", 1.2), p, 14, 12);
            bool caption = hostile && (!DirectOrders || !formation.Id.HasValue) || current || Scale >= 9 ||
                formation.Grade is "军" or "师" or "旅" or "团";
            if (DirectOrders && !current && formation.Id.HasValue) caption = false;
            if (formation.Grade == "员" && !current) caption = false;
            var key = (formation.Name, formation.Grade, formation.Allegiance, formation.Symbol, current,
                caption, VisualTreeHelper.GetDpi(this).PixelsPerDip);
            if (!formationSymbols.TryGetValue(key, out var drawing))
            {
                if (formationSymbols.Count >= 512) formationSymbols.Clear();
                drawing = new DrawingGroup();
                using (var context = drawing.Open()) DrawFormation(context, formation, current, caption);
                drawing.Freeze();
                formationSymbols.Add(key, drawing);
            }
            dc.PushTransform(new TranslateTransform(p.X, p.Y));
            bool compact = DirectOrders && formation.Grade == "员" && TownDetail;
            if (compact) dc.PushTransform(new ScaleTransform(.62, .62));
            dc.DrawDrawing(drawing);
            if (compact) dc.Pop();
            dc.Pop();
        }
        dc.Pop();
    }

    private void DrawMassSelection(DrawingContext dc)
    {
        if (GroupSelection || !MassLayers || MassSelection is not Km selection || MassSelectionName is not { } name) return;
        Point p = Screen(selection);
        if (p.X < 0 || p.X > ActualWidth || p.Y < 0 || p.Y > ActualHeight) return;

        var selected = MassSelectionEntity is int entity ? MassSoldiers.FirstOrDefault(soldier => soldier.Id == entity) : null;
        bool hasFormation = !MassSelectionEntity.HasValue && CommandFormation is int formation &&
            rosterFormations.Any(marker => marker.Id == formation);
        var gold = Stroke("#F8CE84", 2);
        if (selected is not null)
        {
            dc.PushTransform(new TranslateTransform(p.X, p.Y));
            dc.DrawRoundedRectangle(Brush("#F31A2530"), gold, new Rect(-12, -10, 24, 20), 3, 3);
            dc.DrawDrawing(MassSoldierGlyph(selected));
            dc.Pop();
        }
        else if (hasFormation)
            dc.DrawRoundedRectangle(null, gold, new Rect(p.X - 17, p.Y - 14, 34, 28), 3, 3);
        else
        {
            dc.DrawEllipse(Brush("#EA182632"), gold, p, 5, 5);
            dc.DrawEllipse(null, Stroke("#BCF8CE84", 1), p, 9, 9);
        }

        var label = new FormattedText(name, CultureInfo.GetCultureInfo("zh-CN"), FlowDirection.LeftToRight, font,
            12, Brush("#FFE2A7"), VisualTreeHelper.GetDpi(this).PixelsPerDip);
        double width = label.Width + 14;
        var box = new Rect(Math.Clamp(p.X + 20, 4, Math.Max(4, ActualWidth - width - 4)),
            Math.Clamp(p.Y - 29, 4, Math.Max(4, ActualHeight - 24)), width, label.Height + 7);
        dc.DrawRoundedRectangle(Brush("#F418242E"), Stroke("#BEF8CE84", 1), box, 3, 3);
        dc.DrawText(label, box.TopLeft + new Vector(7, 3));
    }

    private void DrawMassOrderTarget(DrawingContext dc)
    {
        if (MassOrderTarget is not Km target) return;
        Point at = Screen(target);
        if (MassOrderOrigin is Km origin)
            Line(dc, Screen(origin), at, "#E4C28A", 1.2);
        dc.DrawEllipse(Brush("#2A2119"), Stroke("#F1C27C", 1.4), at, 9, 9);
        dc.DrawLine(Stroke("#F1C27C", 1.2), at + new Vector(-13, 0), at + new Vector(13, 0));
        dc.DrawLine(Stroke("#F1C27C", 1.2), at + new Vector(0, -13), at + new Vector(0, 13));
        Label(dc, at + new Vector(13, -18), "命令目标", 10, "#F1C27C", true);
    }

    private void DrawCommandRoute(DrawingContext dc)
    {
        if (!Global)
        {
            int contactLabels = 0;
            foreach (var (start, end) in ContactFront)
            {
                Km first = MapDistance.NearestCopy(start, center);
                Point a = ScreenRaw(first), b = ScreenRaw(MapDistance.NearestCopy(end, first));
                Vector span = b - a;
                if (span.Length is > 0 and < 8)
                {
                    Point midpoint = a + span / 2;
                    span.Normalize();
                    a = midpoint - span * 4;
                    b = midpoint + span * 4;
                }
                Point middle = a + (b - a) / 2;
                Line(dc, a, b, "#2B1B10", 6);
                Line(dc, a, b, "#FF9A3D", 3.2);
                Line(dc, a, b, "#FFE0A8", 1.2);
                dc.DrawEllipse(Brush("#FFE0A8"), Stroke("#5A2A00", .8), middle, 2.6, 2.6);
                if (Scale >= 420 && contactLabels++ < 2)
                    Label(dc, middle + new Vector(5, -12), "交火", 10, "#FFD08A");
            }
        }
        if ((Scale >= 95 || MassLayers) && ShowEnemyCoverage && enemyCoverageCenters.Length > 0)
        {
            if (enemyCoverageArcs.Length == 0)
                enemyCoverageArcs = RangeEnvelope.Boundary(enemyCoverageCenters, FieldBattle.ContactReach);
            DrawCoverage(dc, enemyCoverageCenters, enemyCoverageArcs, "#EE917F", "敌方交战覆盖");
        }
        foreach (var draft in DraftPlanRoutes)
        {
            Route(dc, draft, "#C3B2FF", 1.6);
            foreach (Km waypoint in draft.Skip(1))
                dc.DrawEllipse(Brush("#242139"), Stroke("#C3B2FF", 1.4), Screen(waypoint), 4, 4);
        }
        if ((Scale >= 95 || MassLayers) && coverageCenters.Length > 0)
        {
            if (coverageArcs.Length == 0) coverageArcs = RangeEnvelope.Boundary(coverageCenters, FieldBattle.ContactReach);
            DrawCoverage(dc, coverageCenters, coverageArcs, "#74CCC2", coverageCenters.Length > 1 ? "己方交战覆盖" : "己方交战范围");
        }
        if (orderedFormation is { } formation && (Global || !VisibleFormations().Any(unit => unit.Id == formation.Id)))
            DrawFormationGroup(dc, [formation], 1);
    }

    private void DrawCoverage(DrawingContext dc, Km[] locations, RangeArc[] boundary, string color, string caption)
    {
        double radius = FieldBattle.ContactReach * Scale;
        var pen = Stroke(color, 1);
        var outline = new StreamGeometry();
        using (var context = outline.Open())
        {
            foreach (var arc in boundary)
            {
                Point at = Screen(arc.Center);
                if (at.X < -radius || at.X > ActualWidth + radius || at.Y < -radius || at.Y > ActualHeight + radius)
                    continue;
                if (arc.End - arc.Start >= Math.Tau - 1e-7)
                {
                    dc.DrawEllipse(null, pen, at, radius, radius);
                    continue;
                }
                Point PointOn(double angle) => at + new Vector(radius * Math.Cos(angle), radius * Math.Sin(angle));
                context.BeginFigure(PointOn(arc.Start), false, false);
                context.ArcTo(PointOn(arc.End), new Size(radius, radius), 0, arc.End - arc.Start > Math.PI,
                    SweepDirection.Clockwise, true, false);
            }
        }
        dc.DrawGeometry(null, pen, outline);
        if (Scale < 420) return;
        foreach (Km member in locations)
        {
            Point anchor = Screen(member) + new Vector(-14, -radius - 16);
            if (!new Rect(RenderSize).Contains(anchor)) continue;
            Label(dc, anchor, caption, 11, color);
            break;
        }
    }

    private TownMapUnit? TownHit(Point cursor, bool opposing) => TownUnits
        .Where(unit => unit.Opposing == opposing && (opposing || unit.Soldier == (Scale >= 1040)))
        .Select(unit => (Unit: unit, Distance: (Screen(TownScreenPosition(unit)) - cursor).Length))
        .Where(hit => hit.Distance <= 15).OrderBy(hit => hit.Distance).FirstOrDefault().Unit;

    private StreamGeometry Polygon(IReadOnlyList<Km> points)
    {
        var geometry = new StreamGeometry();
        using (var context = geometry.Open())
        {
            context.BeginFigure(Screen(points[0]), true, true);
            context.PolyLineTo(points.Skip(1).Select(Screen).ToArray(), true, false);
        }
        return geometry;
    }

    private static DrawingGroup ContourDrawing(IEnumerable<ContourSegment> segments, Km origin, int indexInterval, double referenceScale)
    {
        var drawing = new DrawingGroup();
        using (var dc = drawing.Open())
        {
            foreach (var group in segments.GroupBy(line => line.Elevation % indexInterval == 0))
            {
                var geometry = new StreamGeometry();
                using (var context = geometry.Open())
                {
                    foreach (var line in group)
                    {
                        context.BeginFigure(new((line.Start.X - origin.X) * referenceScale, (line.Start.Y - origin.Y) * referenceScale), false, false);
                        context.LineTo(new((line.End.X - origin.X) * referenceScale, (line.End.Y - origin.Y) * referenceScale), true, false);
                    }
                }
                var pen = new Pen(new SolidColorBrush(group.Key ? Color.FromArgb(150, 174, 155, 112) :
                    Color.FromArgb(90, 148, 129, 90)), group.Key ? 1 : .7);
                dc.DrawGeometry(null, pen, geometry);
            }
        }
        drawing.Freeze();
        return drawing;
    }

    private void DrawContours(DrawingContext dc, DrawingGroup drawing, Km origin, double referenceScale)
    {
        Point point = Screen(origin);
        double ratio = Scale / referenceScale;
        dc.PushTransform(new MatrixTransform(ratio, 0, 0, ratio, point.X, point.Y));
        dc.DrawDrawing(drawing);
        dc.Pop();
    }

    private async void PrepareTheaterContours()
    {
        if (requestedTheaterContours) return;
        requestedTheaterContours = true;
        try
        {
            theaterContours = await Task.Run(() => ContourDrawing(TownGround.BuildContours(new(0, 0), 400, .5, 40,
                Terrain.OverviewSampler()), new(0, 0), 120, 18));
            if (IsLoaded) InvalidateVisual();
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            Debug.WriteLine(error.Message);
        }
    }

    private void DrawTheaterContours(DrawingContext dc, Rect theater)
    {
        if (Scale is < 3 or >= 1400 || !theater.IntersectsWith(new Rect(RenderSize))) return;
        double coarseOpacity = Blend(Scale, 3, 13) * (1 - Blend(Scale, 25, 50));
        if (coarseOpacity > 0)
        {
            if (theaterContours is { } overview)
            {
                dc.PushOpacity(coarseOpacity);
                DrawContours(dc, overview, new(0, 0), 18);
                dc.Pop();
            }
            else PrepareTheaterContours();
        }
        double opacity = Blend(Scale, 25, 50) * (1 - Blend(Scale, 800, 1400));
        if (FocusTown is not null) opacity *= 1 - Blend(Scale, 280, 570);
        if (opacity <= 0) return;
        var visible = Rect.Intersect(theater, new Rect(RenderSize));
        double fineBlend = Blend(Scale, 115, 190);
        double nativeBlend = Blend(Scale, 400, 600);
        DrawChunks(40, opacity * (1 - fineBlend));
        DrawChunks(10, opacity * fineBlend * (1 - nativeBlend));
        DrawChunks(4, opacity * nativeBlend);

        void DrawChunks(int chunkKm, double visibility)
        {
            if (visibility <= 0) return;
            bool fine = chunkKm < Terrain.TileKm;
            int samples = chunkKm == 10 ? 100 : 200;
            int lastChunk = Terrain.Tiles * Terrain.TileKm / chunkKm - 1;
            double tileSize = chunkKm * Scale;
            int firstX = Math.Clamp((int)((visible.Left - theater.Left) / tileSize), 0, lastChunk);
            int lastX = Math.Clamp((int)((visible.Right - theater.Left) / tileSize), 0, lastChunk);
            int firstY = Math.Clamp((int)((visible.Top - theater.Top) / tileSize), 0, lastChunk);
            int lastY = Math.Clamp((int)((visible.Bottom - theater.Top) / tileSize), 0, lastChunk);
            dc.PushOpacity(visibility);
            for (int y = firstY; y <= lastY; y++)
            for (int x = firstX; x <= lastX; x++)
            {
                var start = new Km(x * chunkKm, y * chunkKm);
                double referenceScale = fine ? 460 : 100;
                var drawing = detailedContours.Request((x, y, chunkKm), () =>
                    ContourDrawing(TownGround.BuildContours(start, samples, (double)chunkKm / samples, fine ? 10 : 20,
                        Terrain.ContourSampler((int)start.X / Terrain.TileKm, (int)start.Y / Terrain.TileKm)),
                        start, fine ? 50 : 100, referenceScale));
                if (drawing is not null) DrawContours(dc, drawing, start, referenceScale);
            }
            dc.Pop();
        }
    }

    private void DrawTownScene(DrawingContext dc)
    {
        if (FocusTown is not TownLayout town) return;
        if (town.Center.Distance(CameraCenter) > 1.6) return;
        double visible = Blend(Scale, 420, 690);
        if (visible <= 0) return;
        dc.PushOpacity(visible);
        var ground = TownGround.For(town);
        if (ContoursVisible)
        {
            var drawing = townContours.Request(town.Id, () => ContourDrawing(TownGround.BuildContours(
                new(town.Center.X - .5, town.Center.Y - .5), 400, .0025, 2, ground.Height), town.Center, 10, 2200));
            if (drawing is not null) DrawContours(dc, drawing, town.Center, 2200);
        }
        Point goal = Screen(town.Objective);
        var zone = MassLayers ? Objectives?.FirstOrDefault(objective => objective.Position == town.Center) : null;
        string color = zone?.Allegiance switch
        {
            MapAllegiance.Nato => "#8BCFFF",
            MapAllegiance.WarsawPact => "#FF9A94",
            _ => "#F0C895"
        };
        string fill = zone?.Allegiance switch
        {
            MapAllegiance.Nato => "#358BCFFF",
            MapAllegiance.WarsawPact => "#35FF9A94",
            _ => "#32D9AB65"
        };
        if (!FreeMap)
        {
            dc.DrawGeometry(Brush(fill), Stroke(color, 1.25), Polygon(ground.Zone));
            Label(dc, goal + new Vector(7, -22), $"{zone?.Status ?? "占领区"} · {ground.ZoneElevation} 米", 12, color);
        }
        double soldiers = Blend(Scale, 830, 1230);
        foreach (var unit in TownUnits)
        {
            double opacity = unit.Opposing ? 1 : unit.Soldier ? soldiers : 1 - soldiers;
            if (opacity <= 0) continue;
            Point point = Screen(TownScreenPosition(unit));
            dc.PushOpacity(opacity);
            if (unit.Selected && unit.Route is { Count: > 0 } route)
            {
                Point previous = point;
                foreach (var node in route)
                {
                    Point next = Screen(node);
                    Line(dc, previous, next, "#FFCF94", 1.5);
                    previous = next;
                }
                dc.DrawEllipse(null, Stroke("#FFCF94", 1.3), previous, 5, 5);
            }
            if (unit.Selected && unit.Target is int target && TownUnits.FirstOrDefault(other => other.Id == target) is TownMapUnit contact)
            {
                Point end = Screen(TownScreenPosition(contact));
                dc.DrawLine(AttackTrace, point, end);
            }
            var formation = new MapFormation(unit.Id, unit.Name, unit.Soldier ? "员" : "班", unit.Position, 2,
                unit.Opposing ? MapAllegiance.WarsawPact : MapAllegiance.Nato, UnitSymbol.Infantry);
            dc.PushTransform(new TranslateTransform(point.X, point.Y));
            DrawFormation(dc, formation, unit.Selected, unit.Selected || !unit.Soldier);
            dc.Pop();
            dc.Pop();
        }
        dc.Pop();
    }

    private static readonly Pen AttackTrace = CreateAttackTrace();

    private static Pen CreateAttackTrace()
    {
        var pen = new Pen(Brushes.LightSalmon, 1.4) { DashStyle = DashStyles.Dash };
        pen.Freeze();
        return pen;
    }

    private static readonly Geometry HostileFrame = CreateHostileFrame();

    private static Geometry CreateHostileFrame()
    {
        var geometry = Geometry.Parse("M 0,-10 L 10,0 0,10 -10,0 Z");
        geometry.Freeze();
        return geometry;
    }

    private void DrawFormation(DrawingContext dc, MapFormation formation, bool current, bool caption)
    {
        bool hostile = formation.Allegiance == MapAllegiance.WarsawPact;
        var p = new Point(0, 0);
        string accent = hostile ? "#FF9A94" : "#78C9F5";
        string background = hostile ? "#EB4D242B" : "#E9143851";
        if (current)
            dc.DrawRoundedRectangle(null, Stroke("#EBD0A1", 1), new Rect(p.X - 14, p.Y - 11, 28, 22), 2, 2);
        if (hostile) dc.DrawGeometry(Brush(background), Stroke(accent, 1.35), HostileFrame);
        else
            dc.DrawRectangle(Brush(background), Stroke(accent, 1.2), new Rect(p.X - 10, p.Y - 7, 20, 14));

        if (formation.Symbol == UnitSymbol.Headquarters)
            Label(dc, p + new Vector(-6.5, -5), "HQ", 8, accent, true);
        else
            DrawUnitType(dc, formation.Symbol, accent, hostile ? 4 : 6.5, hostile ? 3.5 : 4.5);

        string echelon = formation.Grade switch
        {
            "军" => "XXX", "师" => "XX", "旅" => "X", "团" => "III", "营" => "II",
            "连" => "I", "排" => "•••", "班" => "•", _ => ""
        };
        if (echelon.Length > 0)
            Label(dc, p + new Vector(-echelon.Length * 2.6, hostile || current ? -22 : -18), echelon, 8, accent, true);
        if (caption)
            Label(dc, p + FormationCaptionOffset(formation), formation.Name, 10, accent);
    }

    private Vector FormationCaptionOffset(MapFormation formation) =>
        new(14, DirectOrders && formation.Allegiance == MapAllegiance.WarsawPact && !formation.Id.HasValue ? 6 : -7);

    private void DrawMeasurement(DrawingContext dc)
    {
        if (measureStart is not Km start) return;
        Km visibleStart = MapDistance.NearestCopy(start, center);
        Point a = ScreenRaw(visibleStart);
        dc.DrawEllipse(Brush("#FFCF91"), Stroke("#19252C", 1), a, 4, 4);
        if (measureEnd is not Km end) return;
        Point b = ScreenRaw(MapDistance.NearestCopy(end, visibleStart));
        Line(dc, a, b, "#FFCF91", 1.6);
        dc.DrawEllipse(Brush("#FFCF91"), Stroke("#19252C", 1), b, 4, 4);
        var mid = a + (b - a) / 2;
        dc.DrawRoundedRectangle(Brush("#F0172934"), null, new Rect(mid.X - 48, mid.Y - 25, 96, 21), 3, 3);
        Label(dc, mid + new Vector(-39, -24), MapDistance.PreciseCaption(MapDistance.Between(start, end)), 11, "#FFF6E5");
    }

    private void DrawUnits(DrawingContext dc)
    {
        foreach (var (unit, opacity) in VisibleUnits())
        {
            var node = Campaign.Seats[unit];
            var at = State.KnownUnitPosition(State.Seat, unit);
            var p = Screen(at);
            if (p.X < -25 || p.X > ActualWidth + 25 || p.Y < -20 || p.Y > ActualHeight + 20) continue;
            string color = node.Branch == 1 ? "#EDBA91" : "#A9DDF4";
            string name = node.Field && Scale < 22 ? "" : node.Name;
            dc.PushOpacity(opacity);
            Marker(dc, at, node.Grade, name, color, unit == State.Seat);
            dc.Pop();
        }
    }

    private void DrawRegion(DrawingContext dc)
    {
        var bounds = LocalBounds(new(-700, -700), new(900, 900));
        var visible = Rect.Intersect(bounds, new Rect(RenderSize));
        if (!visible.IsEmpty) DrawImagePart(dc, MassLayers ? regionalAtlas.Value : region, bounds, visible);
    }

    private void DrawMovement(DrawingContext dc)
    {
        bool field = Campaign.Seats[State.Seat].Field;
        if (field && UnitDestination is Km destination)
            Route(dc, [State.FieldTeam(State.Seat).Position, destination], "#A5C8E9CC", 1.6);
        if (Waypoint is not Km waypoint || IsReview) return;
        Km origin = State.KnownUnitPosition(State.Seat, State.Seat);
        Route(dc, field ? [origin, waypoint] : [origin, waypoint, Campaign.Sites[Selected].Position], "#D9F3BD78", 1.6);
        dc.DrawEllipse(Brush("#F3BD78"), Stroke("#252528", 1), Screen(waypoint), 5, 5);
    }

    private IEnumerable<(int Id, double Opacity)> VisibleUnits()
    {
        if (Global)
        {
            if (Campaign.Seats[State.Seat].Field && Scale >= .075) yield return (State.Seat, 1);
            yield break;
        }
        ReadOnlySpan<double> thresholds = [.95, 1.9, 3.0, 4.4, 6.3, 9];
        double rank = 1;
        foreach (double threshold in thresholds)
            rank += Math.Clamp((Zoom - threshold * .84) / (threshold * .32), 0, 1);
        const string grades = "军师旅营连排班员";
        static int Rank(string grade) => grade == "团" ? 2 : grades.IndexOf(grade, StringComparison.Ordinal);
        rank = Math.Max(rank, Math.Min(7, Rank(Campaign.Seats[State.Seat].Grade) + 1));
        for (int unit = 0; unit < Campaign.Seats.Length; unit++)
        {
            double opacity = unit == State.Seat ? 1 : 1 - Math.Abs(rank - Rank(Campaign.Seats[unit].Grade));
            if (opacity > .02 && Campaign.IsWithin(State.Seat, unit)) yield return (unit, opacity);
        }
    }

    private void MapText(DrawingContext dc, Km at, string name)
    {
        var point = Screen(at);
        Label(dc, point + new Vector(1, 1), name, 14, "#A21B2421");
        Label(dc, point, name, 14, "#CFDFD6AF");
    }

    private void Marker(DrawingContext dc, Km at, string code, string name, string color, bool active)
    {
        var p = Screen(at);
        dc.DrawRoundedRectangle(Brush("#EB16262A"), Stroke(color, active ? 2 : 1),
            new Rect(p.X - 13, p.Y - 8.5, 26, 17), 3, 3);
        Label(dc, p + new Vector(-5.5, -7.3), code, 10, color);
        if (name.Length > 0) Label(dc, p + new Vector(17, -10), name, 11, "#E4F2E7");
    }

    private readonly TileCache<(BitmapSource Image, int X, int Y, int Width, int Height), CroppedBitmap> imageCrops = new(8);

    private void DrawImagePart(DrawingContext dc, ImageSource image, Rect full, Rect part)
    {
        if (part.IsEmpty || full.Width <= 0 || full.Height <= 0 || image is not BitmapSource source) return;
        if (full.Width <= 6400 && full.Height <= 6400)
        {
            dc.DrawImage(source, full);
            return;
        }
        double pixelWidth = full.Width / source.PixelWidth, pixelHeight = full.Height / source.PixelHeight;
        int block = Math.Clamp((int)(768 / Math.Max(pixelWidth, pixelHeight)), 1, 16);
        int x = Math.Max(0, (int)Math.Floor((part.Left - full.Left) / pixelWidth / block) * block);
        int y = Math.Max(0, (int)Math.Floor((part.Top - full.Top) / pixelHeight / block) * block);
        int right = Math.Min(source.PixelWidth, (int)Math.Ceiling((part.Right - full.Left) / pixelWidth / block) * block);
        int bottom = Math.Min(source.PixelHeight, (int)Math.Ceiling((part.Bottom - full.Top) / pixelHeight / block) * block);
        int width = right - x, height = bottom - y;
        if (width <= 0 || height <= 0) return;
        var key = (source, x, y, width, height);
        if (!imageCrops.TryGet(key, out var crop))
        {
            crop = new CroppedBitmap(source, new Int32Rect(x, y, width, height));
            crop.Freeze();
            imageCrops.Add(key, crop);
        }
        dc.DrawImage(crop, new Rect(full.Left + x * pixelWidth, full.Top + y * pixelHeight,
            width * pixelWidth, height * pixelHeight));
    }

    private void DrawScale(DrawingContext dc)
    {
        bool local = !Global && Terrain.Detailed(MapDistance.Wrap(center));
        var (km, width) = MapDistance.Ruler(center, Scale, local, 155);
        double y = ActualHeight - 24;
        const double x = 24;
        dc.DrawRoundedRectangle(Brush("#CE132225"), null, new Rect(x - 8, y - 23, Math.Max(width + 16, 97), 35), 4, 4);
        Label(dc, new(x, y - 20), (local ? "" : "约 ") + MapDistance.Caption(km), 11, "#E3EBDF");
        Line(dc, new(x, y), new(x + width, y), "#E8EDDB", 1.6);
        Line(dc, new(x, y - 4), new(x, y + 3), "#E8EDDB", 1.6);
        Line(dc, new(x + width, y - 4), new(x + width, y + 3), "#E8EDDB", 1.6);
        Line(dc, new(x + width / 2, y - 2), new(x + width / 2, y + 2), "#E8EDDB", 1);
    }

    private void DrawLegend(DrawingContext dc)
    {
        if (!ShowLegend) return;
        const double width = 196, row = 19;
        double height = row * 6 + 12;
        double x = 26, y = Math.Max(10, ActualHeight - 24 - 35 - 10 - height);
        dc.DrawRoundedRectangle(Brush("#E0122027"), Stroke("#4B6473", 1),
            new Rect(x - 8, y - 8, width + 16, height), 5, 5);
        Label(dc, new(x, y - 2), "图例", 11, "#F0D5A8");
        double at = y + 18;
        foreach (var (text, draw) in new (string, Action<double>)[]
        {
            ("北约部队（蓝框）", line =>
            {
                dc.DrawRectangle(Brush("#143851"), Stroke("#78C9F5", 1.1), new Rect(x, line + 2, 13, 9));
                Line(dc, new(x + 1, line + 3), new(x + 12, line + 10), "#78C9F5", 1);
                Line(dc, new(x + 1, line + 10), new(x + 12, line + 3), "#78C9F5", 1);
            }),
            ("华约部队（红菱形）", line =>
            {
                dc.PushTransform(new TranslateTransform(x + 6, line + 6));
                dc.DrawGeometry(Brush("#51292E"), Stroke("#FF9A94", 1.1), HostileFrame);
                dc.Pop();
            }),
            ("建筑（褐块，不是部队）", line =>
                dc.DrawRectangle(Brush("#8F8677"), Stroke("#253034", .8), new Rect(x, line + 2, 13, 9))),
            ("交战射程 53 米（青色）", line => Line(dc, new(x, line + 6), new(x + 13, line + 6), "#74CCC2", 2)),
            ("占领区轮廓（金色）", line => Line(dc, new(x, line + 6), new(x + 13, line + 6), "#F0C895", 2)),
            ("交火接触（橙色短线）", line => Line(dc, new(x, line + 6), new(x + 13, line + 6), "#FFC061", 2.6))
        })
        {
            draw(at);
            Label(dc, new(x + 20, at), text, 10.5, "#DDEAF2");
            at += row;
        }
    }

    private void DrawLocator(DrawingContext dc)
    {
        double x = ActualWidth - 160;
        var frame = new Rect(x, ActualHeight - 92, 142, 71);
        dc.DrawImage(world, frame);
        dc.DrawRectangle(null, Stroke("#8896ABA2", 1), frame);
        var pin = Europe(frame);
        dc.DrawRectangle(null, Stroke("#F2BA72", 1.3), new Rect(pin.X - 5, pin.Y - 4, 10, 8));
        Label(dc, new(ActualWidth - 27, 14), "N", 12, "#E5E8D5", true);
        Line(dc, new(ActualWidth - 23, 32), new(ActualWidth - 23, 52), "#DDE5D5", 1.5);
        Line(dc, new(ActualWidth - 23, 32), new(ActualWidth - 28, 40), "#DDE5D5", 1.5);
        Line(dc, new(ActualWidth - 23, 32), new(ActualWidth - 18, 40), "#DDE5D5", 1.5);
    }

    protected override void OnRender(DrawingContext dc)
    {
        if (ActualWidth <= 0 || ActualHeight <= 0) return;
        base.OnRender(dc);
        DrawMap(dc);
    }

    private void DrawMap(DrawingContext dc)
    {
        var rect = new Rect(RenderSize);
        dc.PushClip(new RectangleGeometry(rect));
        dc.DrawRectangle(Brush("#152224"), null, rect);
        fadingTiles = false;
        double theaterOpacity = Blend(Scale, .26, .69);
        Rect theater = theaterOpacity <= 0 ? Rect.Empty : LocalBounds(new(0, 0), new(200, 200));
        if (theaterOpacity < 1 || !theater.Contains(rect))
        {
            DrawWorld(dc);
            double regional = Blend(Scale, .15, .53);
            if (regional > 0)
            {
                dc.PushOpacity(regional);
                DrawRegion(dc);
                dc.Pop();
            }
        }
        if (theaterOpacity > 0)
        {
            dc.PushOpacity(theaterOpacity);
            DrawLocal(dc, theater);
            if (ContoursVisible && Objectives is not null) DrawTheaterContours(dc, theater);
            dc.Pop();
        }
        if (Objectives is null)
        {
            DrawMovement(dc);
            DrawUnits(dc);
        }
        else
        {
            double operational = theaterOpacity * (FocusTown is null ? 1 : 1 - Blend(Scale, 360, 800));
            if (operational > 0)
            {
                dc.PushOpacity(operational);
                if (!FreeMap) DrawObjectives(dc);
                if (!DirectOrders) DrawFormations(dc);
                dc.Pop();
            }
            DrawTownScene(dc);
            if (FreeMap) DrawObjectives(dc);
            if (DirectOrders)
            {
                if (MassLayers) DrawMassLayers(dc);
                else if (!Global) DrawFormations(dc);
                DrawCommandRoute(dc);
                DrawMassOrderTarget(dc);
                DrawMassSelection(dc);
            }
        }
        DrawWorldMarker(dc);
        DrawMeasurement(dc);
        DrawScale(dc);
        DrawLegend(dc);
        if (theaterOpacity > 0)
        {
            dc.PushOpacity(theaterOpacity);
            DrawLocator(dc);
            dc.Pop();
        }
        if (MassLayers && !IsReview) DrawReports(dc);
        if (FreeMap) DrawSiteLabels(dc);
        if (DirectOrders && !IsReview) DrawRouteOverlay(dc);
        if (SitePicking)
        {
            dc.DrawRoundedRectangle(Brush("#EF10202B"), Stroke("#FFDA94", 1), new Rect(14, 14, 239, 30), 5, 5);
            Label(dc, new(26, 20), "标记据点   ·   左键落点   ·   Esc 取消", 12, "#FFDA94");
        }
        dc.Pop();
        if (fadingTiles) tileAnimation.Start();
        else tileAnimation.Stop();
    }

    internal string MeasureDrawing()
    {
        var report = new List<string>();
        Sample("World seam pan", 80, .041, i => MapDistance.Project(149 + i * .76, 25));
        Sample("Theater pan", 80, 5, i => new(68 + i * .82, 96));
        Sample("Close terrain pan", 80, 28, i => new(14 + i * 2.13, 75 + i * .27));
        return string.Join(Environment.NewLine, report);

        void Sample(string name, int count, double pixelsPerKm, Func<int, Km> path)
        {
            var visual = new DrawingVisual();
            void Frame(int index)
            {
                FrameMapCoordinate(path(index), pixelsPerKm);
                using var dc = visual.RenderOpen();
                DrawMap(dc);
            }
            Frame(0);
            var elapsed = new double[count];
            long bytes = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < count; i++)
            {
                long start = Stopwatch.GetTimestamp();
                Frame(i);
                elapsed[i] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            }
            long allocated = GC.GetAllocatedBytesForCurrentThread() - bytes;
            Array.Sort(elapsed);
            report.Add($"{name}: median {elapsed[count / 2]:F3} ms; p95 {elapsed[(int)(count * .95) - 1]:F3} ms; max {elapsed[^1]:F3} ms; {allocated / count:N0} B/frame.");
        }
    }

    internal async Task<bool> VerifyDetailLoad()
    {
        FrameMapCoordinate(new(100, 100), 45);
        _ = terrainTiles.Request(2, 2, true);
        for (int i = 0; i < 40 && !terrainTiles.HasFullResolution(2, 2); i++)
        {
            await Task.Delay(25);
            _ = terrainTiles.Request(2, 2, true);
        }
        return terrainTiles.HasFullResolution(2, 2);
    }

    internal Rect TheaterLayerBounds => Scale <= .26 ? Rect.Empty : LocalBounds(new(0, 0), new(200, 200));
}
