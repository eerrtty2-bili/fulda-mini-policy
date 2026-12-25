using System.Text.Json;

namespace SilentCorridor;

internal sealed class HeadlessEnv
{
    internal const string SchemaVersion = "2.1.0";
    internal const int UnitFeatDim = 40;
    internal const int CtxPerSide = 64;          // 8x8 geographic context summary tokens per side
    internal const int SlotFeatDim = 36;
    internal const int CandCount = 256;          // 16x16 neutral terrain candidate points (not objectives!)
    internal const int ObjFeatDim = 16;          // features per terrain candidate point
    internal const int DefaultBudgetK = 5000;

    // Candidate terrain grid geometry (16x16 evenly spaced points)
    internal const double CandX0 = 40, CandX1 = 160, CandY0 = 20, CandY1 = 180;
    internal const double CandCellW = (CandX1 - CandX0) / 16.0;  // 8 km
    internal const double CandCellH = (CandY1 - CandY0) / 16.0;  // 10 km
    internal const double CandHalfWNorm = CandCellW * 0.5 / 200.0; // 0.02
    internal const double CandHalfHNorm = CandCellH * 0.5 / 200.0; // 0.025

    // Context grid 8x8 geometry
    private const double CtxX0 = 40, CtxX1 = 160, CtxY0 = 10, CtxY1 = 190;
    private static readonly double CtxCellW = (CtxX1 - CtxX0) / 8.0;
    private static readonly double CtxCellH = (CtxY1 - CtxY0) / 8.0;

    internal static readonly string[] UnitFeatureNames =
    [
        "x_norm","y_norm","strength","alive","is_tank","duty_norm","personnel_norm","order_norm","manual","scouting",
        "dest_dx_10km","dest_dy_10km","dist_dest_20km","route_count_10","pins_count_10","target_set","battalion_norm",
        "company_norm","platoon_norm","squad_norm","slot_in_bn_norm","contact_active","elevation_500m","side_is_nato",
        "offset_bn_dx_2km","offset_bn_dy_2km","is_attack_order","reserved_27","near_enemy_2km","near_friend_2km",
        "terrain_slope_norm","terrain_rate_role","terrain_exposure","in_town","local_force_balance","time_frac",
        "day_sin","day_cos","bn_alive_frac","is_support_cmd"
    ];

    private static bool gridsReady;
    private static float[,] gElev = new float[200, 200];
    private static float[,] gSlope = new float[200, 200];
    private static float[,] gRateMech = new float[200, 200];
    private static float[,] gRateArmor = new float[200, 200];
    private static float[,] gExp = new float[200, 200];
    private static byte[,] gTown = new byte[1000, 1000];
    private static double[] sCandX = Array.Empty<double>(), sCandY = Array.Empty<double>(), sCandFav = Array.Empty<double>(), sCandRate = Array.Empty<double>();
    private static float[] sCandStatic = Array.Empty<float>();
    private static (double X, double Y)[] sHotspots = Array.Empty<(double, double)>();

    private MassFieldSimulation? battle;
    private MassRoster? roster;
    private ScriptTeachers? teachers;
    private ScriptTeachers Teachers => teachers ??= new ScriptTeachers(battle!, sCandX, sCandY, sCandFav, sCandRate);

    private int cmdBudget = DefaultBudgetK;
    private readonly Dictionary<(int Side, int Slot), (int Cmd, float X, float Y, int Tick)> lastIssued = new();
    private int[] claimStamp = new int[MassFieldSimulation.PerSide * 2];
    private int decisionSerial = 1;
    private List<int>[] unitBuckets = new List<int>[64 * 64];
    private readonly float[] lastFavHold = new float[2];
    private float[] prevFavScore = [0f, 0f];
    private float[] prevFavHoldSec = [0f, 0f];
    private float prevMeanTerrainFav0, prevMeanTerrainFav1;
    private long prevLoss0, prevLoss1;

    private int teacherStyle0 = 0, teacherStyle1 = 1;
    private string formationMode = "scenario";
    private bool[] builtinSide = [false, false];
    private int decisionSeconds = 120, maxSeconds = 172800, winHoldSeconds = 21600;
    private float lossShareWin = 0.30f, annihilationFrac = 0.20f, minTotalLossForRatio = 12000f;
    private int lastCtrl0, lastCtrl1;
    private float wCas = 1.0f, wTerrain = 0.2f, wHold = 0.1f, wTerm = 10.0f;
    private readonly float[] favHoldSec = new float[2];

    private const int BucketCells = 64, BucketOrigin = -10, BucketCellKm = 4; // 4km buckets covering [-10, 246) km
    private readonly List<int>[] buckets = new List<int>[BucketCells * BucketCells];

    public HeadlessEnv()
    {
        for (int i = 0; i < buckets.Length; i++) buckets[i] = new List<int>(32);
        for (int i = 0; i < claimStamp.Length; i++) claimStamp[i] = -1;
    }

    public int NE => MassFieldSimulation.PerSide * 2;
    public int CmdBudget => cmdBudget;
    public int CtxCount => CtxPerSide;

    private static void EnsureTerrainGrids()
    {
        if (gridsReady) return;
        var ft = new CampaignTerrain(CampaignCatalog.Instance);
        for (int y = 0; y < 200; y++)
        for (int x = 0; x < 200; x++)
        {
            var pt = new Km(x + 0.5, y + 0.5);
            gElev[x, y] = (float)(Terrain.Elevation(pt) / 500.0);
            gSlope[x, y] = (float)(Terrain.Slope(pt) / 30.0);
            gExp[x, y] = (float)ft.Exposure(pt, null);
            gRateMech[x, y] = (float)ft.Rate(pt, null, FormationRole.Mechanized);
            gRateArmor[x, y] = (float)ft.Rate(pt, null, FormationRole.Armor);
        }
        var grounds = TownLayouts.All.Select(TownGround.For).ToArray();
        for (int iy = 0; iy < 1000; iy++)
        for (int ix = 0; ix < 1000; ix++)
        {
            var pt = new Km((ix + 0.5) / 5.0, (iy + 0.5) / 5.0);
            byte inT = 0;
            for (int t = 0; t < grounds.Length; t++) if (grounds[t].Covers(pt)) { inT = 1; break; }
            gTown[ix, iy] = inT;
        }

        // Build 256 neutral terrain candidate feature vectors (NO pre-marked objectives)
        sCandX = new double[CandCount]; sCandY = new double[CandCount];
        sCandFav = new double[CandCount]; sCandRate = new double[CandCount];
        sCandStatic = new float[CandCount * ObjFeatDim];
        for (int r = 0; r < 16; r++)
        for (int c = 0; c < 16; c++)
        {
            int idx = r * 16 + c;
            double x = CandX0 + (c + 0.5) * CandCellW, y = CandY0 + (r + 0.5) * CandCellH;
            sCandX[idx] = x; sCandY[idx] = y;
            int gx = Math.Clamp((int)x, 0, 199), gy = Math.Clamp((int)y, 0, 199);
            // Local prominence vs 5km surroundings
            double localMean = 0; int n = 0;
            for (int dy = -4; dy <= 4; dy += 2)
            for (int dx = -4; dx <= 4; dx += 2)
            {
                int xx = Math.Clamp(gx + dx, 0, 199), yy = Math.Clamp(gy + dy, 0, 199);
                localMean += gElev[xx, yy] * 500.0; n++;
            }
            localMean /= n;
            double promM = Terrain.Elevation(new Km(x, y)) - localMean;
            float town = gTown[gx * 5, gy * 5];
            double rate = gRateMech[gx, gy], exp = gExp[gx, gy];
            double fav = (promM / 60.0) + (1.0 - exp) * 1.5 + (rate - 0.7) * 1.5 + town * 0.5;
            sCandFav[idx] = fav; sCandRate[idx] = rate;
            int o = idx * ObjFeatDim;
            sCandStatic[o + 0] = (float)(x / 200.0); sCandStatic[o + 1] = (float)(y / 200.0);
            sCandStatic[o + 2] = gElev[gx, gy]; sCandStatic[o + 3] = gSlope[gx, gy];
            sCandStatic[o + 4] = (float)rate; sCandStatic[o + 5] = (float)exp;
            sCandStatic[o + 6] = town; sCandStatic[o + 7] = (float)(promM / 100.0);
            sCandStatic[o + 8] = (float)(fav / 3.0);
            // cols 9..15 reserved static context (distance from map center etc.)
            sCandStatic[o + 9] = (float)((x - 100.0) / 100.0); sCandStatic[o + 10] = (float)((y - 100.0) / 100.0);
        }

        // Auto-computed terrain hotspots (for 6h favorable-terrain hold rule; never given to model as objectives)
        var ranked = Enumerable.Range(0, CandCount).OrderByDescending(i => sCandFav[i]).Take(64).ToList();
        sHotspots = ranked.Select(idx => (sCandX[idx], sCandY[idx])).ToArray();
        gridsReady = true;
    }

    public object Reset(JsonElement cfg)
    {
        if (cfg.ValueKind != JsonValueKind.Object) cfg = JsonDocument.Parse("{}").RootElement;
        EnsureTerrainGrids();
        cmdBudget = Math.Clamp(GetInt(cfg, "cmdBudget", DefaultBudgetK), 1, 5000);

        string mode = GetString(cfg, "mode", "scenario");
        formationMode = GetString(cfg, "formationMode", "scenario");
        teacherStyle0 = GetInt(cfg, "teacherStyle0", 0);
        teacherStyle1 = GetInt(cfg, "teacherStyle1", 0);
        if (cfg.TryGetProperty("teacherStyles", out var ts) && ts.ValueKind == JsonValueKind.Array && ts.GetArrayLength() >= 2)
        {
            teacherStyle0 = ts[0].GetInt32(); teacherStyle1 = ts[1].GetInt32();
        }
        if (cfg.TryGetProperty("builtinSides", out var bs) && bs.ValueKind == JsonValueKind.Array && bs.GetArrayLength() >= 2)
            builtinSide = [bs[0].GetBoolean(), bs[1].GetBoolean()];
        else builtinSide = [false, false];

        decisionSeconds = GetInt(cfg, "decisionSeconds", 120);
        maxSeconds = GetInt(cfg, "maxSeconds", 172800);          // 48h default
        winHoldSeconds = GetInt(cfg, "winHoldSeconds", 21600);   // 6h favorable terrain hold
        lossShareWin = GetFloat(cfg, "lossShareWin", 0.30f);     // own loss share <=0.30 -> 7:3 suppression; 0.20 -> 8:2
        annihilationFrac = GetFloat(cfg, "annihilationFrac", 0.20f);
        minTotalLossForRatio = GetFloat(cfg, "minTotalLossForRatio", 12000f);
        if (cfg.TryGetProperty("reward", out var rw) && rw.ValueKind == JsonValueKind.Object)
        {
            wCas = GetFloat(rw, "casualty", 1.0f); wTerrain = GetFloat(rw, "terrain", 0.2f);
            wHold = GetFloat(rw, "hold", 0.1f); wTerm = GetFloat(rw, "terminal", 10.0f);
        }

        lastIssued.Clear();
        teachers = null;
        Array.Clear(favHoldSec);
        int seed = GetInt(cfg, "seed", 0);
        if (mode == "scenario")
        {
            var scenario = LoadScenario(GetString(cfg, "scenarioId", "mass-corridor"), cfg.TryGetProperty("scenarioPath", out var sp) ? sp.GetString() : null);
            battle = new MassFieldSimulation(scenario, freePlay: false) { AutoCommand = false, PlayerSide = MassSide.Nato };
        }
        else
        {
            battle = new MassFieldSimulation(null, freePlay: true) { AutoCommand = false, PlayerSide = MassSide.Nato };
            battle.EnterFreePlay();
            // No artificial objective sites added to map. Pure terrain & force simulation.
        }
        // Clean start for non-builtin controlled sides: manual orders only, no auto script override.
        for (int sIdx = 0; sIdx < 2; sIdx++)
            if (!builtinSide[sIdx])
            {
                var sideIds = new int[MassFieldSimulation.PerSide];
                for (int u = 0; u < sideIds.Length; u++) sideIds[u] = sIdx * MassFieldSimulation.PerSide + u;
                battle.HoldEntities(sideIds, false);
            }
        battle.SetManualMovementScanFlags(false);

        if (builtinSide[0] && !builtinSide[1]) battle.PlayerSide = MassSide.WarsawPact;
        else battle.PlayerSide = MassSide.Nato;
        if (builtinSide[0] && builtinSide[1]) battle.AutoCommand = true;

        if (cfg.TryGetProperty("sideStrengthScale", out var ss) && ss.ValueKind == JsonValueKind.Array && ss.GetArrayLength() >= 2)
        {
            float s0S = ss[0].GetSingle(), s1S = ss[1].GetSingle();
            foreach (var u in battle.Units)
                u.Strength = u.Strength <= 0 ? 0 : Math.Clamp(u.Strength * (u.Side == 0 ? s0S : s1S), 0, 1);
        }

        roster = new MassRoster();
        battle.Connect(roster, -1, initialReport: false);
        ApplyFormation(formationMode, seed);
        battle.ForceRecountNow();
        var (l0, l1) = battle.CumulativeLosses();
        prevLoss0 = l0; prevLoss1 = l1;
        prevMeanTerrainFav0 = MeanTerrainFavOfOwn(0); prevMeanTerrainFav1 = MeanTerrainFavOfOwn(1);
        return new
        {
            ok = true, schemaVersion = SchemaVersion, seed, mode, formationMode, cmdBudget, slotsPerSide = CtxPerSide,
            contextMode = "geographic_8x8_summary", nEntities = NE, nTerrainCandidates = CandCount,
            ticks = battle.Ticks, numCommands = 5,
            maxSeconds, winHoldSeconds, lossShareWin, annihilationFrac, minTotalLossForRatio,
            candHalfNorm = new[] { CandHalfWNorm, CandHalfHNorm },
            scopeRadiiKm = OrderPoints.ScopeRadiiKm,
            rulesHash = File.Exists(GameFiles.CampaignCatalog) ? FrameIO.Sha256Hex(GameFiles.CampaignCatalog) : "unknown",
            teacherFeatDim = OrderPoints.RecordWidth
        };
    }

    private static OperationScenario LoadScenario(string id, string? explicitPath)
    {
        if (!string.IsNullOrEmpty(explicitPath))
            return JsonSerializer.Deserialize<OperationScenario>(File.ReadAllText(explicitPath), OperationScenarios.Json)!;
        foreach (string path in Directory.EnumerateFiles(GameFiles.Scenarios, "*.json").OrderBy(x => x, StringComparer.Ordinal))
        {
            var s = JsonSerializer.Deserialize<OperationScenario>(File.ReadAllText(path), OperationScenarios.Json)!;
            if (s.Id == id) return s;
        }
        throw new FileNotFoundException($"剧本 {id} 不在 {GameFiles.Scenarios}");
    }

    private static int GetInt(JsonElement e, string k, int def) => e.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : def;
    private static float GetFloat(JsonElement e, string k, float def) => e.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetSingle() : def;
    private static string GetString(JsonElement e, string k, string def) => e.TryGetProperty(k, out var v) ? v.GetString() ?? def : def;

    public void ObserveArrays(out float[] unitFeat, out float[] slotFeat, out float[] objFeat, out float[] teacher)
    {
        if (battle is null || roster is null) throw new InvalidOperationException("尚未 reset");
        int n = NE;
        unitFeat = new float[n * UnitFeatDim];
        slotFeat = new float[2 * CtxPerSide * SlotFeatDim];
        objFeat = new float[CandCount * ObjFeatDim];
        Array.Copy(sCandStatic, objFeat, sCandStatic.Length);
        teacher = new float[2 * labelTeacherK * OrderPoints.RecordWidth];

        float timeFrac = maxSeconds > 0 ? Math.Min(2f, battle.Ticks / (float)maxSeconds) : 0f;
        double dayAngle = 2.0 * Math.PI * (((8.0 * 3600 + battle.Ticks) % 86400) / 86400.0);
        float daySin = (float)Math.Sin(dayAngle), dayCos = (float)Math.Cos(dayAngle);

        var units = battle.Units;
        var dGrid0 = new int[160 * 160];
        var dGrid1 = new int[160 * 160];
        for (int i = 0; i < n; i++)
        {
            if (units[i].Strength <= 0) continue;
            int gx = Math.Clamp((int)((units[i].Position.X + 20) / 2.0), 0, 159);
            int gy = Math.Clamp((int)((units[i].Position.Y + 20) / 2.0), 0, 159);
            if (units[i].Side == 0) dGrid0[gy * 160 + gx]++; else dGrid1[gy * 160 + gx]++;
        }
        // Context cell accumulators per side: 64 cells x 16 accum values
        var ctxAcc = new float[2, CtxPerSide, 18];
        for (int i = 0; i < n; i++)
        {
            var u = units[i];
            int o = i * UnitFeatDim;
            float x = (float)(u.Position.X / 200.0), y = (float)(u.Position.Y / 200.0);
            bool alive = u.Strength > 0;
            int gx = Math.Clamp((int)u.Position.X, 0, 199), gy = Math.Clamp((int)u.Position.Y, 0, 199);
            int dgx = Math.Clamp((int)((u.Position.X + 20) / 2.0), 0, 159);
            int dgy = Math.Clamp((int)((u.Position.Y + 20) / 2.0), 0, 159);
            int eCnt = 0, fCnt = 0;
            for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++)
            {
                int qx = dgx + dx, qy = dgy + dy;
                if (qx < 0 || qy < 0 || qx >= 160 || qy >= 160) continue;
                int idx2 = qy * 160 + qx;
                if (u.Side == 0) { eCnt += dGrid1[idx2]; fCnt += dGrid0[idx2]; }
                else { eCnt += dGrid0[idx2]; fCnt += dGrid1[idx2]; }
            }
            fCnt -= 1;
            arrUnitStatic(u, unitFeat, o, x, y, alive, gx, gy, timeFrac, daySin, dayCos, eCnt, fCnt);
            if (!alive) continue;

            int cx = Math.Clamp((int)((u.Position.X - CtxX0) / CtxCellW), 0, 7);
            int cy = Math.Clamp((int)((u.Position.Y - CtxY0) / CtxCellH), 0, 7);
            int cell = cy * 8 + cx;
            int side = u.Side;
            ctxAcc[side, cell, 0] += 1f; // count
            int d = (int)u.Duty;
            if (d >= 0 && d < 5) ctxAcc[side, cell, 1 + d] += 1f; // duty counts in slots 1..5
            ctxAcc[side, cell, 6] += (int)u.Order; // sum order
            if (u.Scouting) ctxAcc[side, cell, 7] += 1f;
            if (u.Manual) ctxAcc[side, cell, 8] += 1f;
            if (battle.Ticks < u.ContactUntil) ctxAcc[side, cell, 9] += 1f;
            double wx = MapDistance.NearestCopy(u.Destination.X, u.Position.X);
            ctxAcc[side, cell, 10] += (float)((wx - u.Position.X) / 10.0);
            ctxAcc[side, cell, 11] += (float)((u.Destination.Y - u.Position.Y) / 10.0);
            ctxAcc[side, cell, 12] += u.Strength;
        }

        for (int side = 0; side < 2; side++)
        {
            for (int cell = 0; cell < CtxPerSide; cell++)
            {
                int so = (side * CtxPerSide + cell) * SlotFeatDim;
                int c = cell % 8, r = cell / 8;
                float cxNorm = (float)((CtxX0 + (c + 0.5) * CtxCellW) / 200.0);
                float cyNorm = (float)((CtxY0 + (r + 0.5) * CtxCellH) / 200.0);
                float cnt = ctxAcc[side, cell, 0];
                slotFeat[so + 0] = cxNorm; slotFeat[so + 1] = cyNorm;
                slotFeat[so + 2] = Math.Min(3f, cnt / 2000f); // own unit entity density scaled
                float inv = 1.0f / Math.Max(1f, cnt);
                for (int d = 0; d < 4; d++) slotFeat[so + 3 + d] = ctxAcc[side, cell, 1 + d] * inv; // inf, armor, recon, cmd
                slotFeat[so + 7] = ctxAcc[side, cell, 5] * inv; // support
                slotFeat[so + 8] = ctxAcc[side, cell, 6] * inv / 4.0f; // mean order
                slotFeat[so + 9] = ctxAcc[side, cell, 7] * inv; // scouting frac
                slotFeat[so + 10] = ctxAcc[side, cell, 8] * inv; // manual frac
                slotFeat[so + 11] = ctxAcc[side, cell, 9] * inv; // in combat frac
                slotFeat[so + 12] = ctxAcc[side, cell, 10] * inv; // mean dest dx
                slotFeat[so + 13] = ctxAcc[side, cell, 11] * inv; // mean dest dy
                slotFeat[so + 14] = ctxAcc[side, cell, 12] * inv; // mean strength

                int cellCenterGx = Math.Clamp((int)(CtxX0 + (c + 0.5) * CtxCellW), 0, 199);
                int cellCenterGy = Math.Clamp((int)(CtxY0 + (r + 0.5) * CtxCellH), 0, 199);
                slotFeat[so + 15] = gElev[cellCenterGx, cellCenterGy];
                slotFeat[so + 16] = gSlope[cellCenterGx, cellCenterGy];
                slotFeat[so + 17] = gRateMech[cellCenterGx, cellCenterGy];
                slotFeat[so + 18] = gExp[cellCenterGx, cellCenterGy];
                slotFeat[so + 19] = gTown[cellCenterGx * 5, cellCenterGy * 5];

                // Known enemy reports around cell center
                int repCnt = 0; float minDist = 30f;
                for (int other = 0; other < MassFieldSimulation.BattalionsPerSide; other++)
                {
                    var rep = battle.ReportFor((1 - side) * MassFieldSimulation.BattalionsPerSide + other);
                    if (rep is not { } rp) continue;
                    double dwx = MapDistance.NearestCopy(rp.Position.X, cellCenterGx);
                    double dx = dwx - cellCenterGx, dy = rp.Position.Y - cellCenterGy;
                    double d = Math.Sqrt(dx * dx + dy * dy);
                    if (d < 18.0) repCnt++;
                    if (d < minDist) minDist = (float)d;
                }
                slotFeat[so + 20] = Math.Min(1f, repCnt / 10.0f);
                slotFeat[so + 21] = Math.Min(1f, minDist / 30.0f);
                slotFeat[so + 22] = timeFrac; slotFeat[so + 23] = daySin; slotFeat[so + 24] = dayCos;
                // Signed depth relative to center line toward enemy (positive = forward)
                double centerXKm = CtxX0 + (c + 0.5) * CtxCellW;
                slotFeat[so + 25] = (side == 0 ? (float)(centerXKm - 100) : (float)(100 - centerXKm)) / 50.0f;
                // 26..35 reserved ext
            }
        }

        var r0 = Teachers.ComputeBudgetOrders(0, labelTeacherK, teacherStyle0);
        Array.Copy(r0, 0, teacher, 0, r0.Length);
        var r1 = Teachers.ComputeBudgetOrders(1, labelTeacherK, teacherStyle1);
        Array.Copy(r1, 0, teacher, r1.Length, r1.Length);
    }

    private void arrUnitStatic(MassEntity u, float[] arr, int o, float x, float y, bool alive, int gx, int gy, float timeFrac, float daySin, float dayCos, int eCnt, int fCnt)
    {
        arr[o] = x; arr[o + 1] = y; arr[o + 2] = u.Strength; arr[o + 3] = alive ? 1f : 0f;
        arr[o + 4] = u.IsTank ? 1f : 0f; arr[o + 5] = (int)u.Duty / 4f; arr[o + 6] = u.Personnel / 4f;
        arr[o + 7] = (int)u.Order / 4f; arr[o + 8] = u.Manual ? 1f : 0f; arr[o + 9] = u.Scouting ? 1f : 0f;
        if (alive)
        {
            double wx = MapDistance.NearestCopy(u.Destination.X, u.Position.X);
            arr[o + 10] = (float)((wx - u.Position.X) / 10.0); arr[o + 11] = (float)((u.Destination.Y - u.Position.Y) / 10.0);
            arr[o + 12] = (float)(u.Position.Distance(MapDistance.NearestCopy(u.Destination, u.Position)) / 20.0);
        }
        arr[o + 13] = u.Route.Count / 10f; arr[o + 14] = u.Pins.Count / 10f; arr[o + 15] = u.TargetFirst >= 0 ? 1f : 0f;
        arr[o + 16] = (u.Battalion) / 199f; arr[o + 17] = u.Company / 4f; arr[o + 18] = u.Platoon / 1f; arr[o + 19] = u.Squad / 4f;
        arr[o + 20] = (u.Id % MassFieldSimulation.BattalionSize) / 499f;
        arr[o + 21] = battle!.Ticks < u.ContactUntil ? 1f : 0f; arr[o + 22] = gElev[gx, gy]; arr[o + 23] = u.Side == 0 ? 1f : 0f;
        arr[o + 24] = (float)((u.Position.X - 100) / 20.0); arr[o + 25] = (float)((u.Position.Y - 100) / 20.0);
        arr[o + 26] = u.Order == MassOrder.Attack ? 1f : 0f; arr[o + 27] = 0f;
        // Local combat context via coarse position offsets approximated quickly
        arr[o + 28] = alive ? Math.Min(2f, eCnt / 200f) : 0f;
        arr[o + 29] = alive ? Math.Min(3f, fCnt / 300f) : 0f;
        arr[o + 30] = alive ? gSlope[gx, gy] : 0f;
        arr[o + 31] = alive ? (u.IsTank ? gRateArmor[gx, gy] : gRateMech[gx, gy]) : 0f;
        arr[o + 32] = alive ? gExp[gx, gy] : 0f;
        arr[o + 33] = (alive && gTown[gx * 5, gy * 5] != 0) ? 1f : 0f;
        arr[o + 34] = alive ? Math.Clamp((float)Math.Log((fCnt + 10.0) / (eCnt + 10.0)) / 3.0f, -1.5f, 1.5f) : 0f;
        arr[o + 35] = timeFrac; arr[o + 36] = daySin; arr[o + 37] = dayCos; arr[o + 38] = alive ? 1f : 0f;
        arr[o + 39] = (u.Duty == PersonnelDuty.Support || u.Duty == PersonnelDuty.Command) ? 1f : 0f;
    }

    public (Dictionary<string, object> header, byte[] binary) Observe()
    {
        ObserveArrays(out var unitFeat, out var slotFeat, out var objFeat, out var teacher);
        int n = NE, sc = CtxPerSide;
        byte[] bin = ConcatFloats(unitFeat, slotFeat, objFeat, teacher);
        var header = BaseObsHeader(n, sc);
        // Serialize binary with exact offsets
        return (header, bin);
    }

    private Dictionary<string, object> BaseObsHeader(int n, int sc) => new()
    {
        ["ok"] = true, ["schemaVersion"] = SchemaVersion, ["ticks"] = battle!.Ticks,
        ["unitOffset"] = 0, ["slotOffset"] = n * UnitFeatDim,
        ["objOffset"] = n * UnitFeatDim + 2 * sc * SlotFeatDim,
        ["teacherOffset"] = n * UnitFeatDim + 2 * sc * SlotFeatDim + CandCount * ObjFeatDim,
        ["nEntities"] = n, ["slotsPerSide"] = sc, ["nObjectives"] = CandCount, // nObjectives field reused for candidate count C
        ["unitFeatDim"] = UnitFeatDim, ["slotFeatDim"] = SlotFeatDim, ["objFeatDim"] = ObjFeatDim,
        ["cmdBudget"] = cmdBudget, ["teacherFeatDim"] = OrderPoints.RecordWidth, ["teacherRows"] = 2 * labelTeacherK,
        ["candHalfNorm"] = new[] { CandHalfWNorm, CandHalfHNorm },
        ["scopeRadiiKm"] = OrderPoints.ScopeRadiiKm,
        ["formationMode"] = formationMode
    };

    private static byte[] ConcatFloats(params float[][] arrays)
    {
        int total = arrays.Sum(a => a.Length);
        byte[] bytes = new byte[total * 4];
        int offset = 0;
        foreach (var a in arrays)
        {
            Buffer.BlockCopy(a, 0, bytes, offset, a.Length * 4);
            offset += a.Length * 4;
        }
        return bytes;
    }

    // Main budgeted step. External records arrays each length cmdBudget*8 for specified sides.
    public (Dictionary<string, object> header, byte[] binary) StepBudget(float[]? s0Recs, float[]? s1Recs,
        bool useTeacher0, bool useTeacher1, int? stepsOverride, float applyThreshold = 0.5f)
    {
        if (battle is null) throw new InvalidOperationException("尚未 reset");
        int orders0 = 0, orders1 = 0;
        int teacherExecK = Math.Min(cmdBudget, 64);
        float[]? effS0 = useTeacher0 ? Teachers.ComputeBudgetOrders(0, teacherExecK, teacherStyle0) : s0Recs;
        float[]? effS1 = useTeacher1 ? Teachers.ComputeBudgetOrders(1, teacherExecK, teacherStyle1) : s1Recs;
        if (effS0 is not null && !builtinSide[0]) orders0 = ApplyBudgetOrders(0, effS0);
        if (effS1 is not null && !builtinSide[1]) orders1 = ApplyBudgetOrders(1, effS1);

        // Record hotspot control before running
        int heldSideBefore = MajorityHotspotHolder();
        float[] tfBefore0 = [MeanTerrainFavOfOwn(0)], tfBefore1 = [MeanTerrainFavOfOwn(1)];

        int steps = stepsOverride ?? decisionSeconds;
        battle.SetManualMovementScanFlags(false); // native remote stride acceleration; unit.Manual still protects AI orders
        battle.Run(steps);
        battle.SetManualMovementScanFlags(true);

        // Accumulate 6h favorable-terrain hold time only if same side controls majority before & after
        int heldSideAfter = MajorityHotspotHolder();
        if (heldSideBefore >= 0 && heldSideBefore == heldSideAfter) favHoldSec[heldSideAfter] += steps;
        else { favHoldSec[0] = 0; favHoldSec[1] = 0; }

        var (l0, l1) = battle.CumulativeLosses();
        var (a0, a1) = battle.AlivePersonnel();
        float dCas = wCas * (((l1 - prevLoss1) - (l0 - prevLoss0)) / 1000.0f);
        float t0f = MeanTerrainFavOfOwn(0), t1f = MeanTerrainFavOfOwn(1);
        float rT0 = wTerrain * (t0f - prevMeanTerrainFav0), rT1 = wTerrain * (t1f - prevMeanTerrainFav1);
        prevLoss0 = l0; prevLoss1 = l1; prevMeanTerrainFav0 = t0f; prevMeanTerrainFav1 = t1f;
        float rHold0 = wHold * (favHoldSec[0] - prevFavHoldSec[0]) / 60.0f;
        float rHold1 = wHold * (favHoldSec[1] - prevFavHoldSec[1]) / 60.0f;
        prevFavHoldSec[0] = favHoldSec[0]; prevFavHoldSec[1] = favHoldSec[1];

        long totAlive = a0 + a1;
        _ = totAlive;
        int? winner = ComputeSuppressionOrFavWinner(a0, a1, l0, l1);
        bool done = winner.HasValue || (maxSeconds > 0 && battle.Ticks >= maxSeconds);
        float r0 = dCas + rT0 + rHold0, r1 = -dCas + rT1 + rHold1;
        if (done && winner.HasValue)
        {
            r0 += wTerm * (winner.Value == 0 ? 1f : -1f);
            r1 += wTerm * (winner.Value == 1 ? 1f : -1f);
        }
        else if (done && !winner.HasValue)
        {
            // Timeout judged by exchange ratio (lower own loss share better)
            float share0 = l0 / (float)Math.Max(1, l0 + l1), share1 = l1 / (float)Math.Max(1, l0 + l1);
            int tw = share0 < share1 - 1e-4 ? 0 : (share1 < share0 - 1e-4 ? 1 : -1);
            winner = tw >= 0 ? tw : null;
            if (tw == 0) { r0 += wTerm; r1 -= wTerm; } else if (tw == 1) { r1 += wTerm; r0 -= wTerm; }
        }


        ObserveArrays(out var uf, out var sf, out var of, out var tf);
        byte[] bin = ConcatFloats(uf, sf, of, tf);
        var dict = BaseObsHeader(uf.Length / UnitFeatDim, CtxPerSide);
        dict["reward"] = new[] { r0, r1 }; dict["done"] = done;
        dict["winner"] = winner.HasValue ? winner.Value : -1;
        dict["cumLosses"] = new[] { l0, l1 }; dict["alivePersonnel"] = new[] { a0, a1 };
        dict["favHoldHours"] = new[] { Math.Round(favHoldSec[0] / 3600.0, 3), Math.Round(favHoldSec[1] / 3600.0, 3) };
        dict["favCtrl"] = new[] { lastCtrl0, lastCtrl1 };
        dict["minTotalLossForRatio"] = minTotalLossForRatio;
        dict["ordersExecuted"] = new[] { orders0, orders1 };
        dict["budgetK"] = cmdBudget;
        return (dict, bin);
    }

    private int? ComputeSuppressionOrFavWinner(long a0, long a1, long l0, long l1)
    {
        if (battle is null) return null;
        // 1) Annihilation / overwhelming suppression of enemy personnel below annihilationFrac of 100k initial
        if (a1 <= 100000 * annihilationFrac && a0 > a1) return 0;
        if (a0 <= 100000 * annihilationFrac && a1 > a0) return 1;
        // 2) 7:3 / 8:2 casualty-share suppression (own loss share <= threshold) with minimum engagement size
        long totL = l0 + l1;
        if (totL >= minTotalLossForRatio)
        {
            double share0 = l0 / (double)totL, share1 = l1 / (double)totL;
            if (share0 <= lossShareWin && share1 >= 1.0 - lossShareWin && l1 > l0) return 0;
            if (share1 <= lossShareWin && share0 >= 1.0 - lossShareWin && l0 > l1) return 1;
        }
        // 3) 6h continuous majority favorable-terrain control
        for (int s = 0; s < 2; s++)
            if (favHoldSec[s] >= winHoldSeconds)
            {
                int other = 1 - s;
                if (favHoldSec[other] < winHoldSeconds) return s;
            }
        return null;
    }

    private int MajorityHotspotHolder()
    {
        lastCtrl0 = 0; lastCtrl1 = 0;
        if (battle is null || sHotspots.Length == 0) return -1;
        var units = battle.Units;
        int nH = sHotspots.Length;
        var p0 = new double[nH];
        var p1 = new double[nH];
        const double R2 = 8.0 * 8.0;
        for (int i = 0; i < units.Count; i++)
        {
            var u = units[i];
            if (u.Strength <= 0) continue;
            double ux = u.Position.X, uy = u.Position.Y;
            double men = u.Personnel * u.Strength;
            for (int h = 0; h < nH; h++)
            {
                double wx = MapDistance.NearestCopy(ux, sHotspots[h].X);
                double dx = wx - sHotspots[h].X, dy = uy - sHotspots[h].Y;
                if (dx * dx + dy * dy <= R2)
                {
                    if (u.Side == 0) p0[h] += men; else p1[h] += men;
                }
            }
        }
        for (int h = 0; h < nH; h++)
        {
            if (p0[h] >= 80.0 && p0[h] > p1[h] * 1.2) lastCtrl0++;
            else if (p1[h] >= 80.0 && p1[h] > p0[h] * 1.2) lastCtrl1++;
        }
        int req = nH / 2 + 1;
        if (lastCtrl0 >= req) return 0;
        if (lastCtrl1 >= req) return 1;
        return -1;
    }

    private void ApplyFormation(string fm, int seed)
    {
        if (battle is null) return;
        var units = battle.Units;
        int bSize = MassFieldSimulation.BattalionSize;
        int totalGroups = 2 * MassFieldSimulation.BattalionsPerSide;
        var sumX = new double[totalGroups]; var sumY = new double[totalGroups]; var cnt = new int[totalGroups];
        for (int i = 0; i < units.Count; i++)
        {
            var u = units[i];
            if (u.Strength <= 0) continue;
            int g = u.Id / bSize;
            if (g < 0 || g >= totalGroups) continue;
            sumX[g] += u.Position.X; sumY[g] += u.Position.Y; cnt[g]++;
        }
        var cx = new double[totalGroups]; var cy = new double[totalGroups]; var active = new bool[totalGroups];
        for (int g = 0; g < totalGroups; g++)
            if (cnt[g] > 0) { cx[g] = sumX[g] / cnt[g]; cy[g] = sumY[g] / cnt[g]; active[g] = true; }

        if (fm == "wide" || fm == "scrambled")
        {
            var rng = new Random(unchecked(seed * 104729 + 991));
            var nx = new double[totalGroups]; var ny = new double[totalGroups];
            var placedX = new List<double>(); var placedY = new List<double>();
            for (int g = 0; g < totalGroups; g++)
            {
                if (!active[g]) continue;
                for (int attempt = 0; attempt < 80; attempt++)
                {
                    double tx, ty;
                    if (fm == "scrambled")
                    {
                        tx = 22.0 + rng.NextDouble() * 156.0;
                        ty = 12.0 + rng.NextDouble() * 176.0;
                    }
                    else
                    {
                        tx = Math.Clamp(100.0 + (cx[g] - 100.0) * 1.6 + (rng.NextDouble() - 0.5) * 46.0, 12.0, 188.0);
                        ty = Math.Clamp(100.0 + (cy[g] - 100.0) * 1.25 + (rng.NextDouble() - 0.5) * 80.0, 10.0, 190.0);
                    }
                    if (!WorldLand.Contains(new Km(tx, ty))) continue;
                    if (fm == "scrambled" && attempt < 50)
                    {
                        bool okSpace = true;
                        for (int k = 0; k < placedX.Count; k++)
                        {
                            double ddx = placedX[k] - tx, ddy = placedY[k] - ty;
                            if (ddx * ddx + ddy * ddy < 6.0 * 6.0) { okSpace = false; break; }
                        }
                        if (!okSpace) continue;
                    }
                    nx[g] = tx; ny[g] = ty;
                    placedX.Add(tx); placedY.Add(ty);
                    break;
                }
                if (nx[g] == 0) { nx[g] = cx[g]; ny[g] = cy[g]; }
            }
            for (int i = 0; i < units.Count; i++)
            {
                var u = units[i];
                if (u.Strength <= 0) continue;
                int g = u.Id / bSize;
                if (g < 0 || g >= totalGroups || !active[g]) continue;
                double scale = fm == "scrambled" ? 0.5 : 0.65;
                double dx = (u.Position.X - cx[g]) * scale, dy = (u.Position.Y - cy[g]) * scale;
                var np = MapDistance.Wrap(new Km(nx[g] + dx, ny[g] + dy));
                if (WorldLand.Contains(np)) u.Position = np;
            }
        }
        else
        {
            var rngJ = new Random(seed * 7919 + 13);
            var groupDx = new double[40]; var groupDy = new double[40];
            for (int g = 0; g < 40; g++) { groupDx[g] = (rngJ.NextDouble() - 0.5) * 2.4; groupDy[g] = (rngJ.NextDouble() - 0.5) * 5.0; }
            for (int i = 0; i < units.Count; i++)
            {
                var u = units[i];
                if (u.Strength <= 0) continue;
                int gIdx = ((u.Battalion % MassFieldSimulation.BattalionsPerSide) / 5) % 40;
                var np = MapDistance.Wrap(new Km(u.Position.X + groupDx[gIdx], u.Position.Y + groupDy[gIdx]));
                if (WorldLand.Contains(np)) u.Position = np;
            }
        }

        for (int sIdx = 0; sIdx < 2; sIdx++)
            if (!builtinSide[sIdx])
            {
                var ids = new int[MassFieldSimulation.PerSide];
                for (int k = 0; k < ids.Length; k++) ids[k] = sIdx * MassFieldSimulation.PerSide + k;
                battle.HoldEntities(ids, false);
            }
        battle.ForceRecountNow();
    }

    private float MeanTerrainFavOfOwn(int side)
    {
        if (battle is null) return 0f;
        // Average terrain favorability proxy of sampled own battalion positions
        double sum = 0; int cnt = 0;
        int start = side * MassFieldSimulation.BattalionsPerSide;
        int end = start + MassFieldSimulation.BattalionsPerSide;
        var units = battle.Units;
        for (int b = start; b < end; b++)
        {
            int id = b * MassFieldSimulation.BattalionSize;
            if (units[id].Strength <= 0) continue;
            int gx = Math.Clamp((int)units[id].Position.X, 0, 199), gy = Math.Clamp((int)units[id].Position.Y, 0, 199);
            double e = gElev[gx, gy], r = gRateMech[gx, gy], ex = gExp[gx, gy];
            sum += (e - 0.5) * 2.0 + (1.0 - ex) * 1.5 + r;
            cnt++;
        }
        return cnt > 0 ? (float)(sum / cnt) : 0f;
    }

    private void RebuildBuckets()
    {
        foreach (var l in buckets) l.Clear();
        var units = battle!.Units;
        for (int i = 0; i < units.Count; i++)
        {
            if (units[i].Strength <= 0) continue;
            int bx = Math.Clamp((int)((units[i].Position.X - BucketOrigin) / BucketCellKm), 0, BucketCells - 1);
            int by = Math.Clamp((int)((units[i].Position.Y - BucketOrigin) / BucketCellKm), 0, BucketCells - 1);
            buckets[by * BucketCells + bx].Add(i);
        }
    }

    private int ApplyBudgetOrders(int side, float[] recs)
    {
        int w = OrderPoints.RecordWidth;
        if (recs.Length < w || battle is null) return 0;
        int recCount = recs.Length / w;
        RebuildBuckets();
        decisionSerial++;
        int serial = decisionSerial;
        var units = battle.Units;
        int ordersDone = 0;
        var sel = new List<int>(512);

        for (int k = 0; k < recCount; k++)
        {
            if (ordersDone >= cmdBudget) break; // HARD BUDGET CAP: configurable at most cmdBudget (up to 5000) commands per moment
            int o = k * w;
            if (recs[o] < 0.5f) continue;
            float sx = recs[o + 1], sy = recs[o + 2];
            double radius = Math.Clamp(recs[o + 3], 0.0, 32.0);
            int dutyF = Math.Clamp((int)recs[o + 4], 0, 5);
            int orderType = Math.Clamp((int)recs[o + 5], 0, 5);
            float tx = recs[o + 6], ty = recs[o + 7];

            sel.Clear();
            if (radius <= 0.05)
            {
                // SINGLE SOLDIER MODE: nearest unclaimed matching unit within 6 km (search nearby buckets)
                double bestD = 36.0; int bestId = -1;
                int bx0 = Math.Clamp((int)((sx - 6 - BucketOrigin) / BucketCellKm), 0, BucketCells - 1);
                int bx1 = Math.Clamp((int)((sx + 6 - BucketOrigin) / BucketCellKm), 0, BucketCells - 1);
                int by0 = Math.Clamp((int)((sy - 6 - BucketOrigin) / BucketCellKm), 0, BucketCells - 1);
                int by1 = Math.Clamp((int)((sy + 6 - BucketOrigin) / BucketCellKm), 0, BucketCells - 1);
                for (int by = by0; by <= by1; by++)
                for (int bx = bx0; bx <= bx1; bx++)
                foreach (int id in buckets[by * BucketCells + bx])
                {
                    if (claimStamp[id] == serial) continue;
                    var u = units[id];
                    if (dutyF != 5 && (int)u.Duty != dutyF) continue;
                    double dwx = MapDistance.NearestCopy(u.Position.X, sx);
                    double d = Math.Sqrt((dwx - sx) * (dwx - sx) + (u.Position.Y - sy) * (u.Position.Y - sy));
                    if (d < bestD) { bestD = d; bestId = id; }
                }
                if (bestId >= 0) sel.Add(bestId);
            }
            else
            {
                int bx0 = Math.Clamp((int)((sx - radius - BucketOrigin) / BucketCellKm), 0, BucketCells - 1);
                int bx1 = Math.Clamp((int)((sx + radius - BucketOrigin) / BucketCellKm), 0, BucketCells - 1);
                int by0 = Math.Clamp((int)((sy - radius - BucketOrigin) / BucketCellKm), 0, BucketCells - 1);
                int by1 = Math.Clamp((int)((sy + radius - BucketOrigin) / BucketCellKm), 0, BucketCells - 1);
                double r2 = radius * radius;
                for (int by = by0; by <= by1 && sel.Count < 8000; by++)
                for (int bx = bx0; bx <= bx1 && sel.Count < 8000; bx++)
                foreach (int id in buckets[by * BucketCells + bx])
                {
                    if (claimStamp[id] == serial) continue;
                    var u = units[id];
                    if (dutyF != 5 && (int)u.Duty != dutyF) continue;
                    double dwx = MapDistance.NearestCopy(u.Position.X, sx);
                    double ddx = dwx - sx, ddy = u.Position.Y - sy;
                    if (ddx * ddx + ddy * ddy <= r2) { sel.Add(id); if (sel.Count >= 8000) break; }
                }
            }

            if (sel.Count == 0) continue;
            foreach (int id in sel) claimStamp[id] = serial;
            var dst = MapDistance.Wrap(new Km(tx, ty));
            switch (orderType)
            {
                case 0: battle.FastMoveEntities(sel, dst, MassOrder.Move, null); break;
                case 1: battle.HoldEntities(sel, true); break;
                case 2: battle.FastMoveEntities(sel, dst, MassOrder.Move, true); break;
                case 3: battle.FastMoveEntities(sel, dst, MassOrder.Rally, false); break;
                case 4: battle.HoldEntities(sel, false); break;
                case 5:
                {
                    // Attack: snap destination onto the nearest live enemy unit near (tx, ty) so assault routes close to contact
                    double bestD2 = 14.0 * 14.0; double bxE = tx, byE = ty; bool foundE = false;
                    int bx0 = Math.Clamp((int)((tx - 14 - BucketOrigin) / BucketCellKm), 0, BucketCells - 1);
                    int bx1 = Math.Clamp((int)((tx + 14 - BucketOrigin) / BucketCellKm), 0, BucketCells - 1);
                    int by0 = Math.Clamp((int)((ty - 14 - BucketOrigin) / BucketCellKm), 0, BucketCells - 1);
                    int by1 = Math.Clamp((int)((ty + 14 - BucketOrigin) / BucketCellKm), 0, BucketCells - 1);
                    for (int by = by0; by <= by1; by++)
                    for (int bx = bx0; bx <= bx1; bx++)
                    foreach (int eid in buckets[by * BucketCells + bx])
                    {
                        var eu = units[eid];
                        if (eu.Strength <= 0 || eu.Side == side) continue;
                        double ex = MapDistance.NearestCopy(eu.Position.X, tx), ey = eu.Position.Y;
                        double dx = ex - tx, dy = ey - ty;
                        double d2 = dx * dx + dy * dy;
                        if (d2 < bestD2) { bestD2 = d2; bxE = eu.Position.X; byE = eu.Position.Y; foundE = true; }
                    }
                    var atkDst = foundE ? MapDistance.Wrap(new Km(bxE, byE)) : dst;
                    battle.FastMoveEntities(sel, atkDst, MassOrder.Attack, false);
                    break;
                }
            }
            ordersDone++;
        }
        return ordersDone;
    }

    private int slotsPerSideC() => cmdBudget;
    private int labelTeacherK => Math.Min(cmdBudget, 24);

    public byte[] StaticUnitMeta()
    {
        var meta = new int[NE * 3];
        for (int i = 0; i < NE; i++)
        {
            meta[i * 3] = i / MassFieldSimulation.PerSide;
            meta[i * 3 + 1] = i / MassFieldSimulation.BattalionSize;
            meta[i * 3 + 2] = i % MassFieldSimulation.BattalionSize;
        }
        byte[] bytes = new byte[meta.Length * 4];
        Buffer.BlockCopy(meta, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    public MassFieldSimulation Battle => battle!;
}
