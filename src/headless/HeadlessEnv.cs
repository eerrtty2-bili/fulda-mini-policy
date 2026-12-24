using System.Runtime.InteropServices;
using System.Text.Json;

namespace SilentCorridor;

internal sealed class HeadlessEnv
{
    internal const string SchemaVersion = "1.0.0";
    internal const int UnitFeatDim = 28;
    internal const int SlotFeatDim = 16;
    internal const int ObjFeatDim = 12;
    internal const int TeacherFeatDim = 4;
    internal const int NumCommands = 6;

    internal static readonly string[] UnitFeatureNames =
    [
        "x_norm", "y_norm", "strength", "alive", "is_tank", "duty_norm", "personnel_norm", "order_norm",
        "manual", "scouting", "dest_dx_10km", "dest_dy_10km", "dist_dest_20km", "route_count_10", "pins_count_10",
        "target_set", "battalion_norm", "company_norm", "platoon_norm", "squad_norm", "slot_in_bn_norm",
        "contact_active", "elevation_500m", "side_is_nato", "offset_bn_dx_2km", "offset_bn_dy_2km",
        "is_attack_order", "reserved_ext"
    ];

    internal static readonly string[] SlotFeatureNames =
    [
        "pos_x_norm", "pos_y_norm", "alive_frac", "mean_strength", "dest_dx_10km", "dest_dy_10km",
        "scouting_frac", "manual_frac", "order_norm", "move_frac", "defend_frac", "rally_frac",
        "attack_frac", "span_x_5km", "span_y_5km", "reserved_ext"
    ];

    internal static readonly string[] ObjFeatureNames =
    [
        "x_norm", "y_norm", "control_signed", "contested", "held_90s", "radius_km",
        "progress_nato", "progress_wp", "dist_center_norm", "reserved_ext_0", "reserved_ext_1", "reserved_ext_2"
    ];

    private MassFieldSimulation? battle;
    private MassRoster? roster;
    private readonly Dictionary<(int Side, int Slot), (int Cmd, float X, float Y, int Tick)> lastIssued = new();
    private readonly int[] bufIds = new int[MassFieldSimulation.BattalionSize];
    private float[] prevObjScore = [0f, 0f];
    private long prevAlivePersonnel0, prevAlivePersonnel1;
    private int teacherStyle0 = 0, teacherStyle1 = 1;
    private bool[] builtinSide = [false, false];
    private int decisionSeconds = 30, maxSeconds = 3600, winHoldSeconds = 90;
    private float wObj = 1.0f, wCas = 0.2f, wTerm = 10.0f, wProg = 0.0f;
    private float gxMin = 50f, gxMax = 190f, gyMin = 15f, gyMax = 190f;
    private int gridW = 64, gridH = 64;
    private float[,] coarseElev = new float[200, 200];
    private bool elevReady;

    public int NE => MassFieldSimulation.PerSide * 2;
    public int SlotsPerSide => MassFieldSimulation.BattalionsPerSide;

    private void EnsureCoarseElev()
    {
        if (elevReady) return;
        for (int y = 0; y < 200; y++)
        for (int x = 0; x < 200; x++)
            coarseElev[x, y] = (float)(Terrain.Elevation(new Km(x + 0.5, y + 0.5)) / 500.0);
        elevReady = true;
    }

    private static int RosterNodeForSlot(MassRoster roster, int side, int slotIndex)
    {
        int mapId = side == 0 ? slotIndex + 1 : slotIndex + 1001;
        return roster.RosterByMapId[mapId];
    }

    public object Reset(JsonElement cfg)
    {
        if (cfg.ValueKind != JsonValueKind.Object) cfg = JsonDocument.Parse("{}").RootElement;
        EnsureCoarseElev();
        string mode = cfg.TryGetProperty("mode", out var m) ? m.GetString() ?? "scenario" : "scenario";
        if (cfg.TryGetProperty("teacherStyles", out var ts) && ts.GetArrayLength() >= 2)
        {
            teacherStyle0 = ts[0].GetInt32(); teacherStyle1 = ts[1].GetInt32();
        }
        if (cfg.TryGetProperty("builtinSides", out var bs) && bs.GetArrayLength() >= 2)
            builtinSide = [bs[0].GetBoolean(), bs[1].GetBoolean()];
        else builtinSide = [false, false];
        decisionSeconds = GetInt(cfg, "decisionSeconds", 30);
        maxSeconds = GetInt(cfg, "maxSeconds", 3600);
        winHoldSeconds = GetInt(cfg, "winHoldSeconds", 90);
        if (cfg.TryGetProperty("reward", out var rw))
        {
            wObj = GetFloat(rw, "objective", 1.0f);
            wCas = GetFloat(rw, "casualty", 0.2f);
            wTerm = GetFloat(rw, "terminal", 10.0f);
            wProg = GetFloat(rw, "progress", 0.0f);
        }
        if (cfg.TryGetProperty("grid", out var gr))
        {
            gxMin = GetFloat(gr, "xMin", 50f); gxMax = GetFloat(gr, "xMax", 190f);
            gyMin = GetFloat(gr, "yMin", 15f); gyMax = GetFloat(gr, "yMax", 190f);
            gridW = GetInt(gr, "w", 64); gridH = GetInt(gr, "h", 64);
        }

        lastIssued.Clear();
        teachers = null;
        int seed = GetInt(cfg, "seed", 0);
        bool freePlay = mode == "free";
        if (!freePlay)
        {
            string scenarioId = GetString(cfg, "scenarioId", "mass-corridor");
            string? scenarioPath = cfg.TryGetProperty("scenarioPath", out var sp) ? sp.GetString() : null;
            var scenario = LoadScenario(scenarioId, scenarioPath);
            battle = new MassFieldSimulation(scenario, freePlay: false) { AutoCommand = false, PlayerSide = MassSide.Nato };
        }
        else
        {
            battle = new MassFieldSimulation(null, freePlay: true) { AutoCommand = false, PlayerSide = MassSide.Nato };
            battle.EnterFreePlay();
            int count = Math.Clamp(GetInt(cfg, "objectiveCount", 3), 1, 10);
            var rng = new Random(seed);
            if (cfg.TryGetProperty("objectivePoints", out var ops) && ops.ValueKind == JsonValueKind.Array && ops.GetArrayLength() > 0)
            {
                foreach (var p in ops.EnumerateArray())
                    if (p.GetArrayLength() >= 2) battle.AddSite(new Km(p[0].GetDouble(), p[1].GetDouble()));
            }
            else
            {
                // Symmetric frontline sites: FreePlay Deployment is mirror-symmetric around
                // x_front(group) = 100 + sin(group*1.7)*14 at lane center y = 24 + group*16.5.
                bool symmetric = !cfg.TryGetProperty("symmetricFrontline", out var sf) || sf.GetBoolean();
                for (int i = 0; i < count; i++)
                {
                    double lane = symmetric
                        ? (i + 0.15 + rng.NextDouble() * 0.7) * (10.0 / count)
                        : rng.NextDouble() * 9.5;
                    lane = Math.Clamp(lane, 0.0, 9.0);
                    double x = 100 + Math.Sin(lane * 1.7) * 14 + (symmetric ? (rng.NextDouble() - 0.5) * 1.2 : (rng.NextDouble() - 0.5) * 4.0);
                    double y = 24 + lane * 16.5 + (symmetric ? (rng.NextDouble() - 0.5) * 1.5 : (rng.NextDouble() - 0.5) * 3.0);
                    battle.AddSite(new Km(x, y));
                }
            }
            // Clean deterministic start: all units hold manual position until AI/teacher issues orders
            // (prevents FreeMovement ambient wander from overriding initial geometry).
            var allIds = new int[NE];
            for (int uIdx = 0; uIdx < NE; uIdx++) allIds[uIdx] = uIdx;
            battle.HoldEntities(allIds, false);
        }
        if (cfg.TryGetProperty("playerAutoCommand", out var pa) && pa.ValueKind == JsonValueKind.True)
            battle.AutoCommand = true;
        // Ensure built-in Command() drives the intended builtin side(s) and leaves external sides alone.
        if (builtinSide[0] && !builtinSide[1])
            battle.PlayerSide = MassSide.WarsawPact;
        else
            battle.PlayerSide = MassSide.Nato;
        if (builtinSide[0] && builtinSide[1])
            battle.AutoCommand = true;
        roster = new MassRoster();
        if (cfg.TryGetProperty("sideStrengthScale", out var ss) && ss.ValueKind == JsonValueKind.Array && ss.GetArrayLength() >= 2)
        {
            float s0Scale = ss[0].GetSingle(), s1Scale = ss[1].GetSingle();
            foreach (var u in battle.Units)
                u.Strength = u.Strength <= 0 ? 0 : (float)Math.Clamp(u.Strength * (u.Side == 0 ? s0Scale : s1Scale), 0, 1);
            battle.ForceRecountNow();
        }
        // Connect dispatch only to allow clean bench parity, keep Seat = -1 so no seat blocks AI orders.
        battle.Connect(roster, -1, initialReport: false);

        prevObjScore = ObjectiveScore();
        var (il0, il1) = battle.CumulativeLosses();
        prevAlivePersonnel0 = il0; prevAlivePersonnel1 = il1;
        string rulesSource = GameFiles.CampaignCatalog;
        string rulesHash = File.Exists(rulesSource) ? FrameIO.Sha256Hex(rulesSource) : "no-catalog";
        return new
        {
            ok = true,
            schemaVersion = SchemaVersion,
            seed,
            mode,
            ticks = battle.Ticks,
            nEntities = NE,
            slotsPerSide = SlotsPerSide,
            numCommands = NumCommands,
            nObjectives = ActiveObjectives.Count,
            unitFeatDim = UnitFeatDim,
            slotFeatDim = SlotFeatDim,
            objFeatDim = ObjFeatDim,
            grid = new { xMin = gxMin, xMax = gxMax, yMin = gyMin, yMax = gyMax, w = gridW, h = gridH },
            rulesHash,
            decisionSeconds,
            maxSeconds,
            winHoldSeconds
        };
    }

    private static OperationScenario LoadScenario(string id, string? explicitPath)
    {
        var options = new JsonSerializerOptions
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
            Converters = { new System.Text.Json.Serialization.JsonStringEnumConverter() }
        };
        if (!string.IsNullOrEmpty(explicitPath))
            return JsonSerializer.Deserialize<OperationScenario>(File.ReadAllText(explicitPath), options)!;
        foreach (string path in Directory.EnumerateFiles(GameFiles.Scenarios, "*.json").OrderBy(x => x, StringComparer.Ordinal))
        {
            var s = JsonSerializer.Deserialize<OperationScenario>(File.ReadAllText(path), options)!;
            if (s.Id == id) return s;
        }
        throw new FileNotFoundException($"剧本 {id} 不在 {GameFiles.Scenarios}");
    }

    private static int GetInt(JsonElement e, string k, int def) => e.TryGetProperty(k, out var v) ? v.GetInt32() : def;
    private static float GetFloat(JsonElement e, string k, float def) => e.TryGetProperty(k, out var v) ? v.GetSingle() : def;
    private static string GetString(JsonElement e, string k, string def) => e.TryGetProperty(k, out var v) ? v.GetString() ?? def : def;

    public IReadOnlyList<MassObjective> ActiveObjectives =>
        battle == null ? [] : battle.FreePlay ? battle.Sites : battle.Objectives;

    private float[] ObjectiveScore()
    {
        var objs = ActiveObjectives;
        var score = new float[2];
        foreach (var o in objs)
        {
            if (o.Control is { } c) score[(int)c] += o.Contested ? 0.25f : 1.0f;
            else if (o.Contested) { score[0] += 0.1f; score[1] += 0.1f; }
        }
        return score;
    }

    private void SumPersonnel(out long p0, out long p1)
    {
        long a = 0, b = 0;
        foreach (var u in battle!.Units)
        {
            if (u.Strength <= 0) continue;
            if (u.Side == 0) a += u.Personnel; else b += u.Personnel;
        }
        p0 = a; p1 = b;
    }

    private ScriptTeachers? teachers;
    private ScriptTeachers Teachers => teachers ??= new ScriptTeachers(battle!, roster!);

    public void ObserveArrays(out float[] unitFeat, out float[] slotFeat, out float[] objFeat, out float[] teacher)
    {
        if (battle is null || roster is null) throw new InvalidOperationException("尚未 reset");
        int n = NE, m = SlotsPerSide, oCount = ActiveObjectives.Count;
        unitFeat = new float[n * UnitFeatDim];
        slotFeat = new float[2 * m * SlotFeatDim];
        objFeat = new float[oCount * ObjFeatDim];
        teacher = new float[2 * m * TeacherFeatDim];

        var units = battle.Units;
        var battalions = battle.Battalions;
        for (int slot = 0; slot < battalions.Count; slot++)
        {
            var b = battalions[slot];
            int baseId = slot * MassFieldSimulation.BattalionSize;
            int slotRow = slot;
            int so = slotRow * SlotFeatDim;
            if (b.Count <= 0)
            {
                slotFeat[so + 2] = 0;
                for (int k = 0; k < MassFieldSimulation.BattalionSize; k++)
                    WriteDeadUnit(unitFeat, (baseId + k) * UnitFeatDim, units[baseId + k], k);
                continue;
            }
            int alive = 0, scouting = 0, manual = 0, moving = 0, defend = 0, rally = 0, attack = 0;
            double sumDx = 0, sumDy = 0, sumStr = 0;
            for (int k = 0; k < MassFieldSimulation.BattalionSize; k++)
            {
                int id = baseId + k;
                var u = units[id];
                if (u.Strength > 0)
                {
                    alive++;
                    if (u.Scouting) scouting++;
                    if (u.Manual) manual++;
                    if (u.Order == MassOrder.Move) moving++;
                    if (u.Order == MassOrder.Defend) defend++;
                    if (u.Order == MassOrder.Rally) rally++;
                    if (u.Order == MassOrder.Attack) attack++;
                    sumStr += u.Strength;
                    double ddx = MapDistance.NearestCopy(u.Destination.X, u.Position.X) - u.Position.X;
                    sumDx += ddx; sumDy += u.Destination.Y - u.Position.Y;
                }
                WriteUnit(unitFeat, id * UnitFeatDim, u, slot, b, k);
            }
            double aliveFrac = alive / (double)MassFieldSimulation.BattalionSize;
            slotFeat[so + 0] = (float)(b.Position.X / 200.0);
            slotFeat[so + 1] = (float)(b.Position.Y / 200.0);
            slotFeat[so + 2] = (float)aliveFrac;
            slotFeat[so + 3] = (float)(sumStr / Math.Max(1, alive));
            slotFeat[so + 4] = (float)(sumDx / Math.Max(1, alive) / 10.0);
            slotFeat[so + 5] = (float)(sumDy / Math.Max(1, alive) / 10.0);
            slotFeat[so + 6] = scouting / (float)Math.Max(1, alive);
            slotFeat[so + 7] = manual / (float)Math.Max(1, alive);
            slotFeat[so + 8] = (int)units[baseId].Order / 4.0f;
            slotFeat[so + 9] = moving / (float)Math.Max(1, alive);
            slotFeat[so + 10] = defend / (float)Math.Max(1, alive);
            slotFeat[so + 11] = rally / (float)Math.Max(1, alive);
            slotFeat[so + 12] = attack / (float)Math.Max(1, alive);
            slotFeat[so + 13] = (float)((b.East - b.West) / 5.0);
            slotFeat[so + 14] = (float)((b.South - b.North) / 5.0);
            slotFeat[so + 15] = 0;
        }

        var objs = ActiveObjectives;
        for (int j = 0; j < objs.Count; j++)
        {
            var obj = objs[j];
            int oo = j * ObjFeatDim;
            objFeat[oo + 0] = (float)(obj.Position.X / 200.0);
            objFeat[oo + 1] = (float)(obj.Position.Y / 200.0);
            objFeat[oo + 2] = obj.Control is { } c ? (c == MassSide.Nato ? 0f : 1f) : -1f;
            objFeat[oo + 3] = obj.Contested ? 1f : 0f;
            objFeat[oo + 4] = obj.HeldSeconds / (float)winHoldSeconds;
            objFeat[oo + 5] = battle.FreePlay ? 0.25f : 0.6f;
            objFeat[oo + 6] = obj.Control == MassSide.Nato ? 1f : 0f;
            objFeat[oo + 7] = obj.Control == MassSide.WarsawPact ? 1f : 0f;
            objFeat[oo + 8] = (float)(Math.Sqrt((obj.Position.X - 100) * (obj.Position.X - 100) + (obj.Position.Y - 100) * (obj.Position.Y - 100)) / 200.0);
        }

        FillTeacherLabels(teacherStyle0, 0, teacher);
        FillTeacherLabels(teacherStyle1, 1, teacher);
    }

    public (Dictionary<string, object> header, byte[] binary) Observe()
    {
        ObserveArrays(out var unitFeat, out var slotFeat, out var objFeat, out var teacher);
        int n = NE, m = SlotsPerSide, oCount = objFeat.Length / ObjFeatDim;
        byte[] bin = ConcatFloats(unitFeat, slotFeat, objFeat, teacher);
        var header = new Dictionary<string, object>
        {
            ["ok"] = true,
            ["schemaVersion"] = SchemaVersion,
            ["ticks"] = battle.Ticks,
            ["seconds"] = battle.Seconds,
            ["unitOffset"] = 0,
            ["slotOffset"] = n * UnitFeatDim,
            ["objOffset"] = n * UnitFeatDim + 2 * m * SlotFeatDim,
            ["teacherOffset"] = n * UnitFeatDim + 2 * m * SlotFeatDim + oCount * ObjFeatDim,
            ["nEntities"] = n,
            ["slotsPerSide"] = m,
            ["nObjectives"] = oCount,
            ["unitFeatDim"] = UnitFeatDim,
            ["slotFeatDim"] = SlotFeatDim,
            ["objFeatDim"] = ObjFeatDim,
            ["teacherFeatDim"] = TeacherFeatDim
        };
        return (header, bin);
    }

    private void FillTeacherLabels(int style, int side, float[] dest)
    {
        var labels = Teachers.ComputeLabels(side, style);
        int m = SlotsPerSide;
        Array.Copy(labels, 0, dest, side * m * TeacherFeatDim, m * TeacherFeatDim);
    }

    private void WriteDeadUnit(float[] arr, int o, MassEntity u, int k)
    {
        Array.Clear(arr, o, UnitFeatDim);
        arr[o + 0] = (float)(u.Position.X / 200.0);
        arr[o + 1] = (float)(u.Position.Y / 200.0);
        arr[o + 3] = 0;
        arr[o + 4] = u.IsTank ? 1 : 0;
        arr[o + 5] = (int)u.Duty / 4.0f;
        arr[o + 17] = u.Company / 4.0f;
        arr[o + 18] = u.Platoon / 1.0f;
        arr[o + 19] = u.Squad / 4.0f;
        arr[o + 20] = k / (float)(MassFieldSimulation.BattalionSize - 1);
        arr[o + 23] = u.Side == 0 ? 1f : 0f;
    }

    private void WriteUnit(float[] arr, int o, MassEntity u, int slot, MassBattalion b, int k)
    {
        float x = (float)(u.Position.X / 200.0), y = (float)(u.Position.Y / 200.0);
        bool alive = u.Strength > 0;
        arr[o + 0] = x; arr[o + 1] = y;
        arr[o + 2] = u.Strength; arr[o + 3] = alive ? 1f : 0f;
        arr[o + 4] = u.IsTank ? 1f : 0f;
        arr[o + 5] = (int)u.Duty / 4.0f;
        arr[o + 6] = u.Personnel / 4.0f;
        arr[o + 7] = (int)u.Order / 4.0f;
        arr[o + 8] = u.Manual ? 1f : 0f;
        arr[o + 9] = u.Scouting ? 1f : 0f;
        arr[o + 10] = alive ? (float)((MapDistance.NearestCopy(u.Destination.X, u.Position.X) - u.Position.X) / 10.0) : 0f;
        arr[o + 11] = alive ? (float)((u.Destination.Y - u.Position.Y) / 10.0) : 0f;
        arr[o + 12] = alive ? (float)(u.Position.Distance(MapDistance.NearestCopy(u.Destination, u.Position)) / 20.0) : 0f;
        arr[o + 13] = u.Route.Count / 10.0f;
        arr[o + 14] = u.Pins.Count / 10.0f;
        arr[o + 15] = u.TargetFirst >= 0 ? 1f : 0f;
        arr[o + 16] = (slot % MassFieldSimulation.BattalionsPerSide) / (float)(MassFieldSimulation.BattalionsPerSide - 1);
        arr[o + 17] = u.Company / 4.0f;
        arr[o + 18] = u.Platoon / 1.0f;
        arr[o + 19] = u.Squad / 4.0f;
        arr[o + 20] = k / (float)(MassFieldSimulation.BattalionSize - 1);
        arr[o + 21] = battle!.Ticks < u.ContactUntil ? 1f : 0f;
        int ex = Math.Clamp((int)u.Position.X, 0, 199), ey = Math.Clamp((int)u.Position.Y, 0, 199);
        arr[o + 22] = alive ? coarseElev[ex, ey] : 0f;
        arr[o + 23] = u.Side == 0 ? 1f : 0f;
        arr[o + 24] = alive ? (float)((MapDistance.NearestCopy(u.Position.X, b.Position.X) - b.Position.X) / 2.0) : 0f;
        arr[o + 25] = alive ? (float)((u.Position.Y - b.Position.Y) / 2.0) : 0f;
        arr[o + 26] = u.Order == MassOrder.Attack ? 1f : 0f;
        arr[o + 27] = 0f;
    }

    private static byte[] ConcatFloats(params float[][] arrays)
    {
        int totalFloats = arrays.Sum(a => a.Length);
        byte[] bytes = new byte[totalFloats * 4];
        int offset = 0;
        foreach (var a in arrays)
        {
            int byteCount = a.Length * 4;
            Buffer.BlockCopy(a, 0, bytes, offset, byteCount);
            offset += byteCount;
        }
        return bytes;
    }

    public (Dictionary<string, object> header, byte[] binary) ApplyAndStep(float[]? side0Actions, float[]? side1Actions, int? stepsOverride, bool useTeacherFor0 = false, bool useTeacherFor1 = false)
    {
        if (battle is null || roster is null) throw new InvalidOperationException("尚未 reset");
        if (useTeacherFor0 || useTeacherFor1)
        {
            var (_, preBin) = Observe();
            int m = SlotsPerSide, perSideFloats = m * TeacherFeatDim;
            int teacherBase = (NE * UnitFeatDim) + (2 * m * SlotFeatDim) + (ActiveObjectives.Count * ObjFeatDim);
            if (useTeacherFor0)
            {
                side0Actions = new float[perSideFloats];
                Buffer.BlockCopy(preBin, teacherBase * 4, side0Actions, 0, perSideFloats * 4);
            }
            if (useTeacherFor1)
            {
                side1Actions = new float[perSideFloats];
                Buffer.BlockCopy(preBin, (teacherBase + perSideFloats) * 4, side1Actions, 0, perSideFloats * 4);
            }
        }

        if (side0Actions is not null && !builtinSide[0]) ApplySide(0, side0Actions);
        if (side1Actions is not null && !builtinSide[1]) ApplySide(1, side1Actions);

        float[] distBefore = MeanDistToNearestObj();
        int steps = stepsOverride ?? decisionSeconds;
        battle.Run(steps);
        float[] distAfter = MeanDistToNearestObj();
        float rProg0 = wProg * (distBefore[0] - distAfter[0]);
        float rProg1 = wProg * (distBefore[1] - distAfter[1]);

        float[] curScore = ObjectiveScore();
        var (l0, l1) = battle.CumulativeLosses();
        long p0 = 100000 - l0, p1 = 100000 - l1;
        // prevAlivePersonnel0/1 store cumulative losses at last step.
        float rCas = wCas * (((l1 - prevAlivePersonnel1) - (l0 - prevAlivePersonnel0))) / 1000.0f;
        float rObj0 = wObj * (curScore[0] - prevObjScore[0] + 0.05f * curScore[0] * (steps / 60.0f));
        float rObj1 = wObj * (curScore[1] - prevObjScore[1] + 0.05f * curScore[1] * (steps / 60.0f));
        prevObjScore = curScore;
        prevAlivePersonnel0 = l0; prevAlivePersonnel1 = l1;

        int? winner = ComputeWinner();
        bool done = winner.HasValue || (maxSeconds > 0 && battle.Seconds >= maxSeconds);
        float r0 = rObj0 + rCas + rProg0, r1 = rObj1 - rCas + rProg1;
        if (done && winner.HasValue)
        {
            r0 += wTerm * (winner.Value == 0 ? 1f : -1f);
            r1 += wTerm * (winner.Value == 1 ? 1f : -1f);
        }
        var (dict, obsBin) = Observe();
        dict["reward"] = new[] { r0, r1 };
        dict["done"] = done;
        dict["winner"] = winner.HasValue ? winner.Value : -1;
        dict["objectiveScore"] = curScore;
        dict["alivePersonnel"] = new long[] { p0, p1 };
        dict["cumLosses"] = new[] { l0, l1 };
        return (dict, obsBin);
    }

    private float[] MeanDistToNearestObj()
    {
        var objs = ActiveObjectives;
        var res = new float[2];
        if (objs.Count == 0) return res;
        var counts = new int[2];
        for (int slot = 0; slot < 2 * SlotsPerSide; slot++)
        {
            var b = battle!.Battalions[slot];
            if (b.Count <= 0) continue;
            double best = double.PositiveInfinity;
            for (int j = 0; j < objs.Count; j++)
            {
                double wx = MapDistance.NearestCopy(objs[j].Position.X, b.Position.X);
                double dx = wx - b.Position.X, dy = objs[j].Position.Y - b.Position.Y;
                double d = Math.Sqrt(dx * dx + dy * dy);
                if (d < best) best = d;
            }
            int s = slot / SlotsPerSide;
            res[s] += (float)best; counts[s]++;
        }
        for (int s = 0; s < 2; s++) if (counts[s] > 0) res[s] /= counts[s];
        return res;
    }

    private int? ComputeWinner()
    {
        if (battle is null) return null;
        if (battle.Winner is { } w) return (int)w;
        var objs = ActiveObjectives;
        if (objs.Count == 0) return null;
        int required = objs.Count / 2 + 1;
        for (int side = 0; side < 2; side++)
        {
            int held = objs.Count(o => o.Control == (MassSide)side && o.HeldSeconds >= winHoldSeconds);
            if (held >= required) return side;
        }
        return null;
    }

    private void ApplySide(int side, float[] actions)
    {
        int m = SlotsPerSide;
        var units = battle!.Units;
        var toScoutOn = new List<int>();
        var toScoutOff = new List<int>();
        for (int i = 0; i < m; i++)
        {
            int cmd = (int)actions[i * 4];
            float tx = actions[i * 4 + 1] * 200.0f;
            float ty = actions[i * 4 + 2] * 200.0f;
            int scoutMode = (int)actions[i * 4 + 3]; // 0 keep, 1 on, -1 off
            if (cmd == 5 && scoutMode == 0) scoutMode = 1;
            int bSlot = side * m + i;
            int baseId = bSlot * MassFieldSimulation.BattalionSize;

            int livingCount = 0;
            for (int k = 0; k < MassFieldSimulation.BattalionSize; k++)
            {
                var u = units[baseId + k];
                if (u.Strength <= 0) continue;
                bufIds[livingCount++] = baseId + k;
                if (scoutMode == 1 && !u.Scouting) toScoutOn.Add(u.Id);
                else if (scoutMode == -1 && u.Scouting) toScoutOff.Add(u.Id);
            }
            if (livingCount == 0) continue;

            if (cmd == 0) continue;
            bool sameRecent = lastIssued.TryGetValue((side, i), out var prev) &&
                prev.Cmd == cmd && Math.Abs(prev.X - tx) < 0.6f && Math.Abs(prev.Y - ty) < 0.6f &&
                (battle.Ticks - prev.Tick) < 300;
            if (sameRecent) continue;

            var dest = MapDistance.Wrap(new Km(tx, ty));
            var ids = bufIds.AsSpan(0, livingCount).ToArray();
            switch (cmd)
            {
                case 1: // Move
                    if (SetSafeDestination(ids, dest)) lastIssued[(side, i)] = (cmd, tx, ty, battle.Ticks);
                    break;
                case 2: // Rally
                    battle.RallyEntities(ids, dest);
                    lastIssued[(side, i)] = (cmd, tx, ty, battle.Ticks);
                    break;
                case 3: // Defend
                    battle.HoldEntities(ids, true);
                    lastIssued[(side, i)] = (cmd, tx, ty, battle.Ticks);
                    break;
                case 4: // Stop
                    battle.HoldEntities(ids, false);
                    lastIssued[(side, i)] = (cmd, tx, ty, battle.Ticks);
                    break;
                case 5: // ScoutMove
                    if (SetSafeDestination(ids, dest)) lastIssued[(side, i)] = (cmd, tx, ty, battle.Ticks);
                    break;
            }
        }
        // At most two Recount/Observe passes per decision regardless of how many units changed scout state.
        if (toScoutOn.Count > 0) battle!.SetScouting(toScoutOn, true);
        if (toScoutOff.Count > 0) battle!.SetScouting(toScoutOff, false);
    }

    private bool SetSafeDestination(int[] ids, Km dest)
    {
        if (!WorldLand.Contains(dest))
        {
            // Nudge toward theater center to find nearest land point.
            double cx = Math.Clamp(dest.X, 20, 190), cy = Math.Clamp(dest.Y, 20, 190);
            bool found = false;
            for (double r = 0.5; r <= 8.0 && !found; r += 0.5)
            for (int a = 0; a < 16 && !found; a++)
            {
                var cand = new Km(cx + r * Math.Cos(a * Math.PI / 8), cy + r * Math.Sin(a * Math.PI / 8));
                if (WorldLand.Contains(cand)) { dest = cand; found = true; }
            }
            if (!found) return false;
        }
        return battle!.SetEntitiesDestination(ids, dest, append: false, manual: true);
    }

    public byte[] StaticUnitMeta()
    {
        var meta = new int[NE * 3];
        for (int i = 0; i < NE; i++)
        {
            meta[i * 3] = i / MassFieldSimulation.PerSide; // side
            meta[i * 3 + 1] = i / MassFieldSimulation.BattalionSize; // global battalion 0..399
            meta[i * 3 + 2] = i % MassFieldSimulation.BattalionSize; // index within battalion
        }
        byte[] bytes = new byte[meta.Length * 4];
        Buffer.BlockCopy(meta, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    public MassFieldSimulation Battle => battle!;
}
