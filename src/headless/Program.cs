using System.Diagnostics;
using System.Text.Json;

namespace SilentCorridor;

internal static class Program
{
    public static int Main(string[] args)
    {
        // Redirect any stray Console.WriteLine to stderr so binary stdout frames stay intact.
        Console.SetOut(Console.Error);
        var stdin = Console.OpenStandardInput();
        var stdout = Console.OpenStandardOutput();
        // Never write human text to stdout; protocol owns stdout. Send diagnostics to stderr.
        var env = new HeadlessEnv();
        OnnxSlotPolicy? policy0 = null, policy1 = null;
        float gxMin = 50f, gxMax = 190f, gyMin = 15f, gyMax = 190f;
        int gridW = 64, gridH = 64;
        var rng = new Random(0);

        while (true)
        {
            Dictionary<string, JsonElement>? req;
            byte[] body;
            try
            {
                if (!FrameIO.TryRead(stdin, out req, out body)) break;
            }
            catch (EndOfStreamException)
            {
                break;
            }
            if (req is null || !req.TryGetValue("cmd", out var cmdEl)) break;
            string cmd = cmdEl.GetString() ?? "";

            try
            {
                switch (cmd)
                {
                    case "hello":
                    {
                        var meta = new Dictionary<string, object>
                        {
                            ["ok"] = true,
                            ["schemaVersion"] = HeadlessEnv.SchemaVersion,
                            ["unitFeatDim"] = HeadlessEnv.UnitFeatDim,
                            ["slotFeatDim"] = HeadlessEnv.SlotFeatDim,
                            ["objFeatDim"] = HeadlessEnv.ObjFeatDim,
                            ["teacherFeatDim"] = HeadlessEnv.TeacherFeatDim,
                            ["numCommands"] = HeadlessEnv.NumCommands,
                            ["nEntities"] = env.NE,
                            ["slotsPerSide"] = env.SlotsPerSide,
                            ["unitFeatures"] = HeadlessEnv.UnitFeatureNames,
                            ["slotFeatures"] = HeadlessEnv.SlotFeatureNames,
                            ["objFeatures"] = HeadlessEnv.ObjFeatureNames
                        };
                        FrameIO.Write(stdout, meta, env.StaticUnitMeta());
                        break;
                    }
                    case "reset":
                    {
                        var cfg = req.TryGetValue("config", out var c) ? c : default;
                        var info = env.Reset(cfg);
                        if (info.GetType().GetProperty("grid")?.GetValue(info) is object g)
                        {
                            gxMin = GetF(g, "xMin", gxMin); gxMax = GetF(g, "xMax", gxMax);
                            gyMin = GetF(g, "yMin", gyMin); gyMax = GetF(g, "yMax", gyMax);
                            gridW = GetI(g, "w", gridW); gridH = GetI(g, "h", gridH);
                        }
                        policy0?.ResetState(); policy1?.ResetState();
                        rng = new Random(GetI(cfg, "seed", 0) + 101);
                        FrameIO.Write(stdout, info, env.StaticUnitMeta());
                        break;
                    }
                    case "observe":
                    {
                        var (h, b) = env.Observe();
                        FrameIO.Write(stdout, h, b);
                        break;
                    }
                    case "step":
                    {
                        int? steps = req.TryGetValue("steps", out var st) && st.ValueKind == JsonValueKind.Number ? st.GetInt32() : null;
                        var extSides = ReadIntList(req, "externalSides");
                        var teacherSides = ReadIntList(req, "teacherSides");
                        var onnxSides = ReadIntList(req, "onnxSides");
                        int m = env.SlotsPerSide;
                        float[]? s0 = null, s1 = null;
                        int cursor = 0;
                        foreach (int s in extSides)
                        {
                            int need = m * 4 * 4;
                            if (cursor + need > body.Length) throw new InvalidDataException("动作二进制长度不足");
                            var arr = new float[m * 4];
                            Buffer.BlockCopy(body, cursor, arr, 0, need);
                            cursor += need;
                            if (s == 0) s0 = arr; else s1 = arr;
                        }
                        if (onnxSides.Contains(0) || onnxSides.Contains(1))
                        {
                            env.ObserveArrays(out var uf, out var sf, out var of, out _);
                            int ufLen = env.NE * HeadlessEnv.UnitFeatDim;
                            int mSize = m * HeadlessEnv.SlotFeatDim;
                            int oCount = env.ActiveObjectives.Count;
                            int oLen = oCount * HeadlessEnv.ObjFeatDim;
                            var objCopy = of.AsSpan(0, oLen).ToArray();
                            if (onnxSides.Contains(0) && policy0 is not null)
                            {
                                var sfSide = new float[mSize];
                                Array.Copy(sf, 0, sfSide, 0, mSize);
                                s0 = policy0.Act(uf, sfSide, objCopy, env.NE, HeadlessEnv.UnitFeatDim, m, HeadlessEnv.SlotFeatDim, oCount, HeadlessEnv.ObjFeatDim, gxMin, gxMax, gyMin, gyMax, gridW, gridH);
                            }
                            if (onnxSides.Contains(1) && policy1 is not null)
                            {
                                var sfSide = new float[mSize];
                                Array.Copy(sf, mSize, sfSide, 0, mSize);
                                s1 = policy1.Act(uf, sfSide, objCopy, env.NE, HeadlessEnv.UnitFeatDim, m, HeadlessEnv.SlotFeatDim, oCount, HeadlessEnv.ObjFeatDim, gxMin, gxMax, gyMin, gyMax, gridW, gridH);
                            }
                            _ = ufLen;
                        }
                        var (h, b) = env.ApplyAndStep(s0, s1, steps, teacherSides.Contains(0), teacherSides.Contains(1));
                        FrameIO.Write(stdout, h, b);
                        break;
                    }
                    case "load_onnx":
                    {
                        string path = req["path"].GetString()!;
                        int side = req.TryGetValue("side", out var sv) ? sv.GetInt32() : 0;
                        var pol = new OnnxSlotPolicy(path);
                        if (side == 0) { policy0?.Dispose(); policy0 = pol; }
                        else { policy1?.Dispose(); policy1 = pol; }
                        FrameIO.Write(stdout, new { ok = true, side, stateDim = pol.StateDim, numCommands = pol.NumCommands });
                        break;
                    }
                    case "bench":
                    {
                        int ticks = req.TryGetValue("ticks", out var tv) ? tv.GetInt32() : 60;
                        if (env.Battle == null) env.Reset(default);
                        var sw = Stopwatch.StartNew();
                        env.Battle.Run(ticks);
                        sw.Stop();
                        FrameIO.Write(stdout, new { ok = true, ticks, elapsedMs = sw.Elapsed.TotalMilliseconds });
                        break;
                    }
                    case "close":
                    {
                        FrameIO.Write(stdout, new { ok = true });
                        return 0;
                    }
                    default:
                        FrameIO.Write(stdout, new { ok = false, error = $"未知命令 {cmd}" });
                        break;
                }
            }
            catch (Exception ex)
            {
                FrameIO.Write(stdout, new { ok = false, error = ex.Message, stack = ex.StackTrace });
            }
        }
        return 0;
    }

    private static float GetF(object o, string k, float def)
    {
        var p = o.GetType().GetProperty(k);
        return p?.GetValue(o) is { } v ? Convert.ToSingle(v) : def;
    }

    private static int GetI(object o, string k, int def)
    {
        var p = o.GetType().GetProperty(k);
        return p?.GetValue(o) is { } v ? Convert.ToInt32(v) : def;
    }

    private static List<int> ReadIntList(Dictionary<string, JsonElement> d, string k)
    {
        if (!d.TryGetValue(k, out var v) || v.ValueKind != JsonValueKind.Array) return [];
        return v.EnumerateArray().Select(x => x.GetInt32()).ToList();
    }
}
