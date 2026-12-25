using System.Diagnostics;
using System.Text.Json;

namespace SilentCorridor;

internal static class Program
{
    public static int Main(string[] args)
    {
        Console.SetOut(Console.Error);
        var stdin = Console.OpenStandardInput();
        var stdout = Console.OpenStandardOutput();
        var env = new HeadlessEnv();
        OnnxSlotPolicy? policy0 = null, policy1 = null;

        while (true)
        {
            Dictionary<string, JsonElement>? req;
            byte[] body;
            try
            {
                if (!FrameIO.TryRead(stdin, out req, out body)) break;
            }
            catch (EndOfStreamException) { break; }
            if (req is null || !req.TryGetValue("cmd", out var cmdEl)) break;
            string cmd = cmdEl.GetString() ?? "";

            try
            {
                switch (cmd)
                {
                    case "hello":
                    {
                        FrameIO.Write(stdout, new Dictionary<string, object>
                        {
                            ["ok"] = true, ["schemaVersion"] = HeadlessEnv.SchemaVersion,
                            ["nEntities"] = env.NE, ["slotsPerSide"] = HeadlessEnv.CtxPerSide,
                            ["unitFeatDim"] = HeadlessEnv.UnitFeatDim, ["slotFeatDim"] = HeadlessEnv.SlotFeatDim,
                            ["objFeatDim"] = HeadlessEnv.ObjFeatDim, ["teacherFeatDim"] = OrderPoints.RecordWidth,
                            ["numCommands"] = HeadlessEnv.DefaultBudgetK, ["cmdBudget"] = env.CmdBudget,
                            ["candCount"] = HeadlessEnv.CandCount,
                            ["unitFeatures"] = HeadlessEnv.UnitFeatureNames,
                            ["candHalfNorm"] = new[] { HeadlessEnv.CandHalfWNorm, HeadlessEnv.CandHalfHNorm },
                            ["scopeRadiiKm"] = OrderPoints.ScopeRadiiKm
                        }, env.StaticUnitMeta());
                        break;
                    }
                    case "reset":
                    {
                        var cfg = req.TryGetValue("config", out var c) ? c : default;
                        var info = env.Reset(cfg);
                        policy0?.ResetState(); policy1?.ResetState();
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
                        // Budget order protocol: binary body contains one K*8 float block per externalSide in order.
                        int? steps = req.TryGetValue("steps", out var st) && st.ValueKind == JsonValueKind.Number ? st.GetInt32() : null;
                        var extSides = ReadIntList(req, "externalSides");
                        var teacherSides = ReadIntList(req, "teacherSides");
                        var onnxSides = ReadIntList(req, "onnxSides");
                        float threshold = req.TryGetValue("threshold", out var th) && th.ValueKind == JsonValueKind.Number ? th.GetSingle() : 0.5f;
                        int defaultK = req.TryGetValue("externalK", out var ek) && ek.ValueKind == JsonValueKind.Number ? ek.GetInt32() : env.CmdBudget;
                        var extKs = ReadIntList(req, "externalKs");
                        float[]? s0 = null, s1 = null;
                        int cursor = 0;
                        for (int ei = 0; ei < extSides.Count; ei++)
                        {
                            int s = extSides[ei];
                            int k = (ei < extKs.Count && extKs[ei] > 0) ? extKs[ei] : defaultK;
                            int need = k * OrderPoints.RecordWidth * 4;
                            if (cursor + need > body.Length) throw new InvalidDataException("预算指令二进制长度不足");
                            var arr = new float[k * OrderPoints.RecordWidth];
                            Buffer.BlockCopy(body, cursor, arr, 0, need);
                            cursor += need;
                            if (s == 0) s0 = arr; else s1 = arr;
                        }
                        if (onnxSides.Contains(0) || onnxSides.Contains(1))
                        {
                            env.ObserveArrays(out var uf, out var sf, out var of, out _);
                            int mCtx = HeadlessEnv.CtxPerSide, fSlot = HeadlessEnv.SlotFeatDim;
                            if (onnxSides.Contains(0) && policy0 is not null)
                            {
                                var sfSide = new float[mCtx * fSlot];
                                Array.Copy(sf, 0, sfSide, 0, sfSide.Length);
                                s0 = policy0.ActBudget(uf, sfSide, of, env.NE, HeadlessEnv.UnitFeatDim, mCtx, fSlot, HeadlessEnv.CandCount, HeadlessEnv.ObjFeatDim, threshold);
                            }
                            if (onnxSides.Contains(1) && policy1 is not null)
                            {
                                var sfSide = new float[mCtx * fSlot];
                                Array.Copy(sf, mCtx * fSlot, sfSide, 0, sfSide.Length);
                                s1 = policy1.ActBudget(uf, sfSide, of, env.NE, HeadlessEnv.UnitFeatDim, mCtx, fSlot, HeadlessEnv.CandCount, HeadlessEnv.ObjFeatDim, threshold);
                            }
                        }
                        var (h, b) = env.StepBudget(s0, s1, teacherSides.Contains(0), teacherSides.Contains(1), steps, threshold);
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
                        FrameIO.Write(stdout, new { ok = true, side, stateDim = pol.StateDim, budgetK = pol.BudgetK });
                        break;
                    }
                    case "bench":
                    {
                        int ticks = req.TryGetValue("ticks", out var tv) ? tv.GetInt32() : 120;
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

    private static List<int> ReadIntList(Dictionary<string, JsonElement> d, string k)
    {
        if (!d.TryGetValue(k, out var v) || v.ValueKind != JsonValueKind.Array) return [];
        return v.EnumerateArray().Select(x => x.GetInt32()).ToList();
    }
}
