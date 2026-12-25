using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace SilentCorridor;

// ONNX runtime wrapper for v2.1 BudgetCommandModel; also usable inside game UI via ActBudget.
public sealed class OnnxSlotPolicy : IDisposable
{
    private readonly InferenceSession session;
    private float[] state;
    public int StateDim { get; }
    public int BudgetK { get; }

    public OnnxSlotPolicy(string onnxPath)
    {
        var so = new SessionOptions();
        so.IntraOpNumThreads = 1;
        so.InterOpNumThreads = 1;
        session = new InferenceSession(onnxPath, so);
        var stDims = session.InputMetadata["state"].Dimensions;
        StateDim = stDims.Length >= 2 && stDims[1] > 0 ? stDims[1] : 0;
        var apDims = session.OutputMetadata["apply_logits"].Dimensions;
        BudgetK = apDims.Length >= 2 && apDims[1] > 0 ? apDims[1] : HeadlessEnv.DefaultBudgetK;
        state = new float[Math.Max(1, StateDim)];
    }

    public void ResetState() => Array.Clear(state);

    // Returns K * 8 command records (km coordinates, apply 0/1).
    public float[] ActBudget(float[] unitFeat, float[] ctxSlotFeat, float[] objFeat,
        int n, int fUnit, int mCtx, int fSlot, int cCand, int fObj, float threshold = 0.5f)
    {
        using var results = session.Run(new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("unit_feats", new DenseTensor<float>(unitFeat, new[] { 1, n, fUnit })),
            NamedOnnxValue.CreateFromTensor("slot_feats", new DenseTensor<float>(ctxSlotFeat, new[] { 1, mCtx, fSlot })),
            NamedOnnxValue.CreateFromTensor("obj_feats", new DenseTensor<float>(objFeat, new[] { 1, cCand, fObj })),
            NamedOnnxValue.CreateFromTensor("state", new DenseTensor<float>(state, new[] { 1, Math.Max(1, StateDim) }))
        });

        float[] stOut = results.First(r => r.Name == "state_out").AsTensor<float>().ToArray();
        int copy = Math.Min(state.Length, stOut.Length);
        Array.Clear(state); Array.Copy(stOut, state, copy);

        float[] ap = results.First(r => r.Name == "apply_logits").AsTensor<float>().ToArray();
        float[] sc = results.First(r => r.Name == "src_logits").AsTensor<float>().ToArray();
        float[] dc = results.First(r => r.Name == "dst_logits").AsTensor<float>().ToArray();
        float[] scope = results.First(r => r.Name == "scope_logits").AsTensor<float>().ToArray();
        float[] duty = results.First(r => r.Name == "duty_logits").AsTensor<float>().ToArray();
        float[] ord = results.First(r => r.Name == "order_logits").AsTensor<float>().ToArray();
        float[] so = results.First(r => r.Name == "src_off").AsTensor<float>().ToArray();
        float[] doff = results.First(r => r.Name == "dst_off").AsTensor<float>().ToArray();

        int kCount = BudgetK;
        var recs = new float[kCount * OrderPoints.RecordWidth];
        for (int k = 0; k < kCount; k++)
        {
            float prob = 1f / (1f + MathF.Exp(-ap[k]));
            int o = k * OrderPoints.RecordWidth;
            recs[o] = prob >= threshold ? 1f : 0f;
            if (recs[o] == 0f) continue;

            int srcIdx = ArgMax(sc, k * cCand, cCand);
            int dstIdx = ArgMax(dc, k * cCand, cCand);
            float candSrcX = objFeat[srcIdx * fObj] * 200f, candSrcY = objFeat[srcIdx * fObj + 1] * 200f;
            float candDstX = objFeat[dstIdx * fObj] * 200f, candDstY = objFeat[dstIdx * fObj + 1] * 200f;
            // src_off/dst_off in [-1,1] fraction of half-cell span
            float halfW = (float)(HeadlessEnv.CandCellW * 0.5), halfH = (float)(HeadlessEnv.CandCellH * 0.5);
            recs[o + 1] = candSrcX + so[k * 2] * halfW;
            recs[o + 2] = candSrcY + so[k * 2 + 1] * halfH;
            int scScope = ArgMax(scope, k * 4, 4);
            recs[o + 3] = (float)OrderPoints.ScopeRadiiKm[scScope];
            recs[o + 4] = ArgMax(duty, k * 6, 6);
            int nOrd = kCount > 0 ? ord.Length / kCount : 5;
            recs[o + 5] = ArgMax(ord, k * nOrd, nOrd);
            recs[o + 6] = candDstX + doff[k * 2] * halfW;
            recs[o + 7] = candDstY + doff[k * 2 + 1] * halfH;
        }
        return recs;
    }

    private static int ArgMax(float[] arr, int offset, int len)
    {
        int best = 0; float bv = arr[offset];
        for (int i = 1; i < len; i++) { float v = arr[offset + i]; if (v > bv) { bv = v; best = i; } }
        return best;
    }

    public void Dispose() => session.Dispose();
}
