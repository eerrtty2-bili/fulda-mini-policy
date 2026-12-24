using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace SilentCorridor;

// Standalone ONNX policy runner. Takes plain feature arrays so the same class can be dropped
// into the WPF game project later with zero changes to its inference contract.
public sealed class OnnxSlotPolicy : IDisposable
{
    private readonly InferenceSession session;
    private float[] state;

    public int StateDim { get; }
    public int NumCommands { get; }

    public OnnxSlotPolicy(string onnxPath)
    {
        session = new InferenceSession(onnxPath);
        var stDims = session.InputMetadata["state"].Dimensions;
        StateDim = stDims.Length >= 2 && stDims[1] > 0 ? stDims[1] : 0;
        var cmdDims = session.OutputMetadata["cmd_logits"].Dimensions;
        NumCommands = cmdDims.Length >= 3 && cmdDims[2] > 0 ? cmdDims[2] : 6;
        state = new float[Math.Max(1, StateDim)];
    }

    public void ResetState() => Array.Clear(state);

    // Returns (cmd, x_norm, y_norm, scoutMode) per action slot.
    public float[] Act(float[] unitFeat, float[] slotFeat, float[] objFeat,
        int n, int fUnit, int m, int fSlot, int o, int fObj,
        float gxMin, float gxMax, float gyMin, float gyMax, int gridW, int gridH,
        float temperature = 0f, Random? rng = null)
    {
        using var results = session.Run(new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("unit_feats", new DenseTensor<float>(unitFeat, new[] { 1, n, fUnit })),
            NamedOnnxValue.CreateFromTensor("slot_feats", new DenseTensor<float>(slotFeat, new[] { 1, m, fSlot })),
            NamedOnnxValue.CreateFromTensor("obj_feats", new DenseTensor<float>(objFeat, new[] { 1, o, fObj })),
            NamedOnnxValue.CreateFromTensor("state", new DenseTensor<float>(state, new[] { 1, Math.Max(1, StateDim) }))
        });

        var cmdT = results.First(r => r.Name == "cmd_logits").AsTensor<float>();
        var xyT = results.First(r => r.Name == "target_xy").AsTensor<float>();
        Tensor<float>? objLogT = results.FirstOrDefault(r => r.Name == "obj_logits")?.AsTensor<float>();
        Tensor<float>? stOut = results.FirstOrDefault(r => r.Name == "state_out")?.AsTensor<float>();
        if (stOut is not null)
        {
            int copy = Math.Min(state.Length, (int)stOut.Length);
            stOut.ToArray().AsSpan(0, copy).CopyTo(state);
        }

        float[] cmdArr = cmdT.ToArray();
        float[] xyArr = xyT.ToArray();
        var cmdBuf = new float[NumCommands];
        var act = new float[m * 4];
        for (int i = 0; i < m; i++)
        {
            Array.Copy(cmdArr, i * NumCommands, cmdBuf, 0, NumCommands);
            int cmd = Sample(cmdBuf, temperature, rng);
            float tx = Math.Clamp(xyArr[i * 2], 0f, 1f);
            float ty = Math.Clamp(xyArr[i * 2 + 1], 0f, 1f);
            if (objLogT is not null && (cmd == 1 || cmd == 2 || cmd == 5) && o > 0)
            {
                float[] objArr = objLogT.ToArray();
                int bestO = 0; float bestV = objArr[i * o];
                for (int oi = 1; oi < o; oi++) { float v = objArr[i * o + oi]; if (v > bestV) { bestV = v; bestO = oi; } }
                tx = objFeat[bestO * fObj];
                ty = objFeat[bestO * fObj + 1];
            }
            act[i * 4] = cmd;
            act[i * 4 + 1] = tx;
            act[i * 4 + 2] = ty;
            act[i * 4 + 3] = cmd == 5 ? 1 : 0;
        }
        return act;
    }

    private static int Sample(float[] logits, float temperature, Random? rng)
    {
        if (temperature <= 1e-6f || rng is null)
        {
            int best = 0; float bestV = logits[0];
            for (int i = 1; i < logits.Length; i++) if (logits[i] > bestV) { bestV = logits[i]; best = i; }
            return best;
        }
        double max = logits.Max(v => (double)v / temperature);
        var probs = logits.Select(v => Math.Exp(v / temperature - max)).ToArray();
        double sum = probs.Sum(), u = rng.NextDouble() * sum;
        for (int i = 0; i < probs.Length; i++) { u -= probs[i]; if (u <= 0) return i; }
        return probs.Length - 1;
    }

    public void Dispose() => session.Dispose();
}
