namespace SilentCorridor;

// Budgeted heuristic script teacher for v2.1. Emits at most K command records per decision.
// Fixed semantic slots grouped by (role: Infantry / Armor / Recon / Support, sub-cluster) so labels align per slot.
// No pre-marked objectives: targets are chosen from neutral terrain candidates using terrain favorability & enemy intel.
internal sealed class ScriptTeachers
{
    private readonly MassFieldSimulation battle;
    private readonly double[] candX, candY, candFav, candRate;

    internal ScriptTeachers(MassFieldSimulation battle, double[] candX, double[] candY, double[] candFav, double[] candRate)
    {
        this.battle = battle;
        this.candX = candX; this.candY = candY; this.candFav = candFav; this.candRate = candRate;
    }

    // Returns records (K*8 floats) and writes active apply flags into records[k*8].
    internal float[] ComputeBudgetOrders(int side, int kBudget)
    {
        var recs = new float[kBudget * OrderPoints.RecordWidth];
        int totalPerSide = MassFieldSimulation.PerSide;
        int baseId = side * totalPerSide;
        var units = battle.Units;
        double dir = side == 0 ? 1.0 : -1.0; // +x toward enemy for NATO (west), -x for WP (east)

        // Gather alive units of each duty with positions
        var byDuty = new List<(double X, double Y)>[5];
        for (int d = 0; d < 5; d++) byDuty[d] = new List<(double, double)>(16000);
        for (int i = 0; i < totalPerSide; i++)
        {
            var u = units[baseId + i];
            if (u.Strength <= 0) continue;
            int d = (int)u.Duty;
            if (d < 0 || d >= 5) d = 0;
            byDuty[d].Add((u.Position.X, u.Position.Y));
        }

        int nInf = (int)(kBudget * 0.375);
        int nArmor = (int)(kBudget * 0.25);
        int nRecon = Math.Max(1, (int)(kBudget * 0.125));
        int nSupport = kBudget - nInf - nArmor - nRecon;
        if (nSupport < 0) nSupport = 0;

        WriteRoleRecords(recs, 0, nInf, byDuty[0], 0, side, dir, scopeClass: 3, radiusKm: 4.0);
        WriteRoleRecords(recs, nInf, nArmor, byDuty[1], 1, side, dir, scopeClass: 3, radiusKm: 4.0);
        WriteRoleRecords(recs, nInf + nArmor, nRecon, byDuty[2], 2, side, dir, scopeClass: 2, radiusKm: 1.5);
        WriteRoleRecords(recs, nInf + nArmor + nRecon, nSupport, byDuty[4], 4, side, dir, scopeClass: 3, radiusKm: 4.0);
        return recs;
    }

    private void WriteRoleRecords(float[] recs, int slotStart, int slotCount, List<(double X, double Y)> pts,
                                  int role, int side, double dir, int scopeClass, double radiusKm)
    {
        int oWidth = OrderPoints.RecordWidth;
        if (slotCount <= 0) return;
        if (pts.Count == 0)
        {
            // Inactive apply=0 slots already zero-initialized
            return;
        }

        // Partition duty units into slotCount equal-Y-quantile clusters
        var sorted = pts.OrderBy(p => p.Y).ToList();
        for (int s = 0; s < slotCount; s++)
        {
            int a = s * sorted.Count / slotCount, b = (s + 1) * sorted.Count / slotCount;
            if (b <= a) { a = 0; b = sorted.Count; }
            double sx = 0, sy = 0;
            for (int j = a; j < b; j++) { sx += sorted[j].X; sy += sorted[j].Y; }
            double cx = sx / (b - a), cy = sy / (b - a);

            int bestC = PickTargetCandidate(cx, cy, role, side, dir);
            double dstX = candX[bestC], dstY = candY[bestC];
            double distDst = new Km(cx, cy).Distance(new Km(dstX, dstY));

            int orderType;
            if (role == 0) orderType = distDst < 1.2 ? 1 : 0;         // Infantry: Move to terrain -> Hold on position
            else if (role == 1) orderType = 0;                        // Armor: Move / maneuver breakthrough
            else if (role == 2) orderType = 2;                        // Recon: ScoutMove
            else orderType = 3;                                       // Support: Reserve / Rally rear staging

            int o = (slotStart + s) * oWidth;
            recs[o] = 1f;
            recs[o + 1] = (float)cx; recs[o + 2] = (float)cy;
            recs[o + 3] = (float)radiusKm;
            recs[o + 4] = role == 2 ? 2f : role; // duty filter matches cluster duty (0 inf, 1 armor, 2 recon, 4 support)
            recs[o + 5] = (float)orderType;
            recs[o + 6] = (float)dstX; recs[o + 7] = (float)dstY;
        }
    }

    private int PickTargetCandidate(double sx, double sy, int role, int side, double dir)
    {
        int best = 0;
        double bestScore = double.NegativeInfinity;
        // Local desired tactical anchor relative to cluster position, bounded distance so no map-edge pull
        double offset = role == 0 ? 10.0 : role == 1 ? 15.0 : role == 2 ? 22.0 : -10.0;
        double desiredX = sx + offset * dir;
        double desiredY = sy + (role == 2 ? ((side == 0 ? 1 : -1) * 3.0) : 0.0);
        for (int c = 0; c < candX.Length; c++)
        {
            double dx = candX[c] - desiredX, dy = candY[c] - desiredY;
            double dDesired = Math.Sqrt(dx * dx + dy * dy);
            // Terrain favorability dominates within local neighborhood around desired anchor
            double score = candFav[c] * 2.5 - dDesired * 0.30 - Math.Abs(dy) * 0.10;
            if (score > bestScore) { bestScore = score; best = c; }
        }
        return best;
    }
}
