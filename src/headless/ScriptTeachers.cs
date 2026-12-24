namespace SilentCorridor;

// Explicit heuristic teachers that emit clean per-battalion labels (cmd, tx, ty, scout).
// cmd codes: 0 Keep, 1 Move, 2 Rally, 3 Defend, 4 Stop, 5 ScoutMove.
internal sealed class ScriptTeachers(MassFieldSimulation battle, MassRoster roster)
{
    internal const int NumCommands = 6;
    private bool assignReady;
    private readonly int[] nearObj = new int[MassFieldSimulation.BattalionsPerSide];
    private readonly int[] secondObj = new int[MassFieldSimulation.BattalionsPerSide];

    internal float[] ComputeLabels(int side, int style)
    {
        int m = MassFieldSimulation.BattalionsPerSide;
        var labels = new float[m * 4];
        var objectives = battle.FreePlay ? battle.Sites.ToArray() : battle.Objectives;
        int firstSlot = side * m;
        var slots = battle.Battalions;

        var objCenters = new Km[objectives.Length];
        for (int j = 0; j < objectives.Length; j++) objCenters[j] = objectives[j].Position;
        var rngUnused = new Random(HashSeed(style, battle.Ticks / 600));
        _ = rngUnused;

        if (!assignReady)
        {
            for (int i = 0; i < m; i++)
            {
                var bp = slots[firstSlot + i].Position;
                int n1 = 0, n2 = 0; double dd1 = double.PositiveInfinity, dd2 = double.PositiveInfinity;
                for (int j = 0; j < objectives.Length; j++)
                {
                    double wx = MapDistance.NearestCopy(objCenters[j].X, bp.X);
                    double dx = wx - bp.X, dy = objCenters[j].Y - bp.Y;
                    double d = Math.Sqrt(dx * dx + dy * dy);
                    if (d < dd1) { dd2 = dd1; n2 = n1; dd1 = d; n1 = j; }
                    else if (d < dd2) { dd2 = d; n2 = j; }
                }
                nearObj[i] = n1; secondObj[i] = n2;
            }
            assignReady = true;
        }
        var repX = new double[m];
        var repY = new double[m];
        var hasRep = new bool[m];
        for (int other = 0; other < m; other++)
        {
            var rep = battle.ReportFor((1 - side) * m + other);
            if (rep is { } c) { hasRep[other] = true; repX[other] = c.Position.X; repY[other] = c.Position.Y; }
        }
        for (int i = 0; i < m; i++)
        {
            int slot = firstSlot + i;
            var b = slots[slot];
            int o = i * 4;
            labels[o] = 0; labels[o + 1] = 0; labels[o + 2] = 0; labels[o + 3] = 0;
            if (b.Count < 40 || objectives.Length == 0) continue;

            Km pos = b.Position;
            // Nearest known opposing contact to this battalion (uses shared reported intel).
            double nearestEnemyDist = double.PositiveInfinity;
            Km nearestEnemy = default;
            for (int other = 0; other < m; other++)
            {
                if (!hasRep[other]) continue;
                double wx = MapDistance.NearestCopy(repX[other], pos.X);
                double dx = wx - pos.X, dy = repY[other] - pos.Y;
                double d = Math.Sqrt(dx * dx + dy * dy);
                if (d < nearestEnemyDist) { nearestEnemyDist = d; nearestEnemy = new Km(wx, repY[other]); }
            }

            // Duty check & sticky objective target (labels depend ONLY on current state, no Order/meanDest history)
            var units = battle.Units;
            int uStart = slot * MassFieldSimulation.BattalionSize;
            bool isSupport = units[uStart].Duty == PersonnelDuty.Support;
            bool isRecon = units[uStart].Scouting || units[uStart].Duty == PersonnelDuty.Recon;
            Km meanDest = pos; bool majorityMoving = false;

            if (objectives.Length > 0)
            {
                int assigned = PickSticky(i, style, objectives.Length);
                Km target = objCenters[assigned];
                Km dest = target;

                double distObj = Math.Sqrt(Math.Pow(MapDistance.NearestCopy(target.X, pos.X) - pos.X, 2) + Math.Pow(target.Y - pos.Y, 2));
                bool inZone = distObj < 0.20;  // inside SiteRadius (0.25 km) capture circle

                if (style == 0) // balanced: march to sector -> hold in zone -> engage very close contacts
                {
                    if (isSupport)
                    {
                        dest = new Km(target.X + (side == 0 ? -1.8 : 1.8), target.Y + ((i % 5) - 2) * .2);
                        labels[o] = 1;
                        WritePoint(labels, o, dest);
                    }
                    else if (inZone)
                    {
                        labels[o] = 3; // Defend in zone (pure function of position & contested state)
                        labels[o + 1] = (float)(pos.X / 200.0); labels[o + 2] = (float)(pos.Y / 200.0);
                    }
                    else
                    {
                        dest = target;  // exact objective center so units land inside SiteRadius
                        labels[o] = isRecon ? 5 : 1;
                        labels[o + 3] = isRecon ? 1 : 0;
                        WritePoint(labels, o, dest);
                    }
                }
                else if (style == 1) // aggressive: push to center, chase nearby enemies
                {
                    dest = target;  // aggressive: straight to exact objective center
                    labels[o] = isRecon ? 5 : 1;
                    labels[o + 3] = isRecon ? 1 : 0;
                    WritePoint(labels, o, dest);
                }
                else // defensive: perimeter staging and firm hold inside zone
                {
                    double depth = (i % 3) * .4 + .3;
                    Km hold = new Km(target.X + (side == 0 ? -depth : depth), target.Y + ((i % 7) - 3) * .25);
                    if (inZone || objectives[assigned].Control == (MassSide?)side && distObj < 1.2)
                    {
                        labels[o] = 3;
                        labels[o + 1] = (float)(pos.X / 200.0); labels[o + 2] = (float)(pos.Y / 200.0);
                    }
                    else
                    {
                        labels[o] = isRecon ? 5 : 1;
                        labels[o + 3] = isRecon ? 1 : 0;
                        WritePoint(labels, o, hold);
                    }
                }
            }
        }
        _ = roster;
        return labels;
    }

    private int PickSticky(int i, int style, int count)
    {
        if (count <= 1) return nearObj[i] % Math.Max(1, count);
        if (style == 1) return (i % 9 < 5) ? nearObj[i] : secondObj[i];
        if (style == 0) return (i % 5 == 0) ? secondObj[i] : nearObj[i];
        return nearObj[i];
    }

    private static void ApplyOnCourseKeep(float[] labels, int o, Km dest, Km meanDest, bool majorityMoving)
    {
        if (labels[o] != 1 && labels[o] != 5) return;
        if (!majorityMoving) return;
        double dx = meanDest.X - dest.X, dy = meanDest.Y - dest.Y;
        if (dx * dx + dy * dy < 0.35 * 0.35)
        {
            labels[o] = 0; // already marching toward intended point: keep going without re-ordering
            labels[o + 3] = 0;
        }
    }

    private static void WritePoint(float[] labels, int o, Km p)
    {
        labels[o + 1] = (float)(p.X / 200.0);
        labels[o + 2] = (float)(p.Y / 200.0);
    }

    private static int HashSeed(int style, int phase) => style * 7919 + phase * 31 + 17;
}
