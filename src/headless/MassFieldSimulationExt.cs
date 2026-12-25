namespace SilentCorridor;

// Partial extension: headless performance helpers without modifying game source files.
internal sealed partial class MassFieldSimulation
{
    public void ForceRecountNow() => Recount();

    public (int LossNato, int LossWarsawPact) CumulativeLosses()
    {
        Recount();
        return (losses[0], losses[1]);
    }

    public (long AliveNato, long AliveWp) AlivePersonnel()
    {
        long a = 0, b = 0;
        for (int i = 0; i < units.Length; i++)
        {
            if (units[i].Strength <= 0) continue;
            if (units[i].Side == 0) a += units[i].Personnel; else b += units[i].Personnel;
        }
        return (a, b);
    }

    // Toggle heavy per-tick full-battalion scan flags. unit.Manual stays true so script agents never override AI orders.
    public void SetManualMovementScanFlags(bool value) => Array.Fill(manualMovement, value);

    // Lightweight direct movement order via game's own SetRoute & movement/town avoidance.
    public void FastMoveEntities(IEnumerable<int> ids, Km destination, MassOrder order, bool? scoutSet)
    {
        destination = MapDistance.Wrap(destination);
        if (!WorldLand.Contains(destination)) return;
        foreach (int id in ids)
        {
            var unit = units[id];
            if (unit.Strength <= 0) continue;
            var local = LocalOffset(unit, MassRoster.SlotsPerPlatoon);
            var pos = MapDistance.Wrap(new Km(destination.X + local.X * 0.6, destination.Y + local.Y * 0.6));
            if (!WorldLand.Contains(pos)) pos = destination;
            SetRoute(unit, pos, append: false, order, manual: true, plotLocal: false, branch: null);
            if (scoutSet.HasValue) unit.Scouting = scoutSet.Value;
        }
    }
}
