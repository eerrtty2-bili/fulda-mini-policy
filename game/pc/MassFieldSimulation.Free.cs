using System.IO;

namespace SilentCorridor;

internal sealed partial class MassFieldSimulation
{
    internal const double SiteRadius = .25;
    internal const int SiteLimit = 26;
    internal bool FreePlay { get; private set; }
    internal List<MassObjective> Sites { get; } = [];

    internal void EnterFreePlay()
    {
        FreePlay = true;
        Winner = null;
    }

    // Ambient movement uses each group's own position, never the player's private pins.
    private void FreeMovement()
    {
        var (first, last) = Dispatches?.Occupied ?? (0, 0);
        // Spread automatic planning across the 30-second refresh period.
        int slice = (Ticks - 1) % 30;
        for (int slot = slice; slot < Slots; slot += 30)
        {
            int side = slot / BattalionsPerSide;
            if (side == (int)PlayerSide && !AutoCommand) continue;
            int phase = (Ticks - 1) / 600;
            int group = slot % BattalionsPerSide;
            Km home = battalions[slot].Position;
            double angle = group * 2.39996 + phase * 1.7 + side * Math.PI;
            var center = new Km(home.X + Math.Cos(angle) * .65, home.Y + Math.Sin(angle) * .65);
            List<int>? movers = null;
            for (int id = slot * BattalionSize; id < (slot + 1) * BattalionSize; id++)
            {
                var unit = units[id];
                if (unit.Strength <= 0 || unit.Manual || unit.Duty == PersonnelDuty.Support ||
                    (Ticks - 1) % 600 >= 30 && unit.Order == MassOrder.Move ||
                    side == (int)PlayerSide && id >= first && id < last) continue;
                (movers ??= new(BattalionSize)).Add(id);
            }
            if (movers is not null) SetEntitiesDestination(movers, center, manual: false);
        }
    }

    internal MassObjective? AddSite(Km point)
    {
        point = MapDistance.Wrap(point);
        if (!FreePlay || Sites.Count >= SiteLimit || !WorldLand.Contains(point) ||
            Sites.Any(s => MapDistance.Between(s.Position, point) < .01)) return null;
        int number = Enumerable.Range(1, SiteLimit).First(i => Sites.All(s => s.Name != $"据点 {i:00}"));
        var site = new MassObjective
        {
            Name = $"据点 {number:00}", Position = point,
            Outline = Enumerable.Range(0, 40).Select(i => new Km(point.X + SiteRadius * Math.Cos(i * Math.PI / 20),
                point.Y + SiteRadius * Math.Sin(i * Math.PI / 20))).ToArray()
        };
        Sites.Add(site);
        UpdateSites(0);
        return site;
    }

    private void UpdateSites(int elapsed)
    {
        foreach (var site in Sites)
        {
            int present = 0;
            for (int slot = 0; slot < Slots && present != 3; slot++)
            {
                int mask = 1 << (slot / BattalionsPerSide);
                if ((present & mask) != 0 || !battalions[slot].Intersects(site.Position, SiteRadius, SiteRadius)) continue;
                for (int id = slot * BattalionSize; id < (slot + 1) * BattalionSize; id++)
                {
                    var unit = units[id];
                    if (unit.Strength <= 0 || MapDistance.NearestCopy(unit.Position, site.Position).Distance(site.Position) > SiteRadius) continue;
                    present |= mask;
                    break;
                }
            }
            MassSide? control = present switch { 1 => MassSide.Nato, 2 => MassSide.WarsawPact, _ => null };
            site.Contested = present == 3;
            site.HeldSeconds = control.HasValue && control == site.Control ? site.HeldSeconds + elapsed : 0;
            site.Control = control;
        }
    }

    internal void SaveSites(BinaryWriter writer)
    {
        writer.Write(FreePlay);
        writer.Write(Sites.Count);
        foreach (var site in Sites)
        {
            writer.Write(site.Name);
            WritePoint(writer, site.Position);
            writer.Write((int?)site.Control ?? -1);
            writer.Write(site.HeldSeconds);
        }
    }

    internal void LoadSites(BinaryReader reader)
    {
        if (reader.ReadBoolean()) EnterFreePlay();
        int count = reader.ReadInt32();
        if (count is < 0 or > SiteLimit || count > 0 && !FreePlay) throw new InvalidDataException("据点数量无效");
        for (int i = 0; i < count; i++)
        {
            string name = reader.ReadString();
            var p = ReadPoint(reader);
            if (!Enumerable.Range(1, SiteLimit).Any(n => name == $"据点 {n:00}") || Sites.Any(s => s.Name == name))
                throw new InvalidDataException("据点名称无效");
            var site = AddSite(p) ?? throw new InvalidDataException("据点位置无效");
            site.Name = name;
            var side = ReadSide(reader);
            int seconds = reader.ReadInt32();
            if (seconds < 0 || seconds > Ticks) throw new InvalidDataException("据点计时无效");
            if (side == site.Control) site.HeldSeconds = seconds;
        }
    }
}
