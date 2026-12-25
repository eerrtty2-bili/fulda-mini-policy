namespace SilentCorridor;

// Shared constants & mappings for budgeted tactical commands (K command slots per decision).
// Command record layout (8 floats per slot):
// [apply, src_x_km, src_y_km, radius_km, duty_filter, order_type, dst_x_km, dst_y_km]
// duty_filter: 0 Inf, 1 Armor, 2 Recon, 3 Command, 4 Support, 5 Any
// order_type : 0 Move, 1 Hold(Defend), 2 ScoutMove, 3 Reserve(Rally), 4 Stop
internal static class OrderPoints
{
    internal const int RecordWidth = 8;
    internal static readonly double[] ScopeRadiiKm = [0.0, 0.4, 1.5, 4.0];

    internal static int ScopeFromRadius(double r)
    {
        if (r <= 0.15) return 0;
        if (r < 1.0) return 1;
        if (r < 2.5) return 2;
        return 3;
    }
}
