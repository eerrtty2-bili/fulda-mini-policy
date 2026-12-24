namespace SilentCorridor;

internal enum OperationOrder { Attack, Breakthrough, Defend }

internal sealed record OperationSector(
    string Code, string Name, double X, double Y, double Radius,
    int InitialControl, int Pressure, OperationOrder Objective, string Formation, string? Command = null,
    string? Town = null)
{
    public Km Position => new(X, Y);
    public TownLayout Layout => TownLayouts.Find(Town) ?? TownLayouts.Nearest(Position);
}

internal sealed record OperationScenario(
    string Id, string Name, string Brief, int Turns, int Reserve, OperationSector[] Sectors, bool Mass = false);

internal static class FieldBattle
{
    internal const double ContactReach = .053;
}

internal sealed class FieldTraffic
{
    internal const double Separation = .0024;
}

internal readonly record struct Km(double X, double Y)
{
    public double Distance(Km other) => Math.Sqrt(Math.Pow(X - other.X, 2) + Math.Pow(Y - other.Y, 2));
    public Km Approach(Km other, double fraction) =>
        new(X + (other.X - X) * fraction, Y + (other.Y - Y) * fraction);
}

internal static class OperationScenarios
{
    internal static readonly System.Text.Json.JsonSerializerOptions Json = new()
    {
        PropertyNamingPolicy = System.Text.Json.JsonNamingPolicy.CamelCase,
        Converters = { new System.Text.Json.Serialization.JsonStringEnumConverter() }
    };
}
