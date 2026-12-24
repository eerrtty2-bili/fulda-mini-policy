namespace SilentCorridor;

// Partial extension: adds headless accessors without modifying the game's source files.
internal sealed partial class MassFieldSimulation
{
    public void ForceRecountNow() => Recount();

    public (int LossNato, int LossWarsawPact) CumulativeLosses()
    {
        Recount();
        return (losses[0], losses[1]);
    }
}
