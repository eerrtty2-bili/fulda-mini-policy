using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

namespace SilentCorridor;

public partial class App : Application
{
    protected override void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);
        DispatcherUnhandledException += (_, args) =>
        {
            try { File.WriteAllText(Path.Combine(Path.GetTempPath(), "silent-demo-crash.txt"), args.Exception.ToString()); } catch { }
        };
        AppDomain.CurrentDomain.UnhandledException += (_, args) =>
        {
            try { File.WriteAllText(Path.Combine(Path.GetTempPath(), "silent-demo-crash.txt"), args.ExceptionObject?.ToString() ?? "unknown"); } catch { }
        };
        IReadOnlyList<OperationScenario> scenarios;
        try
        {
            GameFiles.CheckMaps();
            scenarios = OperationScenarios.Load(GameFiles.Scenarios);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or JsonException)
        {
            MessageBox.Show(error.Message, "静默走廊 · 无法读取游戏数据", MessageBoxButton.OK, MessageBoxImage.Warning);
            Shutdown(2);
            return;
        }
        if (e.Args.Length == 2 && e.Args[0] == "--verify")
        {
            try
            {
                VerifyCampaigns();
                VerifyOperations(scenarios);
                VerifyFieldReactions(scenarios[0]);
                VerifyRangeAndOccupation(scenarios[0]);
                VerifyCommandPlanAndTraffic(scenarios[0]);
                string detail = VerifyFieldGeometry(scenarios[0]);
                foreach (var scenario in scenarios.Where(scenario => !scenario.Mass)) VerifyFieldBattle(scenario);
                foreach (var scenario in scenarios.Where(scenario => !scenario.Mass)) VerifyAutoCommand(scenario);
                VerifyAutoPath(scenarios[0]);
                VerifyClearedFormationStops(scenarios[0]);
                File.WriteAllText(e.Args[1], $"PASS · {scenarios.Count} direct-command scenario wins, {Campaign.Seats.Length} seats, town control, world wrap and {Campaign.Seats.Length * 2} legacy playthroughs.\n{detail}");
                Shutdown(0);
            }
            catch (Exception error)
            {
                File.WriteAllText(e.Args[1], error.ToString());
                Shutdown(1);
            }
            return;
        }

        if (e.Args.Length == 2 && e.Args[0] == "--verify-mass-select")
        {
            try
            {
                var scenario = scenarios.First(item => item.Mass);
                var roster = new MassRoster();
                var simulation = new MassFieldSimulation(scenario);
                int squad = Enumerable.Range(0, roster.Count).First(id => roster.Grade[id] == 5 &&
                    roster.EntityIds(id).All(entity => simulation.Units[entity].Duty == PersonnelDuty.Infantry));
                var entities = roster.EntityIds(squad).ToArray();
                if (entities.Length != MassRoster.SoldiersPerSquad)
                    throw new InvalidOperationException("Squad did not map to 10 entities.");
                Km target = new(100, 90);
                simulation.SetEntitiesDestination(entities, target);
                simulation.Run(8);
                if (entities.Any(id => !simulation.Units[id].Manual))
                    throw new InvalidOperationException("Individual order was not marked manual.");
                int division = roster.TopDivisions[0];
                if (roster.EntityIds(division).Sum(id => simulation.Units[id].Personnel) != 10_000)
                    throw new InvalidOperationException("Division did not map to 10,000 personnel.");
                File.WriteAllText(e.Args[1], $"PASS · infantry squad {entities.Length} entities, division 10,000 personnel, individual manual order preserved.");
                Shutdown(0);
            }
            catch (Exception error)
            {
                File.WriteAllText(e.Args[1], error.ToString());
                Shutdown(1);
            }
            return;
        }
        if (e.Args.Length == 2 && e.Args[0] == "--mass-roster-bench")
        {
            try
            {
                File.WriteAllText(e.Args[1], MassRoster.Benchmark());
                Shutdown(0);
            }
            catch (Exception error)
            {
                File.WriteAllText(e.Args[1], error.ToString());
                Shutdown(1);
            }
            return;
        }
        if (e.Args.Length == 2 && e.Args[0] == "--verify-mass-roster")
        {
            try
            {
                var roster = new MassRoster();
                double nato = 0, warsaw = 0;
                for (int division = 0; division < MassRoster.Divisions; division++)
                {
                    nato += roster.Strength[roster.TopDivisions[division]];
                    warsaw += roster.Strength[roster.TopDivisions[MassRoster.Divisions + division]];
                }
                if (roster.Count != 2 * roster.SideCount ||
                    Math.Abs(nato - MassRoster.SoldiersPerSide) > .01 ||
                    Math.Abs(warsaw - MassRoster.SoldiersPerSide) > .01)
                    throw new InvalidOperationException("Mass roster did not build 100,000 men per side.");
                if (roster.Children(roster.TopDivisions[0]).Count() != MassRoster.BrigadesPerDivision)
                    throw new InvalidOperationException("Mass roster division did not expose its brigades.");
                int[] tanks = roster.ArmyGroups.Select(group =>
                    roster.EntityIds(group).Count(id => roster.IsTank(roster.RosterByEntity[id]))).ToArray();
                File.WriteAllText(e.Args[1], $"PASS · {MassRoster.SoldiersPerSide:N0} personnel per side, {tanks[0]:N0} NATO tanks, {tanks[1]:N0} Pact tanks.");
                Shutdown(0);
            }
            catch (Exception error)
            {
                File.WriteAllText(e.Args[1], error.ToString());
                Shutdown(1);
            }
            return;
        }
        if (e.Args.Length == 2 && e.Args[0] == "--mass-field-bench")
        {
            try
            {
                File.WriteAllText(e.Args[1], MassFieldSimulation.Benchmark(scenarios.First(item => item.Mass), 300));
                Shutdown(0);
            }
            catch (Exception error)
            {
                File.WriteAllText(e.Args[1], error.ToString());
                Shutdown(1);
            }
            return;
        }
        if (e.Args.Length == 2 && e.Args[0] == "--verify-mass-field")
        {
            try
            {
                var simulation = new MassFieldSimulation();
                if (simulation.Units.Count != MassFieldSimulation.PerSide * 2)
                    throw new InvalidOperationException("Mass field did not create 200,000 entities.");
                var watch = System.Diagnostics.Stopwatch.StartNew();
                simulation.Run(180);
                watch.Stop();
                if (watch.Elapsed.TotalSeconds > 8)
                    throw new InvalidOperationException($"Mass field is too slow ({watch.Elapsed.TotalSeconds:0.0}s for 180 ticks).");
                if (simulation.Units.Any(unit => !double.IsFinite(unit.Position.X) || !double.IsFinite(unit.Position.Y) || unit.Strength < 0))
                    throw new InvalidOperationException("Mass field produced invalid state.");
                File.WriteAllText(e.Args[1], $"PASS · 200,000 entities, {simulation.FullDetail} full detail, {simulation.Contacts} contacts, 180 ticks in {watch.Elapsed.TotalSeconds:0.00}s.");
                Shutdown(0);
            }
            catch (Exception error)
            {
                File.WriteAllText(e.Args[1], error.ToString());
                Shutdown(1);
            }
            return;
        }
        if (e.Args.Length == 2 && e.Args[0] == "--mass-map-bench")
        {
            var campaign = new OperationsWindow(scenarios);
            MainWindow = campaign;
            campaign.Show();
            Dispatcher.InvokeAsync(() =>
            {
                try { File.WriteAllText(e.Args[1], campaign.BenchmarkMassMap()); Shutdown(0); }
                catch (Exception error) { File.WriteAllText(e.Args[1], error.ToString()); Shutdown(1); }
            }, DispatcherPriority.ApplicationIdle);
            return;
        }
        if (e.Args.Length == 2 && e.Args[0] is "--mass-map-stress" or "--mass-map-soak" or "--mass-speed")
        {
            var scratch = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(e.Args[1]))!, $"silent-corridor-stress-{Guid.NewGuid():N}.json");
            var campaign = new OperationsWindow(scenarios, scratch);
            MainWindow = campaign;
            campaign.Show();
            Dispatcher.InvokeAsync(async () =>
            {
                try
                {
                    string report = e.Args[0] == "--mass-speed" ? await campaign.MeasureMassClock() :
                        await campaign.StressMassMap(e.Args[0] == "--mass-map-soak" ? 4 : 1);
                    File.WriteAllText(e.Args[1], report);
                    Shutdown(0);
                }
                catch (Exception error) { File.WriteAllText(e.Args[1], error.ToString()); Shutdown(1); }
            }, DispatcherPriority.ApplicationIdle);
            return;
        }
        if (e.Args.Length == 2 && e.Args[0] is "--verify-demo" or "--verify-campaign")
        {
            var campaign = new OperationsWindow(scenarios, e.Args[1] + ".save.json");
            MainWindow = campaign;
            campaign.Show();
            Dispatcher.InvokeAsync(() =>
            {
                try
                {
                    campaign.VerifyContinuousCampaign(e.Args[1] + ".png");
                    File.WriteAllText(e.Args[1], "PASS · Duty filter, fast clock, contact stacks, enemy losses, free play, site control, subordinate routes, trim, clear, relay edits, route pixels, paused and active pins, continuous plotting, zoom, box gestures, selection scope, group orders and recall, automatic command defaults, shared campaign, seat dispatch, manual relay, delegation, receipt delay, fixed-seat tasks, review, forecast isolation, crew migration, map, orders and save/load.");
                    Shutdown(0);
                }
                catch (Exception error)
                {
                    File.WriteAllText(e.Args[1], error.ToString());
                    Shutdown(1);
                }
            }, DispatcherPriority.ApplicationIdle);
            return;
        }
        if (e.Args.Length == 0)
        {
            var start = new StartWindow(scenarios);
            MainWindow = start;
            start.Show();
            return;
        }
        if (e.Args[0] is "--demo-full" or "--campaign")
        {
            var campaign = new OperationsWindow(scenarios);
            campaign.OpenMassPreview();
            MainWindow = campaign;
            campaign.Show();
            return;
        }
        bool legacy = e.Args.Length > 0 && e.Args[0] is "--legacy" or "--verify-ui-legacy" or "--capture-detail";
        string? save = e.Args.Length == 2 && e.Args[0] is "--verify-ui" or "--verify-ui-legacy"
            ? e.Args[1] + ".save.json" : null;
        Window window = legacy ? new MainWindow(save) : new OperationsWindow(scenarios, save);
        MainWindow = window;
        window.Show();
        if (e.Args.Length == 2 && e.Args[0] == "--capture-detail") ((MainWindow)window).ShowDetailForCapture();
        if (e.Args.Length == 2 && e.Args[0] is "--capture-town" or "--capture-town-action")
            ((OperationsWindow)window).OpenTownForCapture(e.Args[0] == "--capture-town-action");
        if (e.Args.Length == 2 && e.Args[0] is "--capture" or "--capture-detail" or "--capture-town" or "--capture-town-action" or "--verify-ui" or "--verify-ui-legacy" or "--map-perf")
            Dispatcher.InvokeAsync(async () =>
            {
                if (e.Args[0] == "--map-perf")
                {
                    File.WriteAllText(e.Args[1], ((OperationsWindow)window).MeasureMapDrawing());
                    Shutdown(0);
                    return;
                }
                if (e.Args[0] is "--verify-ui" or "--verify-ui-legacy")
                {
                    try
                    {
                        if (window is OperationsWindow operation)
                        {
                            operation.SuppressDialogs = true;
                            operation.SuppressAutoCommand = true;
                            operation.VerifyControls();
                            await operation.VerifyMapImages();
                        }
                        else ((MainWindow)window).VerifyControls();
                        File.WriteAllText(e.Args[1], "PASS · Window controls, task flow, map interaction, and save/load.");
                        Shutdown(0);
                    }
                    catch (Exception error)
                    {
                        File.WriteAllText(e.Args[1], error.ToString());
                        Shutdown(1);
                    }
                    return;
                }
                var content = (FrameworkElement)window.Content;
                var image = new RenderTargetBitmap((int)content.ActualWidth, (int)content.ActualHeight, 96, 96, PixelFormats.Pbgra32);
                image.Render(content);
                var encoder = new PngBitmapEncoder();
                encoder.Frames.Add(BitmapFrame.Create(image));
                using var file = File.Create(e.Args[1]);
                encoder.Save(file);
                Shutdown(0);
            }, DispatcherPriority.ApplicationIdle);
    }

    private static void VerifyFieldBattle(OperationScenario scenario)
    {
        static void Require(bool success, string message)
        {
            if (!success) throw new InvalidOperationException(message);
        }

        var battle = new FieldBattle(scenario);
        Require(battle.State.Units.Count(unit => !unit.Opposing) >= 190 &&
            battle.Enemies.Count() == scenario.Sectors.Sum(area => area.Opponent?.Units ?? 0),
            "Direct-command forces were not deployed.");
        for (int sector = 0; sector < scenario.Sectors.Length; sector++)
        {
            var objective = scenario.Sectors[sector];
            int leader = objective.DefaultCommand;
            int enemy = battle.Enemies.First(unit => unit.Sector == sector).Id;
            Require(!battle.CanAttack(leader, enemy) && battle.ClearArea(leader, sector), "An out-of-range area attack was rejected.");
            Require(battle.SetReaction(leader, FieldReaction.EngageNearby), "The formation could not change autonomous orders.");
            Require(battle.Move(leader, objective.Layout.Objective, false), "The formation rejected a valid waypoint.");
            for (int tick = 0; tick < 260 && !battle.CanAttackArea(leader, sector) && !battle.Present(leader, sector); tick++)
                battle.Advance(1);
            var locations = battle.Group(leader).Select(unit => unit.Position).ToArray();
            Require(locations.Length > 0 && locations.Length == locations.Distinct().Count(), $"{objective.Name}: formation members overlapped or were lost during approach.");
            int? reachable = battle.Enemies.Where(unit => unit.Sector == sector && battle.CanAttack(leader, unit.Id))
                .Select(unit => (int?)unit.Id).FirstOrDefault();
            if (reachable is int target)
            {
                Require(battle.Attack(leader, target), $"{objective.Name}: reachable target was not accepted.");
                battle.ClearArea(leader, sector);
            }
            battle.Advance(30);
            for (int attempt = 0; attempt < 8 && battle.Area(sector).Remaining > 0; attempt++)
            {
                var contact = battle.Enemies.First(unit => unit.Sector == sector);
                if (!battle.CanAttack(leader, contact.Id))
                {
                    battle.Move(leader, contact.Position, false);
                    battle.Advance(85);
                }
                if (battle.CanAttack(leader, contact.Id)) battle.Attack(leader, contact.Id);
                battle.ClearArea(leader, sector);
                battle.Advance(30);
            }
            if (!battle.Present(leader, sector))
            {
                battle.Move(leader, objective.Layout.Objective, false);
                battle.Advance(120);
            }
            if (objective.Objective == OperationOrder.Defend)
            {
                Require(!battle.Complete(sector) && battle.Guard(leader), $"{objective.Name}: defense required an explicit guard order.");
                battle.Advance(30);
            }
            Require(battle.Complete(sector), $"{objective.Name}: did not complete, {battle.Area(sector)}, " +
                $"available formation {battle.Group(leader).Count()}.");
        }
        Require(battle.Won, $"{scenario.Name}: all objectives reached but victory was not recorded.");
        var options = OperationScenarios.Json;
        var saved = JsonSerializer.Deserialize<FieldBattleState>(JsonSerializer.Serialize(battle.State, options), options)!;
        var replay = new FieldBattle(scenario, saved);
        Require(replay.Won && replay.State.Seconds == battle.State.Seconds, "Direct-command result changed when reloaded.");

        var transit = new FieldBattle(scenario);
        var traveler = transit.Group(0).First();
        traveler.Position = new(199.96, 100);
        Require(transit.Move(traveler.Id, new(200.18, 100), false), "The world layer did not accept a waypoint.");
        transit.Advance(25);
        Require(traveler.Position.X > 200.15, "A unit could not cross the high-resolution theater border.");
        traveler.Position = new(MapDistance.WorldBottomRight.X - .08, 100);
        Require(transit.Move(traveler.Id, new(MapDistance.WorldTopLeft.X + .08, 100), false), "A wrapped waypoint was rejected.");
        transit.Advance(25);
        Require(traveler.Position.X < MapDistance.WorldTopLeft.X + .1, "A unit took the long route around the world seam.");
        Km start = traveler.Position;
        transit.Move(traveler.Id, new(start.X + .03, start.Y), false);
        transit.Move(traveler.Id, new(start.X + .06, start.Y), true);
        Require(transit.SetPatrol(traveler.Id, true), "A queued patrol was rejected.");
        bool reachedFarPoint = false, returned = false;
        for (int i = 0; i < 32 && !returned; i++)
        {
            transit.Advance(1);
            reachedFarPoint |= traveler.Position.X >= start.X + .058;
            returned = reachedFarPoint && traveler.Position.X < start.X + .012;
        }
        Require(returned && traveler.Route.Count > 0 && traveler.PatrolTrack.Count > 0,
            "A patrol stopped at its original destination.");
        transit.Stop(traveler.Id);
        Require(traveler.Route.Count == 0 && traveler.PatrolTrack.Count == 0, "Stop did not cancel the repeating patrol.");
    }

    private static void VerifyAutoCommand(OperationScenario scenario)
    {
        var battle = new FieldBattle(scenario) { AutoCommand = true };
        for (int tick = 0; tick < battle.Deadline && !battle.Finished; tick++) battle.Advance(1);
        if (!battle.Won)
            throw new InvalidOperationException($"{scenario.Name}: unattended auto command did not win. " +
                string.Join(" | ", Enumerable.Range(0, scenario.Sectors.Length).Select(index =>
                    $"{scenario.Sectors[index].Name} {battle.Area(index)} complete={battle.Complete(index)}")));
    }

    private static void VerifyAutoPath(OperationScenario scenario)
    {
        var battle = new FieldBattle(scenario);
        var layout = scenario.Sectors[0].Layout;
        var group = battle.Group(scenario.Sectors[0].DefaultCommand).ToArray();
        for (int index = 0; index < group.Length; index++)
        {
            Km point = layout.At(-320 + index % 6 * 125, -170 + index / 6 * 68);
            battle.Move(group[index].Id, point, false);
        }
        battle.Advance(260);
        var ground = TownGround.For(layout);
        int inside = group.Count(unit => unit.Active && ground.Covers(unit.Position) && !ground.Walkable(unit.Position));
        int stuck = group.Count(unit => unit.Active && unit.BlockedTicks > 30);
        if (inside > 0 || stuck > 0)
            throw new InvalidOperationException($"{scenario.Name}: auto path repair failed ({inside} inside buildings, {stuck} still blocked).");
    }

    private static void VerifyClearedFormationStops(OperationScenario scenario)
    {
        var battle = new FieldBattle(scenario);
        int leader = scenario.Sectors[0].DefaultCommand;
        if (!battle.ClearArea(leader, 0)) throw new InvalidOperationException("Could not order the opening area attack.");
        for (int tick = 0; tick < 900 && !battle.Complete(0); tick++) battle.Advance(1);
        if (!battle.Complete(0)) throw new InvalidOperationException("The area attack did not clear its objective.");
        battle.Advance(60);
        var group = battle.Group(leader).ToArray();
        int moving = group.Count(unit => unit.Route.Count > 0);
        int stale = group.Count(unit => unit.Order is FieldOrder.ClearArea or FieldOrder.Target);
        int blocked = group.Count(unit => unit.BlockedTicks >= 6);
        if (moving > 0 || stale > 0 || blocked > 0)
            throw new InvalidOperationException("A cleared objective left troops marching in place (" +
                $"{moving} moving, {stale} stale orders, {blocked} blocked).");
    }

    private static void VerifyCommandPlanAndTraffic(OperationScenario scenario)
    {
        static void Require(bool condition, string details)
        {
            if (!condition) throw new InvalidOperationException(details);
        }

        var battle = new FieldBattle(scenario);
        var children = Campaign.Children[0];
        var first = battle.Group(children[0]).First();
        var second = battle.Group(children[1]).First();
        foreach (var unit in battle.Group(0))
            if (unit != first && unit != second) unit.Readiness = 0;
        first.Position = new(10, 100);
        second.Position = new(10, 101);
        Require(battle.Position(0) == first.Position || battle.Position(0) == second.Position,
            "The command marker anchored in empty space between detached groups.");
        var plan = battle.OpenPlan(0);
        plan.Phases[0].Branches.Add(new() { Recipient = children[0], Waypoints = [new(10.032, 100)], GuardOnArrival = true });
        plan.Phases[0].Branches.Add(new() { Recipient = children[1], Waypoints = [new(10.046, 101)] });
        plan.Phases.Add(new() { Branches = [new() { Recipient = children[0], Waypoints = [new(10.075, 100)] }] });
        Require(!battle.StartPhase(plan, 1) && battle.StartPhase(plan, 0) && first.Route.Count > 0 && second.Route.Count > 0,
            "Command plan did not coordinate its subordinate routes in phase order.");
        battle.Advance(1);
        var stored = JsonSerializer.Deserialize<FieldBattleState>(JsonSerializer.Serialize(battle.State, OperationScenarios.Json),
            OperationScenarios.Json)!;
        var resumed = new FieldBattle(scenario, stored);
        var resumedPlan = resumed.FindPlan(0)!;
        resumed.Advance(8);
        Require(resumedPlan.Phases[0].Status == FieldPhaseStatus.Complete &&
            resumed.Unit(first.Id)?.Order == FieldOrder.Guard && resumed.Unit(second.Id)?.Order == FieldOrder.Idle,
            "Plan state or arrival instructions were not preserved across load.");
        Require(resumed.StartPhase(resumedPlan, 1) && resumed.Stop(first.Id), "Could not override an executing phase.");
        resumed.Advance(1);
        Require(resumedPlan.Phases[1].Status == FieldPhaseStatus.Interrupted, "An overridden instruction was counted as an arrival.");

        var lead = new FieldUnit { Id = 1, Position = new(10, 10) };
        var blocker = new FieldUnit { Id = 2, Position = new(10.006, 10) };
        var nearby = new FieldUnit { Id = 3, Position = new(10, 10.004) };
        var traffic = new FieldTraffic([lead, blocker, nearby]);
        Require(!traffic.CanMove(lead, new(10.012, 10)) &&
            !traffic.CanMove(lead, new(10.004, 10)) && traffic.CanMove(lead, new(10.003, 9.999)),
            "Continuous traffic permitted a crossing or incorrectly blocked movement within a grid cell.");

        var local = new FieldBattle(scenario);
        var unitInTown = local.Group(0).First();
        var layout = scenario.Sectors[0].Layout;
        unitInTown.Position = layout.At(-300, 100);
        Km origin = unitInTown.Position;
        Require(local.Move(unitInTown.Id, layout.At(-275, 100), false), "A short town route was rejected.");
        int estimate = local.Estimate(unitInTown).Seconds;
        local.Advance(1);
        Require(unitInTown.Position.Distance(origin) is > .001 and < .0055 && estimate is >= 5 and <= 12,
            "Local movement or estimated arrival used theater speed.");
        var meeting = new FieldBattle(scenario);
        var opposite = meeting.Group(0).Take(2).ToArray();
        Km left = layout.At(-340, 140), right = layout.At(-308, 140);
        opposite[0].Position = left;
        opposite[1].Position = right;
        Require(meeting.Move(opposite[0].Id, right, false) && meeting.Move(opposite[1].Id, left, false),
            "A short two-way movement could not be planned.");
        for (int tick = 0; tick < 40; tick++)
        {
            meeting.Advance(1);
            Require(opposite[0].Position.Distance(opposite[1].Position) >= FieldTraffic.Separation * .6 - 1e-7,
                "Opposing pedestrian routes crossed through occupied space.");
        }
        Require(opposite[0].Position.Distance(right) < .006 && opposite[1].Position.Distance(left) < .006,
            "Short intersecting routes stayed blocked on otherwise open ground.");
    }

    private static void VerifyFieldReactions(OperationScenario scenario)
    {
        foreach (bool moving in new[] { false, true })
        foreach (var reaction in Enum.GetValues<FieldReaction>())
        {
            var battle = new FieldBattle(scenario);
            var friend = battle.Group(0).First();
            var opponent = battle.Enemies.First();
            foreach (var unit in battle.State.Units)
                if (unit != friend && unit != opponent) unit.Readiness = 0;
            friend.Position = new(10, 100.010);
            opponent.Position = opponent.Station = new(10, 100);
            opponent.Order = reaction == FieldReaction.EngageNearby ? FieldOrder.Idle : FieldOrder.Guard;
            int readiness = opponent.Readiness;
            if (!battle.SetReaction(friend.Id, reaction) || moving && !battle.Move(friend.Id, new(10, 100.052), false))
                throw new InvalidOperationException("The unit could not accept its standing order and waypoint.");
            battle.Advance(3);
            bool responded = opponent.Readiness < readiness;
            if (responded != (reaction != FieldReaction.HoldFire) || (friend.Route.Count > 0) != moving ||
                battle.InContact(friend) != (reaction != FieldReaction.HoldFire || friend.Readiness < 6))
                throw new InvalidOperationException($"{reaction}: autonomous contact state or the player's route is inconsistent.");
        }
    }

    private static void VerifyRangeAndOccupation(OperationScenario scenario)
    {
        var battle = new FieldBattle(scenario);
        var near = battle.Group(0).First();
        var far = battle.Group(0).Skip(1).First();
        var enemy = battle.Enemies.First(unit => unit.Sector == 0);
        near.Position = new(10, 100);
        far.Position = new(10, 101);
        enemy.Position = new(10, 100.04);
        if (battle.Present(0, 0) || battle.AttackersInRange(0, enemy.Id) != 1 || !battle.Attack(0, enemy.Id) ||
            near.Target != enemy.Id || far.Target != enemy.Id)
            throw new InvalidOperationException("Target selection incorrectly used occupancy or failed to assign the out-of-range group.");
        int before = enemy.Readiness;
        battle.Advance(3);
        if (enemy.Readiness >= before || battle.Complete(0))
            throw new InvalidOperationException("Off-zone fire failed or awarded occupation.");
        if (!battle.ContactFront().Any())
            throw new InvalidOperationException("The board did not show a live contact after an engagement.");
        Km zone = scenario.Sectors[0].Layout.Objective;
        near.Position = zone;
        enemy.Position = new(zone.X + .25, zone.Y);
        if (battle.ContactFront().Any())
            throw new InvalidOperationException("A contact remained on the map after the pieces separated.");
        if (!battle.Present(near.Id, 0) || !battle.Attack(near.Id, enemy.Id) || battle.CanAttack(near.Id, enemy.Id))
            throw new InvalidOperationException("An out-of-range attack order fired immediately or was rejected.");
        battle.Stop(near.Id);
        foreach (var defender in battle.Enemies.Where(unit => unit.Sector == 0)) defender.Readiness = 0;
        battle.Advance(1);
        if (!battle.Complete(0))
            throw new InvalidOperationException("Physical occupation did not register automatically after clearance.");

        var approach = new FieldBattle(scenario);
        var attacker = approach.Group(0).First();
        var target = approach.Enemies.First(unit => unit.Sector == 0);
        attacker.Position = new(10, 100);
        target.Position = new(10, 100.2);
        int readiness = target.Readiness;
        if (!approach.Attack(attacker.Id, target.Id))
            throw new InvalidOperationException("An out-of-range attack order was rejected.");
        for (int tick = 0; tick < 300 && target.Readiness == readiness; tick++) approach.Advance(1);
        if (target.Readiness >= readiness)
            throw new InvalidOperationException("The unit did not pathfind into range and fire after an attack order.");
    }

    private static string VerifyFieldGeometry(OperationScenario scenario)
    {
        static void Require(bool enabled, string message)
        {
            if (!enabled) throw new InvalidOperationException(message);
        }

        var layout = scenario.Sectors[0].Layout;
        var ground = TownGround.For(layout);
        var footprints = TownLayouts.Drawables(layout).Buildings;
        var building = footprints[0];
        var (along, across) = layout.LocalMeters(building.Position);
        Km a = layout.At(along - building.WidthMeters / 2 - 5, across);
        Km b = layout.At(along + building.WidthMeters / 2 + 5, across);
        Require(Math.Abs(a.Distance(b) * 1000 - building.WidthMeters - 10) < 1e-6 &&
            ground.BuildingAt(building.Position) == building, "The roof footprint and map meter scale disagree.");
        Require(!ground.WalkableSegment(a, b), "Navigation missed a building between its endpoints.");
        var path = ground.Route(a, b);
        double length = 0;
        Km previous = a;
        foreach (Km next in path)
        {
            Require(ground.WalkableSegment(previous, next), "A planned leg entered the footprint of a building.");
            length += previous.Distance(next);
            previous = next;
        }
        Require(path.Count > 1 && length > a.Distance(b) && previous.Distance(b) < .000001,
            "The route did not arrive at the selected side of the building.");
        var battle = new FieldBattle(scenario);
        var walker = battle.Group(0).First();
        walker.Position = a;
        Require(battle.Move(walker.Id, b, false), "Could not request the audited route.");
        var estimate = battle.Estimate(walker);
        for (int elapsed = 0; elapsed < estimate.Seconds + 2 && walker.Route.Count > 0; elapsed++)
            battle.Advance(1);
        Require(walker.Position.Distance(b) < .000001 && Math.Abs(length - estimate.Km) < 1e-6,
            "Route estimate and movement disagreed at the building crossing.");

        double radius = FieldBattle.ContactReach;
        var overlapping = RangeEnvelope.Boundary([new(10, 10), new(10 + radius, 10)], radius);
        Require(Math.Abs(overlapping.Sum(arc => arc.End - arc.Start) - 8 * Math.PI / 3) < 1e-8,
            "Combined range included covered arcs or filled an uncovered area.");
        var separate = RangeEnvelope.Boundary([new(10, 10), new(10, 10), new(10 + 3 * radius, 10)], radius);
        Require(separate.Length == 2 && separate.All(arc => arc.End - arc.Start == Math.Tau),
            "Disconnected or coincident unit ranges were combined incorrectly.");

        var evacuated = new FieldUnit { Readiness = 3, Route = [b], Order = FieldOrder.Move };
        var fallen = new FieldUnit { Readiness = 2 };
        FieldBattle.ApplyContactLoss(evacuated, 1);
        Require(evacuated.Wounded && evacuated.Active && evacuated.Route.Count == 1, "Wounding canceled an active order.");
        FieldBattle.ApplyContactLoss(evacuated, 2);
        FieldBattle.ApplyContactLoss(fallen, 3);
        var stored = JsonSerializer.Deserialize<FieldUnit>(JsonSerializer.Serialize(evacuated, OperationScenarios.Json), OperationScenarios.Json)!;
        Require(stored.Loss == FieldLoss.Evacuated && !stored.Active && stored.Route.Count == 0 &&
            fallen.Loss == FieldLoss.Fallen && !fallen.Active, "The loss outcome or its saved state was incorrect.");
        double[] gaps = footprints.Select(ground.NearestWallGap).Order().ToArray();
        return $"{layout.Name}: {footprints.Length} roofs; median nearest wall gap {gaps[gaps.Length / 2]:F1} m; detour {length * 1000:F1} m vs straight {a.Distance(b) * 1000:F1} m.";
    }

    private static void VerifyOperations(IReadOnlyList<OperationScenario> scenarios)
    {
        static void Require(bool pass, string issue)
        {
            if (!pass) throw new InvalidOperationException(issue);
        }

        var local = MapDistance.Ruler(new(100, 100), 6, true, 155);
        Require(local.Kilometers == 20 && local.Pixels == 120, "Local bar and geometry disagree.");
        var wide = MapDistance.Ruler(MapDistance.Project(0, 60), 1, false, 155);
        Require(Math.Abs(wide.Pixels * MapDistance.HorizontalFactor(MapDistance.Project(0, 60), false) - wide.Kilometers) < 1e-9,
            "World scale was not adjusted to center latitude.");
        Require(MapDistance.Between(new(60, 75), new(85, 75)) == 25, "Local ruler was not metric.");
        Require(Math.Abs(MapDistance.Between(MapDistance.Project(0, 0), MapDistance.Project(0, 1)) - 111.195) < .03,
            "World ruler was not geographic.");
        var east = MapDistance.Project(179.95, 0);
        var west = MapDistance.Project(-179.95, 0);
        Require(Math.Abs(MapDistance.NearestCopy(west, east).X - east.X - .1 * MapDistance.KmPerLongitude) < 1e-6,
            "Longitude wrapping did not use the adjacent copy.");
        Require(MapDistance.Between(east, west) < 12, "Ruler took the long way across the world seam.");

        var townPlay = new Operations(scenarios[0]);
        var village = townPlay.Scenario.Sectors[0].Layout;
        Require(Math.Abs(village.At(-village.LengthMeters / 2.0, 0).Distance(village.At(village.LengthMeters / 2.0, 0)) * 1000
            - village.LengthMeters) < .01 && village.LengthMeters < 450, "The village is drawn at the wrong scale.");
        Require(townPlay.ExistingTown(0) is null && townPlay.DeployTown(0), "The town was active before deployment.");
        var detach = townPlay.ExistingTown(0)!;
        Require(detach.People.Count(person => !person.Opposing) >= 6, "The town did not expand into individual members.");
        var soldier = detach.People.First(person => !person.Opposing);
        Km original = soldier.Position;
        int squad = Campaign.Seats[soldier.Seat].Parent;
        var localGround = TownGround.For(village);
        Require(localGround.Contours.Length > 0 && localGround.InZone(village.Objective) && !localGround.InZone(original),
            "The local capture geometry does not match the terrain.");
        var hostile = detach.People.First(person => person.Opposing);
        Require(!townPlay.AttackTownUnit(0, squad, soldier.Seat) && townPlay.AttackTownUnit(0, squad, hostile.Seat),
            "Attack did not require an opposing entity.");
        Require(townPlay.MoveTownUnit(0, squad, village.At(-45, 85)), "A friendly squad did not accept a waypoint.");
        int nodes = soldier.Route.Count;
        Require(townPlay.MoveTownUnit(0, squad, village.Objective, true, true) && soldier.Route.Count > nodes &&
            soldier.Route.All(localGround.Walkable), "Appending a route did not preserve the terrain path.");
        Require(townPlay.AdvanceClose() && townPlay.State.Turn == 0 && townPlay.State.SecondsIntoTurn == 1 &&
            soldier.Position.Distance(original) is > 0 and <= .00381, "Close movement or shared clock is inconsistent.");
        int control = townPlay.State.Sectors[0].Control;
        Require(townPlay.TownOccupants(0).Friendly == 0 && townPlay.State.Sectors[0].Control == control, "Control grew from outside the area.");
        foreach (var opponent in detach.People.Where(person => person.Opposing)) opponent.Resolve = 0;
        for (int n = 0; n < 165 && townPlay.CanAdvance; n++) townPlay.AdvanceClose();
        Require(townPlay.TownOccupants(0).Friendly >= 2, "The squad did not reach the town objective.");
        Require(townPlay.State.Sectors[0].Control > control && soldier.Order == TownOrder.Guard && soldier.Route.Count == 0,
            "Occupying and guarding the contour did not affect the sector.");

        var contest = new TownSection();
        contest.People.AddRange(
        [
            new() { Seat = soldier.Seat, Position = village.Objective, Order = TownOrder.Guard },
            new() { Seat = -1, Position = village.At(70, 0), Order = TownOrder.Guard },
            new() { Seat = -2, Position = village.At(175, 60), Order = TownOrder.Guard }
        ]);
        for (int i = 0; i < 4; i++) TownCombat.Tick(contest, village, localGround);
        Require(contest.People[0].Resolve == 4 && contest.People[1].Resolve == 4 && contest.People[2].Route.Count > 0,
            "Guards did not respond simultaneously or the opponent did not contest the zone.");

        var liveTown = new Operations(scenarios[0]);
        Require(liveTown.DeployTown(0), "The close scenario could not start.");
        var forces = liveTown.ExistingTown(0)!;
        var squads = forces.People.Where(person => !person.Opposing)
            .Select(person => Campaign.Seats[person.Seat].Parent).Distinct().ToArray();
        var opposing = forces.People.Where(person => person.Opposing).Select(person => person.Seat).ToArray();
        for (int i = 0; i < squads.Length; i++)
            Require(liveTown.AttackTownUnit(0, squads[i], opposing[i % opposing.Length]), "The squad could not attack a contact.");
        for (int i = 0; i < 110 && liveTown.CanAdvance; i++) liveTown.AdvanceClose();
        foreach (int group in squads)
        {
            if (!liveTown.CanMoveTownUnit(0, group)) continue;
            Require(liveTown.MoveTownUnit(0, group, village.Objective, guard: true), "The squad could not deploy to the contested area.");
        }
        for (int tick = 0; tick < 220 && liveTown.CanAdvance; tick++) liveTown.AdvanceClose();
        Require(liveTown.Complete(0) && forces.People.Any(person => person.Opposing && person.Resolve < 4) &&
            forces.People.Any(person => !person.Opposing && person.Resolve < 5),
            $"A full encounter did not reach an outcome. Control {liveTown.State.Sectors[0].Control}, " +
            $"readiness [{string.Join(", ", forces.People.Select(person => person.Resolve))}].");
        var deployments = new Operations(scenarios[0]);
        deployments.TakeSeat(deployments.PreferredCommand(0));
        Require(deployments.DeployTown(0) && deployments.DeployTown(1), "The local formation could not deploy its squads.");
        var deployedSeats = deployments.State.Towns.SelectMany(section => section.People).Where(person => !person.Opposing)
            .Select(person => person.Seat).ToArray();
        Require(deployedSeats.Length == deployedSeats.Distinct().Count(), "A soldier was deployed in multiple towns.");

        var relay = new Operations(scenarios[0]);
        Require(relay.Issue(0, scenarios[0].Sectors[0].Objective), "Headquarters failed to dispatch.");
        var chain = new List<string> { "军" };
        while (relay.State.Sectors[0].Pending is { } pending)
        {
            int before = relay.State.Turn;
            relay.TakeSeat(pending.Recipient);
            Require(relay.State.Turn == before && relay.Advance() && relay.WaitingForSeat(0), "A command bypassed an occupied seat.");
            chain.Add(Campaign.Seats[relay.State.Seat].Grade);
            Require(relay.Forward(0), "A seat failed to relay or accept the command.");
        }
        Require(string.Join("", chain) == "军师旅营连排班员", "The dispatch skipped a command level.");
        for (int seat = 0; seat < Campaign.Seats.Length; seat++)
        {
            var fixedSeat = new Operations(scenarios[0]);
            fixedSeat.TakeSeat(seat);
            Require(fixedSeat.Issue(0, scenarios[0].Sectors[0].Objective), "A seat cannot issue any available task.");
            var assignment = fixedSeat.State.Sectors[0];
            Require(Campaign.IsWithin(seat, (assignment.Pending?.Executor ?? assignment.Executor)!.Value),
                "A seat tasked a unit outside its chain.");
            for (int count = 0; count < fixedSeat.Scenario.Turns && !fixedSeat.Finished; count++)
            {
                fixedSeat.Advance();
                for (int site = 0; site < fixedSeat.State.Sectors.Length; site++)
                {
                    if (fixedSeat.WaitingForSeat(site)) fixedSeat.Forward(site);
                    if (seat == 0) fixedSeat.Issue(site, fixedSeat.Scenario.Sectors[site].Objective);
                }
            }
            Require(fixedSeat.Won, "The battle cannot be played through from every fixed seat.");
        }

        foreach (var scenario in scenarios.Where(scenario => !scenario.Mass))
        {
            var game = new Operations(scenario);
            Require(!game.Advance(), "Paused setup should not progress without orders.");
            Require(game.Issue(0, scenario.Sectors[0].Objective) && !game.Issue(0, scenario.Sectors[0].Objective),
                "An order was unavailable or charged twice.");
            var next = JsonSerializer.Deserialize<OperationState>(JsonSerializer.Serialize(game.State, OperationScenarios.Json),
                OperationScenarios.Json)!;
            var restored = new Operations(scenario, next);
            while (!game.Finished)
            {
                for (int i = 0; i < scenario.Sectors.Length; i++)
                {
                    var order = scenario.Sectors[i].Objective;
                    Require(game.Issue(i, order) == restored.Issue(i, order), "Save changed whether an order was affordable.");
                }
                game.Advance();
                restored.Advance();
            }
            Require(game.Won && restored.Won && game.State.Turn == restored.State.Turn, "Canonical operation did not complete deterministically.");
            var wrong = new Operations(scenario);
            for (int i = 0; i < scenario.Sectors.Length; i++) wrong.Issue(i, OperationOrder.Attack);
            while (!wrong.Finished && wrong.HasOrders) wrong.Advance();
            Require(!wrong.Won, "Attack alone should not clear breakthrough and defense objectives.");
        }
    }

    private static void VerifyCampaigns()
    {
        static void Require(bool pass, string issue)
        {
            if (!pass) throw new InvalidOperationException(issue);
        }

        for (int scenario = 0; scenario < Campaign.Exercises.Length; scenario++)
        for (int seat = 0; seat < Campaign.Seats.Length; seat++)
        {
            var game = Campaign.Create(scenario);
            game.Seat = seat;
            if (seat == 0)
            {
                for (int i = 0; i < Campaign.Sites.Length; i++)
                {
                    game.Start(i, null);
                    if (scenario == 1 || i == 1) game.Supply(i);
                }
            }
            var before = JsonSerializer.Serialize(game);
            var projection = game.Forecast(30);
            Require(JsonSerializer.Serialize(game) == before && projection.Minute == 30, "Forecast modified live play.");
            while (!game.Finished)
            {
                game.Tick();
                for (int i = 0; i < Campaign.Sites.Length; i++)
                {
                    if (game.Inbox(i) is Dispatch order) game.Forward(order);
                    if (game.CanWork(i)) game.Work(i);
                }
                Require(game.Reports(seat).All(message => message.Due <= game.Minute), "Unsent report exposed.");
            }
            Require(game.Won, $"{scenario}/{seat} did not complete. At {game.Minute}, stages {string.Join(',', game.Stations.Select(x => x.Stage))}");
            if (Campaign.Seats[seat].Field)
                Require(game.Stations[Campaign.Seats[seat].Branch].Team == seat, "Occupied field seat never received a task.");
        }

        var original = Campaign.Create(1);
        original.Seat = 14;
        original.Tick();
        var saved = original.Copy();
        original.Tick();
        saved.Tick();
        Require(JsonSerializer.Serialize(original) == JsonSerializer.Serialize(saved), "Continued save diverged.");
        Require(Terrain.Elevation(new(95, 80)) > 0, "Elevation unavailable.");
        Require(Math.Abs(Terrain.Elevation(new(39.98, 79.98)) - Terrain.Elevation(new(40.02, 80.02))) < 40,
            "Elevation mismatch at a detailed tile seam.");

        var crossing = Campaign.Create(0);
        crossing.Seat = 13;
        var outside = new Km(-15, 78);
        crossing.MoveField(outside);
        for (int i = 0; i < 15 && crossing.FieldDestination(13).HasValue; i++) crossing.Tick();
        Require(crossing.FieldTeam(13).Position == outside, "Field unit did not reach coarse terrain.");
        Require(crossing.Reports(13).Any(report => report.Text.Contains("低精度区域") && report.Position == outside),
            "Coarse terrain movement was not reported.");
        var resumed = crossing.Copy();
        resumed.MoveField(new(12, 78));
        for (int i = 0; i < 5 && resumed.FieldDestination(13).HasValue; i++) resumed.Tick();
        Require(Terrain.Detailed(resumed.FieldTeam(13).Position), "Field unit did not return across the boundary after loading.");

        var route = Campaign.Create(0);
        route.Start(0, outside);
        route.Seat = 3;
        for (int i = 0; i < 20 && Terrain.Detailed(route.FieldTeam(12).Position); i++) route.Tick();
        Require(!Terrain.Detailed(route.FieldTeam(12).Position), "Delegated unit could not follow an exterior waypoint.");
    }
}
