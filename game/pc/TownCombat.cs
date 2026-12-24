namespace SilentCorridor;

internal static class TownCombat
{
    private const int ReachCells = 6;
    private const int PulseInterval = 4;
    private const double Step = .0038;

    public static bool CommandMove(TownSection section, TownGround ground, int unit, Km target, bool append, bool guard)
    {
        var moves = new List<(TownPerson Person, List<Km> Route)>();
        var people = Under(section, unit).ToArray();
        for (int i = 0; i < people.Length; i++)
        {
            var member = people[i];
            double spacing = (i - (people.Length - 1) / 2.0) * .012;
            Km goal = target with { Y = target.Y + spacing };
            if (!ground.Covers(goal)) return false;
            var route = ground.Route(append ? member.Route.LastOrDefault(member.Position) : member.Position, goal);
            if (route.Count == 0) return false;
            moves.Add((member, route));
        }
        foreach (var (member, route) in moves)
        {
            if (!append) member.Route.Clear();
            member.Route.AddRange(route);
            member.Destination = member.Route[^1];
            member.Order = guard ? TownOrder.Guard : TownOrder.Move;
            member.Target = null;
        }
        return moves.Count > 0;
    }

    public static bool CommandAttack(TownSection section, int unit, int target)
    {
        if (!section.People.Any(person => person.Seat == target && person.Opposing && person.Resolve > 0)) return false;
        bool issued = false;
        foreach (var member in Under(section, unit))
        {
            member.Route.Clear();
            member.Destination = null;
            member.Order = TownOrder.Attack;
            member.Target = target;
            issued = true;
        }
        return issued;
    }

    private static IEnumerable<TownPerson> Under(TownSection section, int unit) => section.People
        .Where(person => !person.Opposing && person.Resolve > 0 && Campaign.IsWithin(unit, person.Seat));

    public static void Tick(TownSection section, TownLayout layout, TownGround ground)
    {
        section.Elapsed++;
        bool pulse = section.Elapsed % PulseInterval == 0;
        var contacts = pulse ? new List<TownPerson>() : null;
        foreach (var person in section.People)
        {
            if (person.Resolve <= 0) continue;
            Walk(person);
            if (!pulse) continue;
            if (person.Opposing) Opponent(section, person, layout, ground);
            if (person.Order == TownOrder.Attack)
            {
                var target = section.People.FirstOrDefault(other => other.Seat == person.Target && other.Resolve > 0
                    && other.Opposing != person.Opposing);
                if (target is null)
                {
                    person.Target = null;
                    person.Route.Clear();
                    person.Destination = null;
                    person.Order = person.Opposing ? TownOrder.Guard : TownOrder.Idle;
                }
                else if (InReach(person, target))
                {
                    person.Route.Clear();
                    person.Destination = null;
                    contacts!.Add(target);
                }
                else if (person.Route.Count == 0)
                    SetRoute(person, ground, target.Position);
            }
            else if (person.Order == TownOrder.Guard && person.Route.Count == 0)
            {
                var target = NearestContact(section, person);
                if (target is not null && InReach(person, target)) contacts!.Add(target);
            }
        }
        if (contacts is not null)
            foreach (var contact in contacts)
            {
                contact.Resolve = Math.Max(0, contact.Resolve - 1);
                if (contact.Resolve == 0)
                {
                    contact.Route.Clear();
                    contact.Destination = null;
                    contact.Target = null;
                    contact.Order = TownOrder.Idle;
                }
            }
    }

    private static void Walk(TownPerson person)
    {
        double remaining = Step;
        while (remaining > 0 && person.Route.Count > 0)
        {
            Km next = person.Route[0];
            double distance = person.Position.Distance(next);
            if (distance > remaining)
            {
                person.Position = person.Position.Approach(next, remaining / distance);
                return;
            }
            person.Position = next;
            remaining -= distance;
            person.Route.RemoveAt(0);
        }
        person.Destination = null;
        if (person.Order == TownOrder.Move) person.Order = TownOrder.Idle;
    }

    private static bool InReach(TownPerson first, TownPerson second) =>
        first.Position.Distance(second.Position) <= ReachCells * TownGround.CellKm;

    private static TownPerson? NearestContact(TownSection section, TownPerson person) => section.People
        .Where(candidate => candidate.Opposing != person.Opposing && candidate.Resolve > 0)
        .MinBy(candidate => candidate.Position.Distance(person.Position));

    private static void Opponent(TownSection section, TownPerson person, TownLayout town, TownGround ground)
    {
        if (person.Resolve <= 1)
        {
            if (person.Order != TownOrder.Move && person.Route.Count == 0)
            {
                person.Order = TownOrder.Move;
                SetRoute(person, ground, town.At(214, (person.Seat + 2) * 33));
            }
            return;
        }
        var nearest = NearestContact(section, person);
        if (nearest is null) return;
        if (InReach(person, nearest))
        {
            person.Route.Clear();
            person.Destination = null;
            person.Order = TownOrder.Guard;
        }
        else if (person.Route.Count == 0 && !ground.InZone(person.Position) &&
            section.People.Any(other => !other.Opposing && other.Resolve > 0 && ground.InZone(other.Position)))
        {
            person.Order = TownOrder.Guard;
            SetRoute(person, ground, town.Objective with { Y = town.Objective.Y + (person.Seat + 2) * .022 });
        }
    }

    private static void SetRoute(TownPerson person, TownGround ground, Km end)
    {
        person.Route = ground.Route(person.Position, end);
        person.Destination = person.Route.Count == 0 ? null : person.Route[^1];
    }
}
