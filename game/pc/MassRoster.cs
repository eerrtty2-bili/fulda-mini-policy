using System.Diagnostics;

namespace SilentCorridor;

// Lazy command hierarchy for a 100,000-per-side field. The tree is array-based
// so it can be walked one level at a time by the existing roster panel later.
internal sealed class MassRoster
{
    public const int Divisions = 10;
    public const int ArmiesPerSide = 2;
    public const byte ArmyGrade = 7;
    public const byte GroupGrade = 8;
    public const int BrigadesPerDivision = 5;
    public const int BattalionsPerBrigade = 4;
    public const int CompaniesPerBattalion = 5;
    public const int PlatoonsPerCompany = 2;
    public const int SquadsPerPlatoon = 5;
    public const int SoldiersPerSquad = 10;
    public const int SlotsPerPlatoon = SquadsPerPlatoon * SoldiersPerSquad;
    public const int SlotsPerCompany = PlatoonsPerCompany * SlotsPerPlatoon;
    public const int SoldiersPerSide = Divisions * BrigadesPerDivision * BattalionsPerBrigade *
        CompaniesPerBattalion * PlatoonsPerCompany * SquadsPerPlatoon * SoldiersPerSquad;

    public int Count { get; }
    public int[] Parent { get; }
    public int[] FirstChild { get; }
    public int[] NextSibling { get; }
    public byte[] Grade { get; }
    public byte[] Side { get; }
    public double[] Strength { get; }
    private readonly int[] entityStart;
    private readonly byte[] personnelPerEntity = new byte[2 * SoldiersPerSide];
    private readonly bool[] armor = new bool[2 * SoldiersPerSide];
    public int[] EntityId { get; }
    public int[] MapId { get; }
    public Dictionary<int, int> RosterByMapId { get; } = [];
    public Dictionary<int, int> RosterByEntity { get; } = [];
    public int[] TopDivisions { get; } = new int[Divisions * 2];
    public int SideCount => Count / 2;
    public int[] ArmyGroups { get; } = new int[2];

    public MassRoster()
    {
        int perSide = 1 + ArmiesPerSide + Divisions + Divisions * BrigadesPerDivision +
            Divisions * BrigadesPerDivision * BattalionsPerBrigade +
            Divisions * BrigadesPerDivision * BattalionsPerBrigade * CompaniesPerBattalion +
            Divisions * BrigadesPerDivision * BattalionsPerBrigade * CompaniesPerBattalion * PlatoonsPerCompany +
            Divisions * BrigadesPerDivision * BattalionsPerBrigade * CompaniesPerBattalion * PlatoonsPerCompany * SquadsPerPlatoon +
            SoldiersPerSide;
        Count = perSide * 2;
        Parent = new int[Count]; FirstChild = new int[Count]; NextSibling = new int[Count];
        Grade = new byte[Count]; Side = new byte[Count]; Strength = new double[Count];
        EntityId = new int[Count]; Array.Fill(EntityId, -1);
        MapId = new int[Count]; Array.Fill(MapId, -1);
        Array.Fill(Parent, -1); Array.Fill(FirstChild, -1); Array.Fill(NextSibling, -1);
        entityStart = new int[Count];
        int next = 0;
        int[] nextEntity = new int[2];
        for (byte side = 0; side < 2; side++)
        {
            int armyGroup = Add(ref next, side, GroupGrade, -1);
            ArmyGroups[side] = armyGroup;
            AddMapId(armyGroup, 21000 + side * 10);
            int army = -1;
            for (int division = 0; division < Divisions; division++)
            {
                if (division % (Divisions / ArmiesPerSide) == 0)
                {
                    army = Add(ref next, side, ArmyGrade, armyGroup);
                    AddMapId(army, 21001 + side * 10 + division / (Divisions / ArmiesPerSide));
                }
                int divisionId = Add(ref next, side, 0, army);
                var profile = CampaignCatalog.Instance.Formation((MassSide)side, division);
                TopDivisions[side * Divisions + division] = divisionId;
                MapId[divisionId] = 20000 + side * 100 + division;
                RosterByMapId[MapId[divisionId]] = divisionId;
                for (int brigade = 0; brigade < BrigadesPerDivision; brigade++)
                {
                    int brigadeId = Add(ref next, side, 1, divisionId);
                    MapId[brigadeId] = 10000 + side * 1000 + division * 10 + brigade;
                    RosterByMapId[MapId[brigadeId]] = brigadeId;
                    for (int battalion = 0; battalion < BattalionsPerBrigade; battalion++)
                    {
                        int battalionId = Add(ref next, side, 2, brigadeId);
                        int battalionIndex = division * 20 + brigade * 4 + battalion;
                        MapId[battalionId] = side == 0 ? battalionIndex + 1 : battalionIndex + 1001;
                        RosterByMapId[MapId[battalionId]] = battalionId;
                        for (int company = 0; company < CompaniesPerBattalion; company++)
                        {
                            int companyId = Add(ref next, side, 3, battalionId);
                            int globalCompany = battalionIndex * CompaniesPerBattalion + company;
                            MapId[companyId] = 30000 + side * 1000 + globalCompany;
                            RosterByMapId[MapId[companyId]] = companyId;
                            for (int platoon = 0; platoon < PlatoonsPerCompany; platoon++)
                            {
                                int platoonId = Add(ref next, side, 4, companyId);
                                int globalPlatoon = globalCompany * PlatoonsPerCompany + platoon;
                                MapId[platoonId] = 40000 + side * 10000 + globalPlatoon;
                                RosterByMapId[MapId[platoonId]] = platoonId;
                                for (int squad = 0; squad < SquadsPerPlatoon; squad++)
                                {
                                    int squadId = Add(ref next, side, 5, platoonId);
                                    int globalSquad = globalPlatoon * SquadsPerPlatoon + squad;
                                    MapId[squadId] = 60000 + side * 10000 + globalSquad;
                                    RosterByMapId[MapId[squadId]] = squadId;
                                    for (int soldier = 0; soldier < SoldiersPerSquad; soldier++)
                                    {
                                        int soldierId = Add(ref next, side, 6, squadId);
                                        int entity = side * SoldiersPerSide + nextEntity[side]++;
                                        var slot = CampaignSlot.For(profile.CompanyDuties[company], squad * SoldiersPerSquad + soldier);
                                        Strength[soldierId] = slot.Personnel;
                                        EntityId[soldierId] = entity;
                                        personnelPerEntity[entity] = (byte)slot.Personnel;
                                        armor[entity] = slot.Duty == PersonnelDuty.Armor;
                                        RosterByEntity[entity] = soldierId - slot.CrewOffset;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for (int id = Count - 1; id >= 0; id--)
        {
            if (Grade[id] == 6)
            {
                entityStart[id] = EntityId[id];
                continue;
            }
            double total = 0;
            int start = int.MaxValue;
            for (int child = FirstChild[id]; child >= 0; child = NextSibling[child])
            {
                total += Strength[child];
                start = Math.Min(start, entityStart[child]);
            }
            Strength[id] = total;
            entityStart[id] = start;
        }
    }

    private void AddMapId(int id, int map)
    {
        MapId[id] = map;
        RosterByMapId[map] = id;
    }

    private int Add(ref int next, byte side, byte grade, int parent)
    {
        int id = next++;
        Side[id] = side;
        Grade[id] = grade;
        Parent[id] = parent;
        if (parent >= 0)
        {
            NextSibling[id] = FirstChild[parent];
            FirstChild[parent] = id;
        }
        return id;
    }

    public IEnumerable<int> Children(int id)
    {
        for (int child = FirstChild[id]; child >= 0; child = NextSibling[child])
            if (Strength[child] > 0) yield return child;
    }

    public int Find(string text, int within = -1)
    {
        if (string.IsNullOrWhiteSpace(text)) return -1;
        bool individuals = text.Contains("士兵") || text.Contains("坦克");
        for (int id = 0; id < Count; id++)
        {
            if (Strength[id] == 0 || within >= 0 && !IsWithin(within, id) || !individuals && Grade[id] == 6) continue;
            if (ShortName(id).Contains(text, StringComparison.Ordinal) || Name(id).Contains(text, StringComparison.Ordinal))
                return id;
        }
        return -1;
    }

    public string ShortName(int id)
    {
        if (Grade[id] == GroupGrade) return Side[id] == 0 ? "北约集团军群" : "华约集团军群";
        if (Grade[id] == ArmyGrade) return $"第{(MapId[id] - 21001) % 10 + 1}军";
        if (Grade[id] == 6) return IsTank(id) ? $"坦克 {Ordinal(id)}" : $"士兵 {Ordinal(id)}";
        if (Grade[id] == 0)
        {
            for (int index = 0; index < TopDivisions.Length; index++)
                if (TopDivisions[index] == id) return $"第{index % Divisions + 1}师";
        }
        string grade = Grade[id] == 1 && Side[id] == (int)MassSide.WarsawPact ? "团" :
            Grade[id] == 5 && armor[entityStart[id]] ? "坦克组" : GradeName(Grade[id]);
        return $"第{Ordinal(id)}{grade}";
    }

    public IEnumerable<int> MapIds(int id)
    {
        if (MapId[id] >= 0) yield return MapId[id];
        for (int child = FirstChild[id]; child >= 0; child = NextSibling[child])
            foreach (int map in MapIds(child)) yield return map;
    }

    internal int BattalionId(int slot)
    {
        const int perSide = MassFieldSimulation.BattalionsPerSide;
        return RosterByMapId[1 + slot % perSide + slot / perSide * 1000];
    }

    internal bool IsTank(int id) => Grade[id] == 6 && Strength[id] > 1;

    internal int CommandNode(int id) => Grade[id] == 6 ? RosterByEntity[EntityId[id]] : id;

    public (int Start, int End) EntityRange(int id) =>
        (entityStart[id], entityStart[id] + (Grade[id] == 6 ? 1 : (int)Strength[id]));

    public IEnumerable<int> EntityIds(int id)
    {
        var (start, end) = EntityRange(id);
        for (int entity = start; entity < end; entity++)
            if (personnelPerEntity[entity] != 0) yield return entity;
    }

    public bool IsWithin(int ancestor, int id)
    {
        for (int current = id; current >= 0; current = Parent[current])
            if (current == ancestor) return true;
        return false;
    }

    public int Depth(int id)
    {
        int depth = 0;
        for (int current = Parent[id]; current >= 0; current = Parent[current]) depth++;
        return depth;
    }

    public string Name(int id)
    {
        int side = Side[id];
        if (Grade[id] == GroupGrade) return ShortName(id);
        var parts = new List<string>();
        for (int current = id; current >= 0 && Grade[current] != GroupGrade; current = Parent[current])
            parts.Add(ShortName(current));
        parts.Reverse();
        return $"{(side == 0 ? "北约" : "华约")}{string.Join("", parts)}";
    }

    private int Ordinal(int id)
    {
        int ordinal = 1;
        for (int current = NextSibling[id]; current >= 0; current = NextSibling[current])
            if (Grade[current] == Grade[id] && Strength[current] > 0 && (!IsTank(id) || IsTank(current))) ordinal++;
        // Siblings are linked newest-first; count the following ones and add one.
        return ordinal;
    }

    private static string GradeName(int grade) => grade switch
    {
        0 => "师", 1 => "旅", 2 => "营", 3 => "连", 4 => "排", 5 => "班", _ => ""
    };

    public static string Benchmark()
    {
        var watch = Stopwatch.StartNew();
        var roster = new MassRoster();
        watch.Stop();
        double nato = 0, warsaw = 0;
        for (int division = 0; division < Divisions; division++)
        {
            nato += roster.Strength[roster.TopDivisions[division]];
            warsaw += roster.Strength[roster.TopDivisions[Divisions + division]];
        }
        int pieces = 0, natoPieces = 0, warsawPieces = 0;
        for (int id = 0; id < roster.Count; id++)
        {
            if (roster.Grade[id] != 6 || roster.Strength[id] == 0) continue;
            pieces++;
            if (roster.Side[id] == 0) natoPieces++; else warsawPieces++;
        }
        int command = 0;
        for (int id = 0; id < roster.Count; id++)
        {
            if (roster.Grade[id] == 0) command += roster.Children(id).Count();
        }
        return $"nodes={roster.Count} perSide={roster.SideCount} soldiers/side={SoldiersPerSide} " +
            $"natoStrength={nato:0} warsawStrength={warsaw:0} " +
            $"buildMs={watch.Elapsed.TotalMilliseconds:0.0} topChildren={command} groundUnits={pieces} " +
            $"natoUnits={natoPieces} warsawUnits={warsawPieces}";
    }
}
