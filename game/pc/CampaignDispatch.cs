using System.IO;
using System.Text.Json;

namespace SilentCorridor;

internal enum DispatchKind { Move, Extend, Hold, Stop, Rally, Scout, CancelScout, Target, Survey, TrimPath, ClearPath }

internal sealed record CampaignOrder(int Number, int Author, int Recipient, int At, int Due, DispatchKind Kind,
    Km Point, int Target = -1, bool Waiting = false)
{
    public string Caption => Kind switch
    {
        DispatchKind.TrimPath => "删除末点", DispatchKind.ClearPath => "清空路线",
        DispatchKind.Move => "移动", DispatchKind.Extend => "追加航点", DispatchKind.Hold => "就地守备",
        DispatchKind.Stop => "停止", DispatchKind.Rally => "集结", DispatchKind.Scout => "设为侦察",
        DispatchKind.CancelScout => "取消侦察", DispatchKind.Survey => "沿航点侦察", _ => "指定目标"
    };
}

internal sealed record SeatMessage(int Second, int Seat, string Text);
internal sealed record SeatFrame(int Second, int Seat, Km? Position, int Count, string[] Areas, MassContact[] Contacts);
internal sealed record Bulletin(int Slot, int Source, MassContact Contact);

// Only active envelopes and recent reports carry state. Empty seats cost no per-tick work.
internal sealed class CampaignDispatch(MassRoster roster, MassFieldSimulation battle)
{
    internal const int Hop = 2;
    internal int Seat { get; set; }
    internal bool Enabled { get; set; } = true;
    private int serial;
    private readonly List<SeatFrame> frames = [];
    internal IEnumerable<SeatFrame> History => frames.Where(f => f.Seat == Seat);

    internal void Capture(MassFormationLocations positions)
    {
        if (frames.LastOrDefault() is { } current && current.Second == Now && current.Seat == Seat) return;
        var location = positions.Find(Seat);
        var contacts = new List<MassContact>();
        int start = (1 - (int)battle.PlayerSide) * MassFieldSimulation.BattalionsPerSide;
        for (int i = start; i < start + MassFieldSimulation.BattalionsPerSide; i++)
            if (Known(i, out _) is { } known) contacts.Add(known);
        frames.Add(new(Now, Seat, location.Count > 0 ? location.Position : null, location.Count,
            battle.Objectives.Select(o => o.Contested ? "争夺" : o.Control is null ? "空置" :
                $"{(o.Control == battle.PlayerSide ? "我方" : "对方")} {o.HeldSeconds} 秒").ToArray(), contacts.ToArray()));
        if (frames.Count > 120) frames.RemoveAt(0);
    }

    internal string RequestAssignment(int objective)
    {
        int parent = roster.Parent[Seat];
        if (battle.FreePlay || !Enabled || parent < 0 || objective < 0 || objective >= battle.Objectives.Length)
            return "请从下级席位开启逐级指挥";
        if (queue.Count >= MaxPending || queue.Any(d => d.Recipient == Seat))
            return "本席已有来令或队列已满";
        var area = battle.Objectives[objective];
        // An outbound request and a return trip each take one hop.
        var request = new CampaignOrder(++serial, parent, Seat, Seat, Now + 2 * Hop, DispatchKind.Move, area.Position);
        queue.Add(request);
        string text = $"#{serial} 已向{roster.ShortName(parent)}申请{area.Name}任务 · 等待 {2 * Hop} 秒";
        Record(Seat, text);
        replies.Add(new(Now + Hop, parent, $"#{serial} 应{roster.ShortName(Seat)}请求派发{area.Name}任务"));
        return text;
    }
    private readonly List<CampaignOrder> queue = [];
    private readonly List<SeatMessage> replies = [];
    private readonly List<SeatMessage> journal = [];
    private readonly Dictionary<int, int> delegates = [];
    private readonly Dictionary<int, List<Bulletin>> news = [];
    internal IReadOnlyList<CampaignOrder> Pending => queue;
    internal IEnumerable<SeatMessage> Log => journal.Where(m => m.Seat == Seat);
    internal CampaignOrder? Inbox => queue.FirstOrDefault(d => d.At == Seat && d.Waiting);
    internal int Preferred => delegates.GetValueOrDefault(Seat, -1);
    internal int Revision { get; private set; }
    private int Now => battle.Ticks;
    internal void Forget() => delegates.Remove(Seat);
    internal (int Start, int End) Occupied => Enabled && Seat >= 0 && roster.Parent[Seat] >= 0
        ? roster.EntityRange(Seat) : (0, 0);

    internal string Send(int recipient, DispatchKind kind, Km point = default, int target = -1) =>
        SendMany([recipient], kind, point, target);

    // A box command has one number and a separate route through the tree for each recipient.
    // Validate the whole batch before replacing any older route.
    private const int MaxPending = 24000;
    internal string SendMany(int[] recipients, DispatchKind kind, Km point = default, int target = -1)
    {
        if (recipients.Length == 0 || recipients.Any(id => !ValidSeat(id) || !roster.IsWithin(Seat, id)))
            return "受令单位不在本席范围内";
        if (kind is DispatchKind.Move or DispatchKind.Extend or DispatchKind.Survey && !WorldLand.Contains(point))
            return "航点未下达 · 陆军不可进入海域";
        if (kind == DispatchKind.Target && !ValidTarget(target)) return "目标无效";
        if (kind == DispatchKind.TrimPath)
        {
            // Pop one queued pin per recipient without recalling other members of the batch.
            var roots = recipients.ToHashSet();
            var remaining = recipients.ToHashSet();
            var removed = new HashSet<CampaignOrder>();
            var trimmed = new HashSet<int>();
            for (int i = queue.Count - 1; i >= 0; i--)
            {
                var item = queue[i];
                if (item.Author != Seat || !CanDelegate(item) || !trimmed.Add(item.Recipient)) continue;
                int root = item.Recipient;
                while (root >= 0 && !roots.Contains(root)) root = roster.Parent[root];
                if (root < 0) continue;
                remaining.Remove(root);
                removed.Add(item);
            }
            if (removed.Count > 0)
            {
                if (Enabled && queue.Count - removed.Count + remaining.Count > MaxPending) return "传令队列已满，本次未更改";
                queue.RemoveAll(removed.Contains);
                Record(Seat, $"已撤掉 {removed.Count} 份待传末点");
                if (remaining.Count == 0) return "已删除待传末点";
                recipients = recipients.Where(remaining.Contains).ToArray();
            }
        }
        bool direct = !Enabled || recipients.Length == 1 && recipients[0] == Seat;
        bool replaces = kind is DispatchKind.Stop or DispatchKind.Hold or DispatchKind.Move or DispatchKind.Survey or DispatchKind.Rally;
        var addressed = recipients.ToHashSet();
        bool InSelection(int node)
        {
            for (; node >= 0; node = roster.Parent[node]) if (addressed.Contains(node)) return true;
            return false;
        }
        bool Replaced(CampaignOrder d) => kind == DispatchKind.ClearPath
            ? d.Author == Seat && (CanDelegate(d) || d.Kind is DispatchKind.TrimPath or DispatchKind.ClearPath or DispatchKind.Rally) && InSelection(d.Recipient)
            : replaces && addressed.Contains(d.Recipient) &&
            d.Kind is not (DispatchKind.Scout or DispatchKind.CancelScout);
        if (!direct && queue.Count - queue.Count(Replaced) + recipients.Length > MaxPending)
            return "传令队列已满，本次未下达";
        if (replaces || kind == DispatchKind.ClearPath)
        {
            foreach (var old in queue.Where(Replaced).DistinctBy(d => d.Number))
                Record(old.Author, $"#{old.Number} 相关单位改用新指令");
            queue.RemoveAll(Replaced);
        }
        ++serial;
        var order = new CampaignOrder(serial, Seat, recipients[0], Seat, Now, kind, point, target);
        if (direct)
        {
            if (recipients.Length == 1) Execute(order with { At = recipients[0] });
            else ExecuteBatch(order, recipients);
            return $"{order.Caption} · 已下达给 {recipients.Length:N0} 个单位";
        }
        foreach (int id in recipients)
            queue.Add(Forward(order with { Recipient = id }));
        string name = recipients.Length == 1 ? roster.ShortName(recipients[0]) : $"{recipients.Length:N0} 个单位";
        string text = $"#{serial} {order.Caption} → {name} · 最快 {Hop * (recipients.Min(roster.Depth) - roster.Depth(Seat))} 秒";
        Record(Seat, text);
        return text;
    }

    private CampaignOrder Forward(CampaignOrder d)
    {
        int next = d.Recipient;
        while (roster.Parent[next] != d.At) next = roster.Parent[next];
        return d with { At = next, Due = Now + Hop, Waiting = false };
    }

    internal void Step()
    {
        // Compact in place. A large selection must not shift the rest of the list per recipient.
        int kept = 0;
        List<CampaignOrder>? ready = null;
        for (int i = 0; i < queue.Count; i++)
        {
            var d = queue[i];
            if (d.Due > Now || d.Waiting && d.At == Seat)
            {
                queue[kept++] = d;
                continue;
            }
            if (!d.Waiting && (i == 0 || queue[i-1].Number != d.Number || queue[i-1].At != d.At))
                Record(d.At, $"#{d.Number} 收到{d.Caption} · 来自{roster.ShortName(d.Author)}");
            if (d.At == Seat)
            {
                queue[kept++] = d with { Waiting = true };
                continue;
            }
            if (d.At == d.Recipient && CanDelegate(d) && delegates.TryGetValue(d.At, out int child) &&
                roster.EntityIds(child).Any(id => battle.Units[id].Strength > 0))
            {
                Record(d.At, $"#{d.Number} 沿用委派 → {roster.ShortName(child)}");
                d = d with { Recipient = child };
            }
            if (d.At == d.Recipient) (ready ??= []).Add(d);
            else queue[kept++] = Forward(d);
        }
        queue.RemoveRange(kept, queue.Count - kept);
        if (ready is not null)
        {
            foreach (var batch in ready.GroupBy(d => d.Number))
            {
                var order = batch.First();
                if (batch.Count() == 1) Execute(order);
                else ExecuteBatch(order, batch.Select(d => d.Recipient).ToArray());
            }
        }
        foreach (var reply in replies)
            if (reply.Second <= Now) Record(reply.Seat, reply.Text);
        replies.RemoveAll(m => m.Second <= Now);
    }

    internal static bool CanDelegate(CampaignOrder d) =>
        d.Kind is DispatchKind.Move or DispatchKind.Extend or DispatchKind.Survey;

    internal void Accept(int delegateTo = -1)
    {
        if (Inbox is not { } d) return;
        if (delegateTo == -1 && d.Recipient != Seat)
        {
            int count = 0;
            for (int i = 0; i < queue.Count; i++)
            {
                var item = queue[i];
                if (item.Number != d.Number || !item.Waiting || item.At != Seat || item.Recipient == Seat) continue;
                queue[i] = Forward(item);
                count++;
            }
            Record(Seat, $"#{d.Number} 已向下转发 {count:N0} 份指令");
            return;
        }
        int index = queue.IndexOf(d);
        if (delegateTo != -1)
        {
            if (!ValidSeat(delegateTo) || !CanDelegate(d) || d.Recipient != Seat || delegateTo == Seat ||
                !roster.IsWithin(Seat, delegateTo)) return;
            delegates[Seat] = delegateTo;
            d = d with { Recipient = delegateTo };
        }
        if (d.Recipient == Seat)
        {
            if (CanDelegate(d)) Forget();
            queue.RemoveAt(index);
            Execute(d);
        }
        else
        {
            var next = Forward(d);
            queue[index] = next;
            Record(Seat, $"#{d.Number} 已转交{roster.ShortName(next.At)}");
        }
    }

    internal void Cancel(CampaignOrder d, string reason)
    {
        if (queue.RemoveAll(item => item.Number == d.Number && item.At == d.At && item.Waiting == d.Waiting) == 0) return;
        Record(d.Author, $"#{d.Number} {reason}");
        if (d.Waiting) Record(d.At, $"#{d.Number} {reason}");
    }

    internal void Recall(int number)
    {
        int count = queue.RemoveAll(d => d.Number == number && d.Author == Seat);
        if (count > 0) Record(Seat, $"#{number} 已撤回 {count:N0} 份未执行指令");
    }

    private void ExecuteBatch(CampaignOrder order, int[] recipients)
    {
        var ids = recipients.SelectMany(roster.EntityIds).ToArray();
        if (ids.Any(i => battle.Units[i].Strength > 0)) Apply(order, ids);
        var counts = new Dictionary<int, (int Total, int Hops)>();
        foreach (int recipient in recipients)
        {
            int hops = 0;
            for (int id = roster.Parent[recipient]; id >= 0; id = roster.Parent[id])
            {
                var old = counts.GetValueOrDefault(id);
                counts[id] = (old.Total + 1, Math.Max(old.Hops, ++hops));
                if (id == order.Author) break;
            }
        }
        foreach (var (id, summary) in counts)
        {
            string text = $"#{order.Number} 回执 · {summary.Total:N0} 个单位收到{order.Caption}指令";
            if (Enabled) replies.Add(new(Now + summary.Hops * Hop, id, text));
            else Record(id, text);
        }
    }

    private void Apply(CampaignOrder d, IEnumerable<int> ids)
    {
        switch (d.Kind)
        {
            case DispatchKind.Survey:
                battle.SetScouting(ids, true);
                goto case DispatchKind.Move;
            case DispatchKind.Move:
            case DispatchKind.Extend:
                battle.SetEntitiesDestination(ids, d.Point, d.Kind == DispatchKind.Extend);
                break;
            case DispatchKind.ClearPath:
            case DispatchKind.TrimPath:
                battle.EditPath(ids, d.Kind == DispatchKind.TrimPath);
                break;
            case DispatchKind.Rally: battle.RallyEntities(ids, d.Point); break;
            case DispatchKind.Stop:
            case DispatchKind.Hold: battle.HoldEntities(ids, d.Kind == DispatchKind.Hold); break;
            case DispatchKind.Target: battle.TargetEntities(ids, roster.EntityIds(d.Target)); break;
            default: battle.SetScouting(ids, d.Kind == DispatchKind.Scout); break;
        }
    }

    private void Execute(CampaignOrder d)
    {
        var ids = roster.EntityIds(d.Recipient);
        bool active = ids.Any(i => battle.Units[i].Strength > 0);
        if (active) Apply(d, ids);
        string result = active ? $"已接令 · {d.Caption}" : "无人可执行";
        Record(d.Recipient, $"#{d.Number} {result}");
        if (d.Author == d.Recipient) return;
        int due = Now;
        for (int id = roster.Parent[d.Recipient]; id >= 0; id = roster.Parent[id])
        {
            due += Enabled ? Hop : 0;
            string text = $"#{d.Number} 回执 · {roster.ShortName(d.Recipient)}{result}";
            if (due == Now) Record(id, text);
            else replies.Add(new(due, id, text));
            if (id == d.Author) break;
        }
    }

    internal void Record(int seat, string text)
    {
        journal.Add(new(Now, seat, text));
        if (journal.Count > 512) journal.RemoveAt(0);
        Revision++;
    }

    internal void Publish(int slot, int source, MassContact contact)
    {
        if (source / MassFieldSimulation.BattalionsPerSide != (int)battle.PlayerSide) return;
        if (!news.TryGetValue(slot, out var items)) news[slot] = items = [];
        // Multiple local senders can share the same report without losing their own copies.
        for (int i = items.Count - 1; i >= 0 && items[i].Contact.Second == contact.Second; i--)
            if (items[i].Source == source)
            {
                if (contact.Engaged && !items[i].Contact.Engaged) items[i] = new(slot, source, contact);
                return;
            }
        items.Add(new(slot, source, contact));
        if (items.Count > 128) items.RemoveAt(0);
    }

    internal MassContact? Known(int slot, out bool live)
    {
        if (!Enabled)
        {
            live = battle.ObservedNow(slot);
            return battle.ReportFor(slot);
        }
        live = false;
        if (!news.TryGetValue(slot, out var items)) return null;
        MassContact? received = null;
        for (int i = items.Count - 1; i >= 0; i--)
        {
            var item = items[i];
            int age = Now - item.Contact.Second;
            if (age > 180 || received is { } best && best.Second > item.Contact.Second) break;
            int source = roster.BattalionId(item.Source);
            bool local = roster.IsWithin(source, Seat);
            int distance = local ? 0 : Hops(source, Seat);
            if (age < distance * Hop) continue;
            live = local && age < MassFieldSimulation.CurrentReportSeconds;
            if (live) return item.Contact;
            if (received is null || item.Contact.Engaged) received = item.Contact;
        }
        return received;
    }

    private int Hops(int from, int to)
    {
        int common = from;
        while (!roster.IsWithin(common, to)) common = roster.Parent[common];
        return roster.Depth(from) + roster.Depth(to) - 2 * roster.Depth(common);
    }

    private bool ValidSeat(int id) => id >= 0 && id < roster.Count && roster.Strength[id] > 0 &&
        roster.Side[id] == (int)battle.PlayerSide;
    private bool ValidTarget(int id) => id >= 0 && id < roster.Count && roster.Strength[id] > 0 &&
        roster.Side[id] != (int)battle.PlayerSide;

    private sealed record Snapshot(bool Enabled, int Serial, CampaignOrder[] Orders, SeatMessage[] Replies,
        SeatMessage[] Journal, Dictionary<int, int> Preferences, Bulletin[] News, SeatFrame[] Frames, int[]? Group = null);

    internal int[]? LoadedGroup { get; private set; }
    internal void Save(BinaryWriter writer, int[]? group = null)
    {
        byte[] bytes = JsonSerializer.SerializeToUtf8Bytes(new Snapshot(Enabled, serial, [..queue], [..replies],
            [..journal], delegates, news.Values.SelectMany(list => list).ToArray(), [..frames], group));
        writer.Write(bytes.Length);
        writer.Write(bytes);
    }

    internal void Load(BinaryReader reader)
    {
        int length = reader.ReadInt32();
        if (length is < 1 or > 16_777_216) throw new InvalidDataException("通信记录长度无效");
        var bytes = reader.ReadBytes(length);
        if (bytes.Length != length) throw new EndOfStreamException();
        var state = JsonSerializer.Deserialize<Snapshot>(bytes);
        if (state is null || state.Serial < 0 || state.Orders is not { Length: <= MaxPending } ||
            state.Preferences is null || state.Journal is not { Length: <= 512 } || state.Replies is null || state.News is null ||
            state.Orders.Any(d => d is null || !ValidSeat(d.Author) || !ValidSeat(d.At) || !ValidSeat(d.Recipient) ||
                !roster.IsWithin(d.Author, d.At) || !roster.IsWithin(d.At, d.Recipient) || !Enum.IsDefined(d.Kind) ||
                d.Due < 0 || d.Due > Now + 2 * Hop || d.Number < 1 || d.Number > state.Serial ||
                !double.IsFinite(d.Point.X) || !double.IsFinite(d.Point.Y) ||
                CanDelegate(d) && !WorldLand.Contains(d.Point) || d.Kind == DispatchKind.Target && !ValidTarget(d.Target)) ||
            state.Preferences.Any(p => !ValidSeat(p.Key) || !ValidSeat(p.Value) || p.Key == p.Value || !roster.IsWithin(p.Key, p.Value)) ||
            state.Journal.Concat(state.Replies).Any(m => m is null || !ValidSeat(m.Seat) || m.Text is null || m.Second < 0) ||
            state.Frames is not { Length: <= 120 } || state.Frames.Any(f => f is null || !ValidSeat(f.Seat) ||
                f.Second < 0 || f.Second > Now || f.Areas is null || f.Areas.Length != battle.Objectives.Length ||
                f.Contacts is null || f.Contacts.Length > MassFieldSimulation.BattalionsPerSide ||
                f.Position is { } pos && (!double.IsFinite(pos.X) || !double.IsFinite(pos.Y)) ||
                f.Contacts.Any(c => !double.IsFinite(c.Position.X) || !double.IsFinite(c.Position.Y))) ||
            state.News.Any(b => b is null || b.Source < 0 || b.Slot < 0 || b.Source >= battle.Battalions.Count ||
                b.Slot >= battle.Battalions.Count || b.Source / MassFieldSimulation.BattalionsPerSide != (int)battle.PlayerSide ||
                b.Slot / MassFieldSimulation.BattalionsPerSide == (int)battle.PlayerSide ||
                b.Contact.Second < 0 || b.Contact.Second > Now || !WorldLand.Contains(b.Contact.Position)))
            throw new InvalidDataException("通信记录无效");
        if (state.Group is { } group && Seat >= 0)
        {
            if (group.Length > MassRoster.SoldiersPerSide || group.Any(id => !ValidSeat(id) || !roster.IsWithin(Seat, id)))
                throw new InvalidDataException("选区超出席位范围");
            LoadedGroup = group;
        }
        Enabled = state.Enabled;
        serial = state.Serial;
        frames.AddRange(state.Frames);
        queue.AddRange(state.Orders);
        replies.AddRange(state.Replies);
        journal.AddRange(state.Journal);
        foreach (var (key, value) in state.Preferences) delegates.Add(key, value);
        news.Clear();
        foreach (var entry in state.News) Publish(entry.Slot, entry.Source, entry.Contact);
        Revision++;
    }
}
