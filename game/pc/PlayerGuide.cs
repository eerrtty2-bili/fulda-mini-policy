namespace SilentCorridor;

internal enum GuideAction
{
    Dispatch,
    Supply,
    Run,
    Pause,
    Step,
    Duty,
    Request,
    Move,
    Return
}

internal sealed record GuideStep(string Title, string Detail, string Button, GuideAction? Action = null, int Site = -1);

internal static class PlayerGuide
{
    public static GuideStep Next(Campaign state, int selected, bool running, bool reviewing, bool forecast, bool plotting, bool fieldDraft)
    {
        if (reviewing)
            return forecast
                ? new("正在查看预演", "这个结果由脚本试算，当前演习时间没有推进。", "回到演习", GuideAction.Return)
                : new("正在查看历史记录", "这里显示当时的席位、位置和已经送达的报告。", "回到演习", GuideAction.Return);
        if (state.Finished)
            return state.Won
                ? new("演习完成", $"两座中继站都已恢复，耗时 {state.Minute} 分钟。拖动下方时间线可回看。", "")
                : new("演习结束", "时间已用尽。拖动下方时间线可查找延误，也可从顶部选择剧本重开。", "");
        if (plotting)
            return new("在地图上选择位置", "点一下地图即可标记。拖动仍可移动视野，按 Esc 可取消。", "");
        if (running)
            return new("时间正在推进", "空缺席位会处理日常任务。当前席位有待办时将自动暂停。", "暂停", GuideAction.Pause);

        if (state.Seat == 0)
        {
            int[] sites = [selected, 1 - selected];
            int pending = sites.FirstOrDefault(state.CanDispatch, -1);
            if (pending >= 0)
            {
                int step = sites.Count(state.CanDispatch) == 2 ? 1 : 2;
                string site = Campaign.Sites[pending].Name;
                return new($"第 {step} 步 · 向{site}派单",
                    step == 1 ? "先派一组去核验并修复中继站。命令会从军席逐级下达。"
                        : "上一份命令已发出。给另一座中继站派单，两组就能同时出发。",
                    $"向{site}派单", GuideAction.Dispatch, pending);
            }

            int requested = sites.FirstOrDefault(site => state.CanSupply(site) &&
                state.KnownStage(0, site) != 5 &&
                (state.LatestSupplyRequest(site) is int time && !state.SuppliedSince(site, time)), -1);
            if (requested >= 0)
                return new($"{Campaign.Sites[requested].Name}正在等备件", "现场的加急申请已送达。调拨后预计 15 分钟送达。",
                    "发出备件", GuideAction.Supply, requested);

            int contingency = sites.FirstOrDefault(site => state.CanSupply(site) &&
                (site == 1 || state.Definition.Fault == 2) && !state.HasContingency(site), -1);
            if (contingency >= 0)
            {
                string site = Campaign.Sites[contingency].Name;
                return new($"第 3 步 · 给{site}预拨备件", "执行组自带一件备件。多拨一件可以应对二次故障。也可以直接推进时间。",
                    $"给{site}拨备件", GuideAction.Supply, contingency);
            }

            return state.Minute == 0
                ? new("开始执行任务", "派单与备件已安排。时间推进后可在通信记录中查看各组的进度。", "开始自动推进", GuideAction.Run)
                : new("等待执行组报告", "命令和报告需要传递时间。可以继续推进，也可以切换席位查看现场。",
                    "继续自动推进", GuideAction.Run);
        }

        int inbox = new[] { selected, 1 - selected }.FirstOrDefault(site => state.Inbox(site) is not null, -1);
        if (inbox >= 0)
        {
            var order = state.Inbox(inbox)!;
            string site = Campaign.Sites[inbox].Name;
            if (Campaign.Seats[state.Seat].Field)
                return new($"收到{site}的恢复任务", "接单后，下一次推进时间时就会出发。到站后需要你核验。",
                    "接单出发", GuideAction.Duty, inbox);
            int recipient = state.NextRecipient(order);
            return new($"收到{site}的恢复任务", $"默认交给{Campaign.Seats[recipient].Name}。需要改派时，可展开手动操作选择下属。",
                $"转发给{Campaign.Seats[recipient].Name}", GuideAction.Duty, inbox);
        }

        if (!Campaign.Seats[state.Seat].Field)
            return new("等待上级任务", "推进时间直到任务到达。没有玩家的上级席位会按当前演习脚本派单。", "推进 5 分钟", GuideAction.Step);

        var team = state.FieldTeam(state.Seat);
        if (team.Site >= 0)
        {
            int site = team.Site;
            int stage = state.Stations[site].Stage;
            if (state.CanWork(site))
                return stage == 2
                    ? new("先核验故障", $"已到达{Campaign.Sites[site].Name}。检查设备，确认需要更换的部件。", "核验中继站", GuideAction.Duty, site)
                    : new("更换信号模块", "随身备件可用。安装完成后，继续推进时间检验联络。", "更换模块", GuideAction.Duty, site);
            if (stage == 3 && team.Stock == 0)
                return state.CanRequestField(site)
                    ? new("需要一件备件", "申请会发给军席。送达后才能继续维修。", "发出备件申请", GuideAction.Request, site)
                    : new("备件申请已发出", "推进时间以接收备件。军席可在通信记录中看到送达的申请。", "推进 5 分钟", GuideAction.Step);
            if (stage == 4)
                return new("检验联络稳定性", "继续推进时间。中继站达到连续在线要求后会自动上报。", "推进 5 分钟", GuideAction.Step);
        }

        if (fieldDraft)
            return new("位置已标记", "确认后，单位会在下次推进时间时按新指令行进。", "确认位置指令", GuideAction.Move);
        if (state.FieldDestination(state.Seat).HasValue)
            return new("组员正在行进", "每次推进会更新位置。途中可用地图上的「设经由点」修改路线。", "推进 5 分钟", GuideAction.Step);
        return new("当前没有待处理事项", "推进时间等待任务，或在地图上用「选移动位置」安排转移。", "推进 5 分钟", GuideAction.Step);
    }
}
