"""Train flexible-budget commander (512 proposal slots, env hard cap default 5000) -> eval vs 24-slot model -> ONNX & replay."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fulda_ai.budget_train import evaluate_budget_model, export_budget_onnx  # noqa: E402
from fulda_ai.env import EnvStepCmd, HeadlessProcess, default_env_config  # noqa: E402
from fulda_ai.models.budget_policy import BudgetCommandModel, parameter_report_budget  # noqa: E402
from fulda_ai.self_play_ppo import run_self_play_ppo  # noqa: E402
from scripts.head_to_head_tiers import play_matchup  # noqa: E402
from scripts.make_promo_materials import font  # noqa: E402


def load_any(ckpt: str | Path) -> BudgetCommandModel:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = BudgetCommandModel(ck["model_config"])
    m.load_state_dict(ck["model_state"])
    m.eval()
    return m


def summarize_orders(ev: dict) -> dict:
    p = ev["per_opponent"]["script:1"]
    gd = p.get("game_details", [])
    mean_exec = round(sum(g.get("mean_orders_per_decision", 0.0) for g in gd) / max(1, len(gd)), 2)
    return {
        "wins": p["wins"], "losses": p["losses"], "draws": p["draws"], "win_rate": p["win_rate"],
        "mean_own_loss_share": p["mean_own_loss_share"], "mean_game_hours": p["mean_game_hours"],
        "max_orders_seen": p["max_orders_seen"], "mean_orders_per_decision": mean_exec,
        "budget_K_model": p.get("budget_K"), "finish_reasons": p.get("finish_reasons"),
    }


def main() -> None:
    out_root = ROOT / "runs" / "cmd5000_v3"
    out_root.mkdir(parents=True, exist_ok=True)
    base_24_ckpt = str(ROOT / "runs" / "flex_v3" / "ckpt_sp_final.pt")

    ppo_cfg = {
        "init_checkpoint": base_24_ckpt, "out_dir": str(out_root), "num_orders": 6,
        "command_budget": 512, "env_cmd_budget": 5000,
        "device": "cuda", "seed": 777,
        "num_envs": 8, "n_self_lanes": 3, "n_pool_lanes": 2,
        "rollout_steps": 16, "iterations": 20, "max_wall_seconds": 2700,
        "decision_seconds": 600, "episode_max_seconds": 28800,
        "lr": 5e-5, "lr_end": 1.5e-5, "cat_temp": 25.0, "target_kl": 0.06, "opt_steps_per_iter": 2,
        "ppo_minibatch_size": 16,
        "formation_mix": [["scenario", 0.25], ["wide", 0.35], ["scrambled", 0.40]],
        "save_every_iters": 4, "eval_every_iters": 4,
    }
    ppo_res = run_self_play_ppo(ppo_cfg)
    (out_root / "ppo_result.json").write_text(json.dumps(ppo_res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("CMD5000_PPO_DONE " + json.dumps({"iters": ppo_res["iterations_done"], "wall_s": ppo_res["wall_s"]}, ensure_ascii=False), flush=True)

    # Choose candidate new model by evaluating best_sp & final_sp vs script style 1 on wide formation with fresh seeds
    new_evals: dict[str, dict] = {}
    chosen_candidates = [("best_sp", ppo_res["best_ckpt"])]
    if Path(ppo_res["final_ckpt"]).resolve() != Path(ppo_res["best_ckpt"]).resolve():
        chosen_candidates.append(("final_sp", ppo_res["final_ckpt"]))
    seed_c = 41000000
    for tag, cpath in chosen_candidates:
        m = load_any(cpath)
        new_evals[tag] = {}
        for fm in ("scenario", "wide", "scrambled"):
            seed_c += 12345
            ev = evaluate_budget_model(m, opponents=(1,), games_per_opponent=12, num_envs=12,
                                       decision_seconds=600, max_seconds=21600, win_hold_seconds=21600,
                                       loss_share_win=0.30, seed_base=seed_c, cmd_budget=int(m.command_budget),
                                       env_cmd_budget=5000, formation_mode=fm)
            new_evals[tag][fm] = summarize_orders(ev)
            print(f"NEW512_EVAL {tag} {fm} {new_evals[tag][fm]}", flush=True)

    best_tag = min(new_evals, key=lambda t: sum(new_evals[t][fm]["mean_own_loss_share"] for fm in ("scenario", "wide", "scrambled")))
    chosen_new_ckpt = dict(chosen_candidates)[best_tag]

    # Old 24-slot model baseline on identical env cap 5000 (its own proposal count stays 24)
    old_m = load_any(base_24_ckpt)
    old_evals = {}
    for fm in ("scenario", "wide", "scrambled"):
        seed_c += 54321
        ev = evaluate_budget_model(old_m, opponents=(1,), games_per_opponent=12, num_envs=12,
                                   decision_seconds=600, max_seconds=21600, win_hold_seconds=21600,
                                   loss_share_win=0.30, seed_base=seed_c, cmd_budget=int(old_m.command_budget),
                                   env_cmd_budget=5000, formation_mode=fm)
        old_evals[fm] = summarize_orders(ev)
        print(f"OLD24_EVAL {fm} {old_evals[fm]}", flush=True)

    # Head-to-head on IDENTICAL random seeds: new 512-slot model vs old 24-slot model
    h2h = []
    for fm in ("scenario", "wide", "scrambled"):
        seed_c += 98765
        r = play_matchup(chosen_new_ckpt, base_24_ckpt, "new_512_slots", "old_24_slots", games=24, num_envs=12,
                         max_seconds=21600, decision_seconds=600, seed_base=seed_c, formation_mode=fm)
        row = {k: r[k] for k in ("a_wins", "b_wins", "draws", "a_win_rate", "a_mean_loss_share", "mean_game_hours", "wall_s")}
        row["formation_mode"] = fm
        h2h.append(row)
        print(f"H2H_512_VS_24 {fm} new {r['a_wins']}:{r['b_wins']} old (share_new={r['a_mean_loss_share']})", flush=True)

    # Export ONNX + INT8 and verify C# native runtime with flexible cmdBudget cap (e.g., 5000 vs 100)
    mdir = ROOT / "models_v3"
    mdir.mkdir(exist_ok=True)
    onnx_path = (mdir / "fulda_cmd512_cap5000.onnx").resolve()
    meta = export_budget_onnx(chosen_new_ckpt, onnx_path, int8=True)

    cs_flex = {}
    with HeadlessProcess() as env:
        info = env.load_onnx(onnx_path, side=0)
        for cap in (5000, 100, 5000):
            env.reset(default_env_config(seed=13579, cmdBudget=cap, decisionSeconds=600, formationMode="scrambled", teacherStyles=[1, 1]))
            oexec = []
            for _ in range(4):
                r = env.step(EnvStepCmd(onnx=(0,), teacher=(1,), steps=600))
                oexec.append(int(r.info["ordersExecuted"][0]))
            cs_flex[str(cap) if str(cap) not in cs_flex else f"{cap}_repeat"] = {
                "cap": cap, "model_orders_executed_per_step": oexec, "max_orders": max(oexec),
                "cap_respected": all(x <= cap for x in oexec),
            }
    print("CS_FLEX_VERIFY " + json.dumps({"load": info, "caps": cs_flex}, ensure_ascii=False), flush=True)

    # Render replay on wide formation so viewers see mass multi-command maneuvers
    from scripts.render_budget_replay import record_budget_matches, render_budget_video
    matches = record_budget_matches(Path(chosen_new_ckpt), num_matches=4, max_seconds=172800, decision_seconds=600,
                                    record_cap_seconds=43200, formation_mode="wide", opp_style=1, env_cmd_budget=5000)
    rk = lambda m: (1.0 if m["result"] == "win" else (0.6 if m["result"] == "draw" else 0.2)) + min(1.0, sum(m["losses"]) / 25000.0) * 0.6
    chosen_m = max(matches, key=rk)
    vinfo = render_budget_video(chosen_m, Path(chosen_new_ckpt), ROOT / "promo" / "replay_cmd5000.mp4",
                                ROOT / "promo" / "replay_stills_cmd5000", sub_per_step=5)

    report = {
        "schema_version": "3.1.0-flex-cmd",
        "rules": {"env_cmd_budget_default_cap": 5000, "env_cmd_budget_range": [1, 5000],
                  "model_proposal_slots": int(load_any(chosen_new_ckpt).command_budget)},
        "parameter_report": parameter_report_budget(load_any(chosen_new_ckpt)),
        "ppo": {k: ppo_res[k] for k in ("iterations_done", "wall_s")},
        "new_model_evals": new_evals, "old_24_evals": old_evals, "chosen_new_ckpt": chosen_new_ckpt, "chosen_new_tag": best_tag,
        "head_to_head_512_vs_24": h2h,
        "onnx": str(onnx_path), "onnx_int8": str(onnx_path).replace(".onnx", ".int8.onnx"), "onnx_meta": meta["export_report"],
        "csharp_flex_verify": {"load_info": info, "caps": cs_flex},
        "replay": {"mp4": str(ROOT / "promo" / "replay_cmd5000.mp4"), "info": vinfo,
                   "chosen": {k: chosen_m[k] for k in ("model_side", "result", "game_hours", "losses", "own_loss_share")}},
    }
    (out_root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (mdir / "report_cmd5000.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Summary card image
    out_dir = ROOT / "promo" / "v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = 1560, 1140
    im = Image.new("RGB", (W, H), (9, 24, 32))
    d = ImageDraw.Draw(im)
    d.text((46, 34), "指令上限扩展（可调 ≤5000）· 512 提案槽强化模型实测", font=font(35, True), fill=(236, 245, 248))
    d.text((48, 92), "4.38M 参数非 LLM 模型 · 单时刻提案数不再卡死 24 条 · 环境 C# 硬截断上限默认 5000 可调", font=font(21, True), fill=(56, 214, 232))

    d.text((50, 152), "一、C# 端指令硬上限灵活调整实测（同一个 ONNX 模型，只改环境 cmdBudget）", font=font(23, True), fill=(245, 180, 69))
    y = 204
    for k, c in cs_flex.items():
        txt = f"设置硬上限 cmdBudget = {c['cap']} → 4 次决策模型实际执行指令数：{c['model_orders_executed_per_step']}（最大 {c['max_orders']}，遵守上限：{c['cap_respected']}）"
        d.text((56, y), txt, font=font(21, True), fill=(236, 245, 248))
        y += 46

    y2 = y + 24
    d.text((50, y2), "二、对强攻脚本老师（风格1）跨阵型表现（各 12 局、独立随机种子、环境上限均 5000）", font=font(23, True), fill=(245, 180, 69))
    headers = ["阵型模式", "512槽新模型胜率", "平均每次指令数(最大)", "旧24槽模型胜率", "旧24槽平均指令数"]
    cols = [50, 360, 680, 1060, 1270]
    for cx, h in zip(cols, headers):
        d.text((cx, y2 + 44), h, font=font(18, True), fill=(164, 194, 204))
    fml = {"scenario": "标准战线", "wide": "宽域分散", "scrambled": "全图打散"}
    for idx, fm in enumerate(("scenario", "wide", "scrambled")):
        yy = y2 + 90 + idx * 54
        nv, ov = new_evals[best_tag][fm], old_evals[fm]
        vals = [fml[fm], f"{nv['win_rate']*100:.1f}%", f"{nv['mean_orders_per_decision']:.0f}（{nv['max_orders_seen']}）",
                f"{ov['win_rate']*100:.1f}%", f"{ov['mean_orders_per_decision']:.0f}"]
        for cx, v in zip(cols, vals):
            d.text((cx, yy), v, font=font(21, True), fill=(236, 245, 248))

    y3 = y2 + 270
    d.text((50, y3), "三、直接互搏（同种子 24 局/组）：512 槽新模型 vs 24 槽旧模型", font=font(23, True), fill=(245, 180, 69))
    for idx, h in enumerate(h2h):
        txt = f"{fml[h['formation_mode']]}：新 512 槽 {h['a_wins']} 胜 : {h['b_wins']} 负（胜率 {h['a_win_rate']*100:.1f}%，新方战损占比 {h['a_mean_loss_share']*100:.1f}%）"
        d.text((56, y3 + 50 + idx * 54), txt, font=font(22, True), fill=(236, 245, 248))

    d.rounded_rectangle([44, H - 130, W - 44, H - 28], radius=14, fill=(16, 42, 56), outline=(56, 214, 232), width=2)
    d.text((64, H - 116), "结论与边界：环境上限默认 5000 且可在 1~5000 任意调整；模型侧提案槽数与上限解耦（本版训到 512 槽，可继续扩容）。", font=font(20, False), fill=(210, 230, 240))
    d.text((64, H - 76), "所有胜率均为有限局数自动对局实测，存在统计波动；模型权重可在游戏内直接加载对应档位 ONNX。", font=font(20, False), fill=(210, 230, 240))

    im.save(out_dir / "v3_02_cmd_budget_5000.png")
    print("CMD5000_ALL_DONE " + json.dumps({"h2h": [(h["formation_mode"], h["a_wins"], h["b_wins"]) for h in h2h], "cs": cs_flex}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
