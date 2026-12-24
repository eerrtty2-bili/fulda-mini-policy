"""Idempotently prepare runtime data directory via NTFS hardlinks (no admin, no symlinks, no extra disk for tiles).

Mirrors game convention:
  <project>/runtime/程序/...exe   and   <project>/runtime/数据/...
GameFiles.FindMaps() checks <exe_dir>/../数据/地图 automatically.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def prepare(src_data: Path, dst_data: Path) -> dict[str, int]:
    (dst_data / "地图" / "底图").mkdir(parents=True, exist_ok=True)
    (dst_data / "地图" / "高程").mkdir(parents=True, exist_ok=True)
    (dst_data / "规则").mkdir(parents=True, exist_ok=True)
    (dst_data / "剧本").mkdir(parents=True, exist_ok=True)
    stats = {"hardlinked_tiles": 0, "hardlinked_maps": 0, "copied_json": 0, "skipped": 0}

    def link_file(s: Path, d: Path, kind: str) -> None:
        if d.exists():
            stats["skipped"] += 1
            return
        try:
            os.link(s, d)
            stats[kind] += 1
        except OSError:
            d.write_bytes(s.read_bytes())
            stats[kind] += 1

    link_file(src_data / "地图" / "底图" / "world.png", dst_data / "地图" / "底图" / "world.png", "hardlinked_maps")
    for f in sorted((src_data / "地图" / "高程").glob("*.bin.gz")):
        link_file(f, dst_data / "地图" / "高程" / f.name, "hardlinked_tiles")
    # Small JSON text files are copied so runtime keeps a stable rules snapshot (rules_hash reproducible).
    for folder in ("规则", "剧本"):
        for f in sorted((src_data / folder).glob("*.json")):
            target = dst_data / folder / f.name
            if not target.exists():
                target.write_bytes(f.read_bytes())
                stats["copied_json"] += 1
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-data", default=None)
    ap.add_argument("--dst-data", default=None)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    src = Path(args.src_data) if args.src_data else root.parent / "fulda-demo-handoff" / "fulda-demo" / "PC发行版-自由推演14" / "数据"
    dst = Path(args.dst_data) if args.dst_data else root / "runtime" / "数据"
    import json
    if src.exists() and (src / "规则" / "central-europe.json").exists():
        stats = prepare(src, dst)
    else:
        # Fallback to repo game/ source folders (works inside combined GitHub release too)
        game_pc = (OUT_GAME := root / "game" / "pc") if (root / "game" / "pc").exists() else (root.parent / "fulda-demo-handoff" / "fulda-demo" / "pc")
        for sub in ("规则", "剧本", "地图/底图", "地图/高程"):
            (dst / sub).mkdir(parents=True, exist_ok=True)
        (dst / "规则" / "central-europe.json").write_bytes((game_pc / "Data" / "central-europe.json").read_bytes())
        for f in (game_pc / "Scenarios").glob("*.json"):
            (dst / "剧本" / f.name).write_bytes(f.read_bytes())
        for m in ("world.png", "region.png"):
            if (game_pc / "Assets" / m).exists():
                (dst / "地图" / "底图" / m).write_bytes((game_pc / "Assets" / m).read_bytes())
        # Link any local height tiles present in Assets (or report how to build them)
        tiles = list((game_pc / "Assets").glob("height-*.bin.gz")) if (game_pc / "Assets").exists() else []
        for f in tiles:
            target = dst / "地图" / "高程" / f.name
            if not target.exists():
                try:
                    os.link(f, target)
                except OSError:
                    target.write_bytes(f.read_bytes())
        stats = {"source_mode": "game_pc_fallback", "height_tiles_found": len(tiles),
                 "note": "缺少高程瓦片时在 game/pc 运行 python build_maps.py 生成，或用 --src-data 指向已有发行版 数据 目录" if not tiles else "ok"}
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
