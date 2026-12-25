"""Push local HEAD commit to GitHub main via Git Data REST API (uses api.github.com when github.com:443 is unreachable).

Uploads only missing/changed blobs, builds an identical tree SHA, recreates the commit with exact author/committer
metadata, and fast-forwards refs/heads/main. Local and remote commit SHAs remain identical.
"""
from __future__ import annotations

import base64
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1] / "github_release"
GH_REPO = "eerrtty2-bili/fulda-mini-policy"


def git_bytes(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True).stdout


def git_str(*args: str) -> str:
    return git_bytes(*args).decode("utf-8").strip()


def gh_api(method: str, endpoint: str, payload: dict | None = None) -> dict:
    cmd = ["gh", "api", "-X", method, f"repos/{GH_REPO}/{endpoint}"]
    tmp = None
    if payload is not None:
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(payload, tmp)
        tmp.close()
        cmd += ["--input", tmp.name]
    try:
        r = subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
        return json.loads(r.stdout) if r.stdout.strip() else {}
    finally:
        if tmp is not None:
            Path(tmp.name).unlink(missing_ok=True)


def main() -> None:
    base_sha = gh_api("GET", "branches/main")["commit"]["sha"]
    local_head = git_str("rev-parse", "HEAD")
    local_tree = git_str("rev-parse", "HEAD^{tree}")
    base_tree = git_str("rev-parse", f"{base_sha}^{{tree}}")
    print(f"BASE={base_sha} LOCAL_HEAD={local_head} TREE={local_tree}", flush=True)

    raw_commit = git_bytes("cat-file", "commit", "HEAD").decode("utf-8")
    hdr_part, message = raw_commit.split("\n\n", 1)
    meta = {}
    for line in hdr_part.splitlines():
        k, v = line.split(" ", 1)
        meta.setdefault(k, []).append(v)

    def parse_ident(s: str) -> dict:
        m = re.match(r"^(.*) <([^>]+)> (\d+) ([+-]\d{4})$", s)
        name, email, ts, tz = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        sign = 1 if tz[0] == "+" else -1
        hh, mm = int(tz[1:3]), int(tz[3:5])
        from datetime import datetime, timedelta, timezone
        dt = datetime.fromtimestamp(ts, tz=timezone(sign * timedelta(hours=hh, minutes=mm)))
        return {"name": name, "email": email, "date": dt.isoformat()}

    author = parse_ident(meta["author"][0])
    committer = parse_ident(meta.get("committer", meta["author"])[0])

    def tree_map(sha: str) -> dict[str, tuple[str, str]]:
        out = {}
        raw = git_bytes("ls-tree", "-r", "-z", sha)
        for item in raw.decode("utf-8").split("\x00"):
            if not item:
                continue
            left, path = item.split("\t", 1)
            mode, typ, osha = left.split()
            if typ == "blob":
                out[path] = (mode, osha)
        return out

    bmap = tree_map(base_tree)
    hmap = tree_map(local_tree)
    to_upload = [(p, mode, osha) for p, (mode, osha) in hmap.items() if bmap.get(p, (None, None))[1] != osha]
    deleted = [p for p in bmap if p not in hmap]
    print(f"blobs_to_upload={len(to_upload)} deleted={len(deleted)}", flush=True)

    # Check which blobs already exist remotely to save upload bandwidth
    upload_plan = []
    for p, mode, osha in to_upload:
        check = subprocess.run(["gh", "api", f"repos/{GH_REPO}/git/blobs/{osha}", "--method", "HEAD"],
                               capture_output=True, text=True)
        if check.returncode != 0:
            upload_plan.append((p, mode, osha))
    print(f"actual_blob_uploads={len(upload_plan)}", flush=True)

    for idx, (p, mode, osha) in enumerate(upload_plan, 1):
        content = git_bytes("cat-file", "blob", osha)
        b64 = base64.b64encode(content).decode("ascii")
        res = gh_api("POST", "git/blobs", {"content": b64, "encoding": "base64"})
        if res["sha"] != osha:
            raise RuntimeError(f"blob sha mismatch for {p}: {res['sha']} != {osha}")
        print(f"BLOB_OK {idx}/{len(upload_plan)} {p} ({len(content)//1024} KiB)", flush=True)

    entries = []
    for p, mode, osha in to_upload:
        entries.append({"path": p, "mode": mode, "type": "blob", "sha": osha})
    for p in deleted:
        entries.append({"path": p, "mode": "100644", "type": "blob", "sha": None})
    new_tree = gh_api("POST", "git/trees", {"base_tree": base_tree, "tree": entries})["sha"]
    print(f"TREE_CREATED {new_tree} matches_local={new_tree == local_tree}", flush=True)
    if new_tree != local_tree:
        raise RuntimeError("Tree SHA 与本地不一致，停止避免分叉")

    new_commit = gh_api("POST", "git/commits", {
        "message": message.rstrip("\n"), "tree": new_tree, "parents": [base_sha],
        "author": author, "committer": committer,
    })["sha"]
    print(f"COMMIT_CREATED {new_commit} matches_local={new_commit == local_head}", flush=True)

    gh_api("PATCH", "git/refs/heads/main", {"sha": new_commit, "force": False})
    verify = gh_api("GET", "branches/main")["commit"]["sha"]
    print(f"REMOTE_MAIN_NOW {verify}", flush=True)
    if verify != new_commit:
        raise RuntimeError("远端 main 未更新到目标提交")
    print("GITDATA_PUSH_OK", flush=True)


if __name__ == "__main__":
    main()
