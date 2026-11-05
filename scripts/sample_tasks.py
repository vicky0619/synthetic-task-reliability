"""Build the fixed, seeded task ID lists in tasks/."""
import json
import random
import sys
import tarfile
import urllib.request
from pathlib import Path

SEED = 11768
NEMOTRON_REPO = "nvidia/Nemotron-Terminal-Synthetic-Tasks"
NEMOTRON_REVISION = "7e53648e183cee7bcb0aed623cc91a121d37fa38"
TERMINALWORLD_REPO = "terminalworld/TerminalWorld"
TERMINALWORLD_REVISION = "364549435c0fc130eaf0ccfc047a8a698c72643c"

TIERS = {"easy_5000": "easy", "medium_5000": "medium"}
REQUIRED = ["instruction.md", "task.toml", "tests/test.sh", "tests/test_outputs.py",
            "environment/Dockerfile"]
FILES_DIR = "environment/files"
TASKS_DIR = Path(__file__).resolve().parent.parent / "tasks"


def stratified_sample(ids_by_stratum: dict[str, list[str]], n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    names = sorted(ids_by_stratum)
    k = len(names)
    quota = {name: n // k for name in names}
    for name in rng.sample(names, n % k):
        quota[name] += 1
    picked: list[str] = []
    for name in names:
        ids = sorted(ids_by_stratum[name])
        if len(ids) < quota[name]:
            raise ValueError(f"stratum {name!r} has {len(ids)} tasks, needs {quota[name]}")
        picked += rng.sample(ids, quota[name])
    return sorted(picked)


def list_nemotron_tasks(tar_path: Path) -> tuple[dict[str, list[str]], list[str]]:
    """Return eligible IDs keyed by "<difficulty>/<category>", and excluded IDs."""
    members: dict[tuple[str, str, str], set[str]] = {}
    with tarfile.open(tar_path) as tf:
        for name in tf.getnames():
            parts = Path(name).parts  # tier, category, task, *rest
            if len(parts) < 4 or parts[0] not in TIERS:
                continue
            members.setdefault((TIERS[parts[0]], parts[1], parts[2]), set()).add("/".join(parts[3:]))
    ok: dict[str, list[str]] = {}
    excluded: list[str] = []
    for (tier, cat, task), files in sorted(members.items()):
        task_id = f"{tier}__{task}"
        has_files = any(f.startswith(FILES_DIR + "/") for f in files)
        if all(r in files for r in REQUIRED) and has_files:
            ok.setdefault(f"{tier}/{cat}", []).append(task_id)
        else:
            excluded.append(task_id)
    return ok, sorted(excluded)


def tb2_task_names() -> list[str]:
    from harbor.constants import DEFAULT_REGISTRY_URL
    with urllib.request.urlopen(DEFAULT_REGISTRY_URL) as r:
        registry = json.load(r)
    for entry in registry:
        if entry["name"] == "terminal-bench" and entry["version"] == "2.0":
            return sorted(t["name"] for t in entry["tasks"])
    raise SystemExit("terminal-bench 2.0 not found in registry")


def write_list(name: str, ids: list[str]) -> None:
    TASKS_DIR.mkdir(exist_ok=True)
    (TASKS_DIR / name).write_text("".join(f"{i}\n" for i in sorted(ids)))


def pilot(ids: list[str]) -> list[str]:
    return random.Random(SEED).sample(sorted(ids), 10)


def main() -> None:
    from huggingface_hub import hf_hub_download

    ok: dict[str, list[str]] = {}
    excluded: list[str] = []
    for fname in ("skill_based/easy.tar.gz", "skill_based/medium_shard2.tar.gz"):
        path = hf_hub_download(NEMOTRON_REPO, fname, repo_type="dataset",
                               revision=NEMOTRON_REVISION)
        o, e = list_nemotron_tasks(Path(path))
        ok.update(o)
        excluded += e
    nemotron = stratified_sample(ok, 300, SEED)

    verified = hf_hub_download(TERMINALWORLD_REPO, "splits/verified.txt", repo_type="dataset",
                               revision=TERMINALWORLD_REVISION)
    verified_ids = [l.strip() for l in Path(verified).read_text().splitlines() if l.strip()]
    terminalworld = sorted(random.Random(SEED).sample(sorted(verified_ids), 100))

    tb2 = tb2_task_names()
    if len(tb2) != 89:
        sys.exit(f"expected 89 TB2 tasks, got {len(tb2)}")

    write_list("nemotron.txt", nemotron)
    write_list("nemotron_excluded.txt", excluded)
    write_list("terminalworld.txt", terminalworld)
    write_list("tb2.txt", tb2)
    write_list("pilot_nemotron.txt", pilot(nemotron))
    write_list("pilot_terminalworld.txt", pilot(terminalworld))
    write_list("pilot_tb2.txt", pilot(tb2))


if __name__ == "__main__":
    main()
