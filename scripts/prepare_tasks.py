"""Write the sampled tasks to data/tasks/ in a form Harbor can run."""
import shutil
import tarfile
from pathlib import Path

import tomlkit

from sample_tasks import NEMOTRON_REVISION, TERMINALWORLD_REVISION, NEMOTRON_REPO, TERMINALWORLD_REPO

ROOT = Path(__file__).resolve().parent.parent
TIER_DIRS = {"easy": "easy_5000", "medium": "medium_5000"}


def normalize_task_toml(text: str, has_dockerfile: bool = True) -> str:
    doc = tomlkit.parse(text)
    env = doc.get("environment")
    if env is not None:
        if has_dockerfile:
            env.pop("docker_image", None)
        if "memory_mb" in env:
            env.pop("memory", None)
        if "storage_mb" in env:
            env.pop("storage", None)
    return tomlkit.dumps(doc)


def _finalize(task_dir: Path) -> None:
    from harbor.models.task.config import TaskConfig

    toml_path = task_dir / "task.toml"
    has_dockerfile = (task_dir / "environment" / "Dockerfile").exists()
    toml_path.write_text(normalize_task_toml(toml_path.read_text(), has_dockerfile))
    TaskConfig.model_validate_toml(toml_path.read_text())


def materialize_nemotron(tars: dict[str, Path], ids: list[str], dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    wanted: dict[str, dict[str, str]] = {}  # tier -> {task dir name: full id}
    for task_id in ids:
        tier, name = task_id.split("__", 1)
        wanted.setdefault(tier, {})[name] = task_id
    for tier, names in wanted.items():
        prefix = TIER_DIRS[tier]
        with tarfile.open(tars[tier]) as tf:
            for member in tf:
                parts = Path(member.name).parts  # tier_dir, category, task, *rest
                if len(parts) < 3 or parts[0] != prefix or parts[2] not in names:
                    continue
                task_id = names[parts[2]]
                member.name = str(Path(task_id, *parts[3:]))
                tf.extract(member, dest, filter="data")
    for task_id in ids:
        _finalize(dest / task_id)


def materialize_terminalworld(ids: list[str], dest: Path) -> None:
    from huggingface_hub import hf_hub_download

    dest.mkdir(parents=True, exist_ok=True)
    for task_id in ids:
        path = hf_hub_download(TERMINALWORLD_REPO, f"artifacts/{task_id}.tar.gz",
                               repo_type="dataset", revision=TERMINALWORLD_REVISION)
        with tarfile.open(path) as tf:
            tf.extractall(dest, filter="data")
        _finalize(dest / task_id)


def read_ids(name: str) -> list[str]:
    return [l.strip() for l in (ROOT / "tasks" / name).read_text().splitlines() if l.strip()]


def main() -> None:
    from huggingface_hub import hf_hub_download

    tars = {tier: Path(hf_hub_download(NEMOTRON_REPO, f, repo_type="dataset",
                                       revision=NEMOTRON_REVISION))
            for tier, f in (("easy", "skill_based/easy.tar.gz"),
                            ("medium", "skill_based/medium_shard2.tar.gz"))}
    out = ROOT / "data" / "tasks"
    materialize_nemotron(tars, read_ids("nemotron.txt"), out / "nemotron")
    materialize_terminalworld(read_ids("terminalworld.txt"), out / "terminalworld")


if __name__ == "__main__":
    main()
