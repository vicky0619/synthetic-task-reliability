import io
import tarfile

import pytest
from harbor.models.task.config import TaskConfig

from prepare_tasks import materialize_nemotron, normalize_task_toml

NEMOTRON_TOML = '''version = "1.0"
[environment]
cpus = 1
memory = "2G"
docker_image = "gitlab-master.nvidia.com:5005/renjiep/x:latest"
'''
TW_TOML = '''# harbor-canary GUID abc
version = "1.0"
[environment]
memory = "2G"
storage = "5G"
memory_mb = 4096
storage_mb = 10240
'''


def tar_with(tmp_path, tier_dir, category, task, instruction):
    path = tmp_path / f"{tier_dir}.tar.gz"
    files = {
        "instruction.md": instruction,
        "task.toml": NEMOTRON_TOML,
        "environment/Dockerfile": "FROM ubuntu\n",
    }
    with tarfile.open(path, "w:gz") as tf:
        for rel, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"./{tier_dir}/{category}/{task}/{rel}")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


def test_normalize_removes_internal_image_and_keeps_memory():
    out = TaskConfig.model_validate_toml(normalize_task_toml(NEMOTRON_TOML))
    assert out.environment.docker_image is None
    assert out.environment.memory_mb == 2048


def test_normalize_resolves_memory_conflict_in_favor_of_mb_fields():
    with pytest.raises(ValueError):
        TaskConfig.model_validate_toml(TW_TOML)
    out = TaskConfig.model_validate_toml(normalize_task_toml(TW_TOML))
    assert out.environment.memory_mb == 4096
    assert out.environment.storage_mb == 10240


def test_normalize_keeps_image_when_task_has_no_dockerfile():
    assert "docker_image" in normalize_task_toml(NEMOTRON_TOML, has_dockerfile=False)


def test_normalize_preserves_comments():
    assert "harbor-canary GUID abc" in normalize_task_toml(TW_TOML)


def test_materialize_nemotron_keeps_same_named_tasks_apart(tmp_path):
    tars = {"easy": tar_with(tmp_path, "easy_5000", "data_science", "data_science_task_1", "EASY"),
            "medium": tar_with(tmp_path, "medium_5000", "data_science", "data_science_task_1", "MEDIUM")}
    dest = tmp_path / "out"
    materialize_nemotron(tars, ["easy__data_science_task_1", "medium__data_science_task_1"], dest)
    assert (dest / "easy__data_science_task_1/instruction.md").read_text() == "EASY"
    assert (dest / "medium__data_science_task_1/instruction.md").read_text() == "MEDIUM"
    assert "docker_image" not in (dest / "easy__data_science_task_1/task.toml").read_text()
