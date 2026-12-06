import io
import tarfile
from collections import Counter

import pytest

from sample_tasks import list_nemotron_tasks, stratified_sample

FULL = ["instruction.md", "task.toml", "tests/test.sh", "tests/test_outputs.py",
        "environment/Dockerfile", "environment/files/data.csv"]


def make_tar(tmp_path, tier, cat, name, files):
    path = tmp_path / f"{tier}.tar.gz"
    with tarfile.open(path, "w:gz") as tf:
        for f in files:
            data = b"x"
            info = tarfile.TarInfo(f"./{tier}/{cat}/{name}/{f}")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


def test_sample_is_exact_size_and_deterministic():
    strata = {f"s{i}": [f"s{i}_{j}" for j in range(50)] for i in range(18)}
    a = stratified_sample(strata, 300, seed=11768)
    assert len(a) == len(set(a)) == 300
    assert a == stratified_sample(strata, 300, seed=11768)


def test_sample_balances_strata():
    strata = {f"s{i}": [f"s{i}_{j}" for j in range(50)] for i in range(18)}
    counts = Counter(x.split("_")[0] for x in stratified_sample(strata, 300, seed=1))
    assert set(counts.values()) <= {16, 17}


def test_sample_ignores_input_order():
    strata = {"a": [f"a{i}" for i in range(20)], "b": [f"b{i}" for i in range(20)]}
    shuffled = {"b": list(reversed(strata["b"])), "a": list(reversed(strata["a"]))}
    assert stratified_sample(strata, 10, 1) == stratified_sample(shuffled, 10, 1)


def test_sample_raises_when_stratum_too_small():
    with pytest.raises(ValueError):
        stratified_sample({"a": ["a0"], "b": [f"b{i}" for i in range(50)]}, 20, 1)


def test_list_prefixes_difficulty_so_tiers_do_not_collide(tmp_path):
    easy = make_tar(tmp_path, "easy_5000", "data_science", "data_science_task_1", FULL)
    ok, excluded = list_nemotron_tasks(easy)
    assert ok == {"easy/data_science": ["easy__data_science_task_1"]}
    assert excluded == []


@pytest.mark.parametrize("missing", ["environment/Dockerfile", "tests/test_outputs.py",
                                     "environment/files/data.csv"])
def test_list_excludes_malformed_task(tmp_path, missing):
    files = [f for f in FULL if f != missing]
    tar = make_tar(tmp_path, "easy_5000", "security", "security_task_2", files)
    ok, excluded = list_nemotron_tasks(tar)
    assert ok == {} and excluded == ["easy__security_task_2"]
