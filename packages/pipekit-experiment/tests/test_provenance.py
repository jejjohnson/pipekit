"""Tests for `pipekit_experiment.provenance`."""

from __future__ import annotations

import json
import subprocess
from importlib import metadata

from pipekit_experiment import provenance


def _git(repo, *args):
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "-C",
            str(repo),
            *args,
        ],
        check=True,
        capture_output=True,
    )


def test_installed_package_gets_its_version_and_missing_gets_none():
    info = provenance(["pipekit-ops", "definitely-not-installed-xyz"])
    assert info["packages"]["pipekit-ops"] == metadata.version("pipekit-ops")
    assert info["packages"]["definitely-not-installed-xyz"] is None
    assert info["python"].count(".") == 2
    assert isinstance(info["platform"], str)


def test_git_commit_and_dirty_flag(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "first")
    head = subprocess.run(
        ["git", "-C", str(tmp_path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    clean = provenance([], repo=tmp_path)
    assert clean["git_commit"] == head
    assert clean["git_dirty"] is False

    (tmp_path / "untracked.txt").write_text("x")
    assert provenance([], repo=tmp_path)["git_dirty"] is True


def test_untracked_file_is_dirty_whatever_the_status_config(tmp_path):
    # a repo that hides untracked files from `git status` is still dirty
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "first")
    _git(tmp_path, "config", "status.showUntrackedFiles", "no")
    (tmp_path / "untracked.py").write_text("x = 1")
    assert provenance([], repo=tmp_path)["git_dirty"] is True


def test_no_repo_and_outside_a_checkout_give_none(tmp_path):
    for info in (provenance([]), provenance([], repo=tmp_path)):
        assert info["git_commit"] is None
        assert info["git_dirty"] is None


def test_git_missing_gives_none(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    info = provenance([], repo=tmp_path)
    assert info["git_commit"] is None
    assert info["git_dirty"] is None


def test_result_survives_json_dumps(tmp_path):
    info = provenance(["pipekit-ops", "nope"], repo=tmp_path)
    assert json.loads(json.dumps(info)) == info
