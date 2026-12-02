"""The code a run used: package versions, interpreter, platform and git commit.

Standard library only (``importlib.metadata``, ``platform`` and ``subprocess``).
"""

from __future__ import annotations

import platform
import subprocess
import sys
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any


__all__ = ["provenance"]


def provenance(
    packages: Sequence[str], *, repo: str | Path | None = None
) -> dict[str, Any]:
    """What code a run used, as a mapping JSON can hold.

    ``git_commit`` and ``git_dirty`` are None when ``repo`` is None, is not
    inside a checkout, or ``git`` is not installed. ``git_dirty`` counts
    untracked files, as ``git status --porcelain`` does.

    Args:
        packages: Distribution names whose installed versions decide the run's
            numbers, such as ``["jax", "pipekit-ops"]``.
        repo: A directory inside the git checkout of the run's own code, or
            None to skip git.

    Returns:
        ``{"packages": {name: version or None}, "python": "3.12.7",
        "platform": "Linux-6.8.0-...-x86_64", "git_commit": str | None,
        "git_dirty": bool | None}``. A package that is not installed maps to
        None.

    Examples:
        >>> info = provenance(["pipekit-ops", "no-such-package"])
        >>> sorted(info["packages"])
        ['no-such-package', 'pipekit-ops']
        >>> info["packages"]["no-such-package"] is None
        True
        >>> info["git_commit"] is None
        True
    """
    commit, dirty = _git(repo)
    return {
        "packages": {name: _version(name) for name in packages},
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": commit,
        "git_dirty": dirty,
    }


def _version(distribution: str) -> str | None:
    """The installed version of a distribution, or None."""
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _git(repo: str | Path | None) -> tuple[str | None, bool | None]:
    """The commit and dirty flag of the checkout containing ``repo``, or Nones."""
    if repo is None:
        return None, None
    try:
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        status = subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "status",
                "--porcelain",
                "--untracked-files=normal",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return head.stdout.strip(), bool(status.stdout.strip())
