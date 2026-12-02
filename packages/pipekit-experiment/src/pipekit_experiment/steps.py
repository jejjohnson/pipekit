"""Numbered artifacts of a run that a crash cannot corrupt.

`StepStore` keeps one file or directory per step, written under a temporary
name and renamed when complete, so a crash leaves every older step as it was.
The newest ``keep_last`` steps are kept, and every ``keep_every``-th step is
archived. It uses the standard library only.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable
from pathlib import Path


__all__ = ["StepStore"]


class StepStore:
    """Numbered artifacts of a run: ``<directory>/<step:08d><suffix>``.

    Each step is written as ``<step:08d>.partial<suffix>`` and renamed to its
    final name when ``write`` returns, so a crash leaves a partial and every
    older step intact. The rename never replaces an existing name, because
    some network mounts refuse that for directories.

    Args:
        directory: Where they live; created on the first save.
        suffix: The name ending of one artifact, such as ``".zarr"`` or
            ``".pkl"``.
        keep_last: How many of the newest steps are kept (>= 1).
        keep_every: Also keep every step divisible by this, or None.

    Raises:
        ValueError: If ``keep_last < 1`` or ``keep_every`` is not positive.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> root = Path(tempfile.mkdtemp())
        >>> store = StepStore(root / "ckpt", suffix=".txt", keep_last=2)
        >>> for step in (1, 2, 3):
        ...     _ = store.save(step, lambda p, s=step: p.write_text(str(s)))
        >>> store.steps()
        [2, 3]
        >>> store.latest().name
        '00000003.txt'
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        suffix: str,
        keep_last: int = 3,
        keep_every: int | None = None,
    ) -> None:
        if keep_last < 1:
            raise ValueError(f"keep_last must be >= 1, got {keep_last}")
        if keep_every is not None and keep_every < 1:
            raise ValueError(f"keep_every must be >= 1 or None, got {keep_every}")
        self.directory = Path(directory)
        self.suffix = suffix
        self.keep_last = keep_last
        self.keep_every = keep_every
        self._pattern = re.compile(rf"(\d+){re.escape(suffix)}")

    def path(self, step: int) -> Path:
        """The final path of ``step``, complete or not."""
        return self.directory / f"{step:08d}{self.suffix}"

    def _partial(self, step: int) -> Path:
        return self.directory / f"{step:08d}.partial{self.suffix}"

    def steps(self) -> list[int]:
        """The complete steps, ascending; partials and other names are ignored."""
        if not self.directory.is_dir():
            return []
        found = []
        for entry in self.directory.iterdir():
            match = self._pattern.fullmatch(entry.name)
            # only the canonical name: "99.txt" is not step 99's "00000099.txt"
            if match is not None and entry.name == self.path(int(match[1])).name:
                found.append(int(match[1]))
        return sorted(found)

    def latest(self) -> Path | None:
        """The path of the newest complete step, or None when there is none."""
        steps = self.steps()
        return self.path(steps[-1]) if steps else None

    def save(self, step: int, write: Callable[[Path], None]) -> Path:
        """Call ``write(partial_path)``, rename the result to ``path(step)``, prune.

        ``write`` may create a file or a directory at the path it receives. A
        stale partial of the same step is removed first. A step that already
        exists is left as it is and ``write`` is not called.

        Args:
            step: The step number.
            write: Writes the artifact at the path it is given.

        Returns:
            The final path of the step.
        """
        final = self.path(step)
        if final.exists():
            return final
        self.directory.mkdir(parents=True, exist_ok=True)
        partial = self._partial(step)
        _remove(partial)
        write(partial)
        partial.rename(final)
        self._prune()
        return final

    def _prune(self) -> None:
        steps = self.steps()
        for step in steps[: -self.keep_last]:
            if self.keep_every is not None and step % self.keep_every == 0:
                continue
            _remove(self.path(step))


def _remove(path: Path) -> None:
    """Remove a file or a directory tree if it exists."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()
