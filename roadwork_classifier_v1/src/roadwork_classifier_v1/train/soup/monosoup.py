"""MonoSoup placeholder.

Offline post-training tool. It must never overwrite the original checkpoint.
"""

from __future__ import annotations

from pathlib import Path


def run_monosoup(input_checkpoint: Path, output_checkpoint: Path) -> None:
    raise NotImplementedError(
        f"MonoSoup is planned as an offline branch. Input={input_checkpoint}, output={output_checkpoint}"
    )

