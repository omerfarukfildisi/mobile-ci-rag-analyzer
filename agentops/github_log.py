"""Finds the failed step in a GitHub Actions job log.

A full job log goes on after the failure: later steps, artifact uploads and the
post-job cleanup. Dependency-free on purpose.
"""

from __future__ import annotations

import re

MAX_LINE_CHARS = 300

_ERROR = "##[error]"
_STEP = "##[group]Run "
_STEP_HEADER_END = "##[endgroup]"
_AFTER_STEP = (_STEP, "Post job cleanup.", "Cleaning up orphan processes")

# What may stand before a marker: BOM, ISO timestamp, ANSI codes, blanks.
_LINE_PREFIX = re.compile(
    r"(?:\ufeff"
    r"|\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})"
    r"|\x1b\[[0-9;?]*[A-Za-z]"
    r"|\s)*")


def failed_step(raw_log: str) -> str | None:
    """The output of the step with the first ##[error] line, up to its last
    ##[error] line. None when no line starts with ##[error]."""
    lines = raw_log.splitlines()
    plain = [line[_LINE_PREFIX.match(line).end():] for line in lines]
    first_error = next((i for i, line in enumerate(plain) if line.startswith(_ERROR)), None)
    if first_error is None:
        return None

    start = 0
    for i in range(first_error - 1, -1, -1):
        if plain[i].startswith(_STEP):
            # The header (command, shell, env) is not step output. If it is
            # never closed before the error, only its first line is skipped.
            start = next((j for j in range(i, first_error)
                          if plain[j].startswith(_STEP_HEADER_END)), i) + 1
            break

    last_error = first_error
    for i in range(first_error + 1, len(lines)):
        if plain[i].startswith(_AFTER_STEP):
            break
        if plain[i].startswith(_ERROR):
            last_error = i

    # Long compiler command lines would push the error out of the excerpt.
    return "\n".join(
        line if len(line) <= MAX_LINE_CHARS else line[:MAX_LINE_CHARS] + " …"
        for line in lines[start:last_error + 1])
