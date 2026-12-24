"""
provenance.py -- Code-version information written into each new run's config.txt.

git_info() returns the current commit hash and whether tracked files differ
from it (untracked files and ignored output folders such as results/ and
trained_models/ are not counted). If git is unavailable, both are "unknown".
"""

import os
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git(*args):
    return subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True,
        check=True, timeout=30,
    ).stdout.strip()


def git_info() -> dict:
    try:
        commit = _git("rev-parse", "HEAD")
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
        return {"git_commit": commit, "git_dirty": str(dirty)}
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": "unknown", "git_dirty": "unknown"}
