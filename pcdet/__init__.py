# Derived from VirConv / OpenPCDet; see docs/THIRD_PARTY.md.
import subprocess
from pathlib import Path
from .version import __version__

__all__ = ["__version__"]


def get_git_commit_number():
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():
        return "0000000"
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short=7", "HEAD"],
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except FileNotFoundError:
        return "0000000"
    return result.stdout.strip() if result.returncode == 0 else "0000000"


script_version = get_git_commit_number()
if script_version not in __version__:
    __version__ = __version__ + "+py%s" % script_version
