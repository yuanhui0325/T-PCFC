"""Check release files without loading a model or touching dataset assets."""
from pathlib import Path
import argparse
import ast
import re

FORBIDDEN = {
    ".pth",
    ".pt",
    ".ckpt",
    ".npy",
    ".npz",
    ".pkl",
    ".pyc",
    ".so",
    ".o",
    ".bin",
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = p.parse_args(argv)
    root = Path(args.root)
    errors = []
    count = 0
    for file in root.rglob("*"):
        relative = file.relative_to(root)
        if ".git" in relative.parts or not file.is_file():
            continue
        count += 1
        if (
            file.suffix in FORBIDDEN
            or "__pycache__" in file.parts
            or ".idea" in file.parts
            or "tfevents" in file.name
        ):
            errors.append("Excluded artifact: " + str(relative))
        if file.suffix == ".py":
            tree = ast.parse(file.read_text())
            for n in ast.walk(tree):
                if (
                    isinstance(n, ast.Expr)
                    and isinstance(n.value, ast.Call)
                    and isinstance(n.value.func, ast.Attribute)
                    and n.value.func.attr == "replace_feature"
                ):
                    errors.append(
                        "Discarded replace_feature result: "
                        + str(relative)
                        + ":"
                        + str(n.lineno)
                    )
        if "third_party" not in relative.parts:
            text = file.read_text(errors="replace")
            if re.search(r"/(?:home|media|mnt)/[^\s\'\"]+", text):
                errors.append("Private path: " + str(relative))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"PASS: release audit checked {count} files")


if __name__ == "__main__":
    main()
