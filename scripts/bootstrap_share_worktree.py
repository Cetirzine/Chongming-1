#!/usr/bin/env python3
"""Bootstrap a workspace:'share' git worktree by symlinking shared read-only .eda_tools."""
from __future__ import annotations

import os
import sys
from pathlib import Path


MAIN_REPO = Path("/Users/nelsonpence/Documents/芯片设计")


def main() -> int:
    target = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd().resolve()
    src_tools = MAIN_REPO / ".eda_tools"
    if not src_tools.exists():
        print(f"ERROR: shared .eda_tools missing at {src_tools}", file=sys.stderr)
        return 1

    dst_tools = target / ".eda_tools"
    if target == MAIN_REPO.resolve():
        print(f"OK: running in main repo {target}")
        return 0

    if dst_tools.is_symlink():
        if dst_tools.resolve() == src_tools.resolve():
            print(f"OK: {dst_tools} already linked -> {src_tools}")
            return 0
        dst_tools.unlink()
    elif dst_tools.exists():
        print(f"ERROR: {dst_tools} exists as non-symlink; refusing to overwrite", file=sys.stderr)
        return 1

    os.symlink(src_tools, dst_tools, target_is_directory=True)
    print(f"OK: symlinked {dst_tools} -> {src_tools}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
