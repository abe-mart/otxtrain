"""
patch_otx_windows.py — Idempotent Windows compatibility patches for OTX 2.6.0.

OTX 2.6.0 uses os.symlink() in two places to create "best_checkpoint.ckpt" and
".latest/train" convenience links after training. Windows requires either
Developer Mode or admin rights to create symlinks; this patch replaces each
symlink_to() call with a try/except that falls back to shutil.copy / copytree.

Run this once after `uv sync` (or after recreating the venv):
    uv run python patch_otx_windows.py

Safe to re-run: checks whether each patch is already applied before writing.
"""

import sys

if sys.platform != "win32":
    print("Not Windows — no patches needed.")
    sys.exit(0)

from pathlib import Path

VENV = Path(".venv/Lib/site-packages/otx")

# ── Patch 1: backend/native/engine.py ────────────────────────────────────────
ENGINE = VENV / "backend/native/engine.py"

OLD_ENGINE = "        best_checkpoint_symlink.symlink_to(self.checkpoint)"
NEW_ENGINE = """\
        try:
            best_checkpoint_symlink.symlink_to(self.checkpoint)
        except OSError:
            import shutil
            shutil.copy2(self.checkpoint, best_checkpoint_symlink)"""

text = ENGINE.read_text(encoding="utf-8")
if "shutil.copy2(self.checkpoint, best_checkpoint_symlink)" in text:
    print(f"[skip] {ENGINE.name} already patched.")
else:
    if OLD_ENGINE not in text:
        print(f"[warn] {ENGINE.name}: expected pattern not found — OTX version mismatch?")
    else:
        ENGINE.write_text(text.replace(OLD_ENGINE, NEW_ENGINE), encoding="utf-8")
        # Invalidate the bytecode cache so Python picks up the new source
        pyc = ENGINE.parent / "__pycache__" / "engine.cpython-311.pyc"
        if pyc.exists():
            pyc.unlink()
        print(f"[ok]   Patched {ENGINE}")

# ── Patch 2: cli/cli.py ───────────────────────────────────────────────────────
CLI = VENV / "cli/cli.py"

OLD_CLI = "        cache_dir.symlink_to(Path(\"..\") / work_dir.relative_to(work_dir.parent))"
NEW_CLI = """\
        try:
            cache_dir.symlink_to(Path("..") / work_dir.relative_to(work_dir.parent))
        except OSError:
            import shutil
            if work_dir.exists():
                shutil.copytree(work_dir, cache_dir, dirs_exist_ok=True)"""

text = CLI.read_text(encoding="utf-8")
if "shutil.copytree(work_dir, cache_dir" in text:
    print(f"[skip] {CLI.name} already patched.")
else:
    if OLD_CLI not in text:
        print(f"[warn] {CLI.name}: expected pattern not found — OTX version mismatch?")
    else:
        CLI.write_text(text.replace(OLD_CLI, NEW_CLI), encoding="utf-8")
        pyc = CLI.parent / "__pycache__" / "cli.cpython-311.pyc"
        if pyc.exists():
            pyc.unlink()
        print(f"[ok]   Patched {CLI}")

print("Patching complete.")
