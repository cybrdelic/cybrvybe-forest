"""Zero-copy local/D-drive asset linker & verifier for CYBRVYBE world repositories.

Reads `assets.manifest.json` and links packs from `CYBR_ASSETS_DIR` (default `D:/cybr-assets`,
easily mirrored via Google Drive) into local gitignored `assets/` using Windows directory
junctions (`mklink /J`) or POSIX symlinks — zero duplicated disk space on C:.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _is_link_or_junction(p: Path) -> bool:
    if p.is_symlink():
        return True
    try:
        return bool(os.lstat(p).st_file_attributes & 0x400)  # FILE_ATTRIBUTE_REPARSE_POINT
    except AttributeError:
        return False
    except OSError:
        return False


def _create_junction(target_link: Path, source_dir: Path) -> None:
    target_link.parent.mkdir(parents=True, exist_ok=True)
    if target_link.exists() or _is_link_or_junction(target_link):
        if _is_link_or_junction(target_link):
            os.rmdir(target_link) if os.name == "nt" else target_link.unlink()
        else:
            raise RuntimeError(f"Refusing to overwrite real directory: {target_link} (move/delete manually first)")
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(target_link), str(source_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
    else:
        os.symlink(source_dir, target_link, target_is_directory=True)


def main() -> None:
    manifest = json.loads((REPO_ROOT / "assets.manifest.json").read_text(encoding="utf-8"))
    env_var = manifest.get("env_var", "CYBR_ASSETS_DIR")
    default_root = Path(os.environ.get(env_var, manifest["default_assets_root"]))

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets-root", type=Path, default=default_root, help=f"Central asset store (default: {default_root})")
    p.add_argument("--check", action="store_true", help="Verify packs and required files without modifying links")
    p.add_argument("--copy", action="store_true", help="Copy files instead of zero-copy directory junctions")
    p.add_argument("--clean-cooked", action="store_true", help="Remove stale local *.aether* cooked caches")
    args = p.parse_args()

    assets_root = args.assets_root.resolve()
    print(f"[sync_assets] world={manifest['world_id']} root={assets_root}")

    if args.clean_cooked:
        removed = 0
        for pack in manifest["packs"]:
            tdir = REPO_ROOT / pack["target"]
            if tdir.exists():
                for f in tdir.glob("*.aether*"):
                    f.unlink()
                    removed += 1
        print(f"  cleaned {removed} stale .aether cache files")

    missing_total = 0
    for pack in manifest["packs"]:
        src = assets_root / pack["source"]
        dst = REPO_ROOT / pack["target"]
        if not src.is_dir():
            print(f"  [MISSING SOURCE] {pack['name']:18s} -> {src}")
            missing_total += 1
            continue

        if not args.check:
            if args.copy:
                shutil.copytree(src, dst, dirs_exist_ok=True)
                mode = "COPIED"
            else:
                _create_junction(dst, src)
                mode = "LINKED"
        else:
            mode = "OK" if dst.exists() else "UNLINKED"

        missing_files = [rf for rf in pack.get("required_files", []) if not (src / rf).is_file()]
        if missing_files:
            print(f"  [INCOMPLETE]     {pack['name']:18s} missing: {', '.join(missing_files)}")
            missing_total += len(missing_files)
        else:
            print(f"  [{mode:8s}]       {pack['name']:18s} {dst.relative_to(REPO_ROOT)} -> {src}")

    if missing_total:
        print(f"[sync_assets] Finished with {missing_total} missing item(s).")
        sys.exit(1)
    print("[sync_assets] All asset packs verified and ready.")


if __name__ == "__main__":
    main()
