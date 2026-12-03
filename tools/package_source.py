"""Create a source-only ZIP; never include APKs, .venv, models or experiment data."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import zipfile


ROOT_FILES = {
    "README.md", "pyproject.toml", "requirements.txt", "requirements-verified-cpu.txt",
    "requirements-verified-gpu.txt", "setup_cpu.ps1", "setup_gpu.ps1", "run_smoke.ps1",
    ".gitignore", "LICENSE",
}
CONFIG_FILES = {"paper.json", "smoke.json"}
ASSET_FILES = {"sadg/external/androanalyzer_assets/camodroid_apis.json",
               "sadg/external/androanalyzer_assets/LICENSE-CamoDroid.txt"}
SOURCE_EXTENSIONS = {"sadg": ".py", "tests": ".py", "tools": ".py", "docs": ".md"}
EXCLUDED_DIRECTORIES = {
    "__pycache__", "cache", "caches", "cached_priors", "data", "dataset", "datasets",
    "logs", "model", "models", "output", "outputs", "preprocessed_tokens", "results",
    "run", "runs", "runtime", "token_cache", "venv", "verification",
}


def source_files(root):
    """Collect only known project files and source types, excluding generated trees."""
    files = []
    for name in ASSET_FILES:
        file = root / name
        if file.is_file() and not file.is_symlink():
            files.append(file)
    for name in ROOT_FILES:
        file = root / name
        if file.is_file() and not file.is_symlink():
            files.append(file)
    for name in CONFIG_FILES:
        file = root / "configs" / name
        if file.is_file() and not file.is_symlink():
            files.append(file)
    for directory, suffix in SOURCE_EXTENSIONS.items():
        base = root / directory
        if not base.is_dir() or base.is_symlink():
            continue
        for current, directories, names in os.walk(base, followlinks=False):
            current = Path(current)
            directories[:] = [
                name for name in directories
                if not name.startswith(".")
                and name.lower() not in EXCLUDED_DIRECTORIES
                and not (current / name).is_symlink()
            ]
            for name in names:
                file = current / name
                if file.suffix == suffix and not file.is_symlink():
                    files.append(file)
    return sorted(files)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    destination = (args.output or root.parent / "SADG_source_clean.zip").resolve()
    if destination.exists():
        raise FileExistsError(f"Preserve existing source archive; choose a new output: {destination}")
    files = source_files(root)
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for file in files:
            archive.write(file, Path(root.name) / file.relative_to(root))
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Source archive failed CRC validation")
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    result = {"archive": str(destination), "files": len(files), "bytes": destination.stat().st_size, "sha256": digest,
              "contains_APKs_or_models": False}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
