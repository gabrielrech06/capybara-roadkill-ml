# resolve output directories and figures beside their numerical reports.

from pathlib import Path


def create_empty_output_dir(path: str | Path) -> Path:
    """create an output directory and reject existing contents before a new analysis."""
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Output already contains files: {path}. Use a new --output-dir.")
    path.mkdir(parents=True, exist_ok=True)
    return path
