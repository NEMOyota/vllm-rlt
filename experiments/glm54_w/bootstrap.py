"""Give the spawned engine and workers the same offline plugin set."""

import configparser
import os
import sys
import tomllib
from pathlib import Path


def plugin_directory(run: Path) -> Path:
    """Expose this checkout's declared entry points to spawned interpreters only."""
    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    root = run / "plugins"
    name, version = project["name"], project["version"]
    dist = root / f"{name.replace('-', '_')}-{version}.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    entries = configparser.ConfigParser(interpolation=None)
    entries.read_dict(project["entry-points"])
    with (dist / "entry_points.txt").open("w") as f:
        entries.write(f)
    return root


def main():
    model = Path(os.environ["MODEL_DIR"])
    for name in ("config.json", "model.safetensors.index.json", "quant_model_description.json"):
        if not (model / name).is_file():
            raise FileNotFoundError(name)
    paths = [str(Path.cwd()), str(Path(__file__).resolve().parents[2])]
    if os.environ["W_ARM"] == "rlt_tp8":
        paths.append(str(plugin_directory(Path(os.environ["W_RUN"]))))
    if os.getenv("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "experiments.glm54_w.functional"
            if os.environ["W_PLAN"] == "functional"
            else "experiments.glm54_w.measure",
        ],
    )


if __name__ == "__main__":
    main()
