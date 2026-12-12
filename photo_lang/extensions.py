"""Host-selected Python plugins and a headless PhotoCraft bridge."""
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .engine import Engine
from .operators import image, scalar
from .raster import Raster
from .syntax import PhotoError


def enable_photocraft(engine, binary):
    executable = shutil.which(str(binary))
    if not executable:
        raise PhotoError(f"cannot find PhotoCraft CLI {binary!r}")
    executable = str(Path(executable).resolve()) if Path(executable).suffix == ".AppImage" else str(Path(executable).absolute())
    command = [executable]
    if executable.endswith(".AppImage"):
        command.append("--cli")

    def run(im, command_id, params):
        with tempfile.TemporaryDirectory(prefix="photo-craft-") as directory:
            source, dest = Path(directory, "source.png"), Path(directory, "render.png")
            image(im).save(source)
            try:
                proc = subprocess.run(
                    [*command, "run", str(source), "--cmd", command_id, "--params",
                     json.dumps(params, allow_nan=False), "--out", str(dest)],
                    capture_output=True, text=True, timeout=90, cwd=directory,
                )
            except subprocess.TimeoutExpired as exc:
                raise PhotoError("PhotoCraft exceeded 90 seconds") from exc
            if proc.returncode or not dest.is_file():
                raise PhotoError(f"PhotoCraft failed: {(proc.stderr or proc.stdout)[-1200:]}")
            return Raster.open(dest)

    def sharpen(im, amount=80):
        return run(im, "filter.sharpen.smartSharpen", {"amount": scalar(amount)})

    def curves(im, points):
        return run(im, "layer.newAdjustmentLayer.curves", {"points": points})

    engine.register("craft_sharpen", sharpen, "craft_sharpen(im,amount=80)", "PhotoCraft Smart Sharpen, amount in percent.")
    engine.register("craft_curves", curves, "craft_curves(im,points)", "PhotoCraft Curves layer, points in 0..255.")


def configured_engine(plugins=(), photocraft=None, libraries=()):
    engine = Engine()
    for name in plugins:
        try:
            if name.endswith(".py"):
                path = Path(name).expanduser().resolve(strict=True)
                spec = importlib.util.spec_from_file_location(f"photo_plugin_{path.stem}", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
            else:
                module = importlib.import_module(name)
            module.register(engine)
        except (ImportError, AttributeError, OSError) as exc:
            raise PhotoError(f"cannot load plugin {name}: {exc}") from exc
    if photocraft is None:
        sibling = Path(sys.executable).with_name("photocraft-cli")
        photocraft = os.getenv("PHOTOCRAFT_CLI") or (str(sibling) if sibling.is_file() else shutil.which("photocraft-cli"))
    if photocraft:
        enable_photocraft(engine, photocraft)
    for library in libraries:
        path = Path(library).expanduser()
        try:
            engine = engine.with_library(path.read_text(encoding="utf-8"))
        except PhotoError as exc:
            raise PhotoError(f"{path}: {exc}") from exc
    return engine


def parse_assets(values):
    assets = {}
    for item in values:
        name, separator, path = item.partition("=")
        if not (name and separator and path) or name in assets:
            raise PhotoError("use --asset unique_name=path")
        assets[name] = Path(path).expanduser()
    return assets
