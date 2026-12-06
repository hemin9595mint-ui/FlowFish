from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement


def check_requirements(requirements, exclude=(), install=False):
    if isinstance(requirements, Path):
        requirements = requirements.read_text(encoding="utf-8").splitlines()
    elif isinstance(requirements, str):
        requirements = [requirements]
    missing = []
    for line in requirements:
        line = line.partition("#")[0].strip()
        if not line or line.startswith("-"):
            continue
        spec = Requirement(line)
        if spec.name in exclude or (spec.marker and not spec.marker.evaluate()):
            continue
        try:
            if metadata.version(spec.name) in spec.specifier:
                continue
        except metadata.PackageNotFoundError:
            pass
        missing.append(str(spec))
    if missing:
        print("Missing optional or declared dependencies: " + ", ".join(missing))
    return not missing
