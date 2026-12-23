"""Build distributions without uploading them."""
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
import shutil
ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run([sys.executable, "-m", "build", str(ROOT / "code"), "--outdir", folder], check=True)
        artifacts = sorted(Path(folder).glob("*"))
        subprocess.run([sys.executable, "-m", "twine", "check", "--strict", *map(str, artifacts)], check=True)
        wheel = next(Path(folder).glob("*.whl"))
        with zipfile.ZipFile(wheel) as archive:
            assert any(p.endswith("bege_current/__init__.py") for p in archive.namelist())
            assert not any(p.startswith(("paper/", "docs/")) for p in archive.namelist())
        destination = ROOT / "dist"
        destination.mkdir(exist_ok=True)
        for artifact in artifacts:
            shutil.copy2(artifact, destination / artifact.name)
            print(destination / artifact.name)
