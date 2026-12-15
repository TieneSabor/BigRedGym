"""Build the pinned INRIA fork into this analysis project's uv environment."""

import json
from pathlib import Path
import subprocess
import sys
import sysconfig


PROJECT = Path(__file__).resolve().parents[1]
REVISION = "6047ef98b8984ad041ce10849b351df17de4dfe8"
URL = "https://github.com/inria-paris-robotics-lab/invariant-ekf.git"


def run(*args):
    subprocess.run([str(arg) for arg in args], check=True)


def main():
    if Path(sys.prefix).resolve() != (PROJECT / ".venv").resolve():
        raise SystemExit("Run with uv run --frozen python scripts/build_inekf.py")
    source = PROJECT / "thirdparty/invariant-ekf"
    build = PROJECT / "thirdparty/inekf-build"
    source.parent.mkdir(exist_ok=True)
    if not source.exists():
        run("git", "clone", URL, source)
        run("git", "-C", source, "checkout", "--detach", REVISION)
    head = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain"], text=True
    ).strip()
    if head != REVISION or dirty:
        raise SystemExit(
            "Existing native source is modified or not the pinned revision"
        )
    prefix = Path(sysconfig.get_paths()["purelib"]) / "cmeel.prefix"
    cmake = Path(sys.executable).parent / "cmake"
    run(
        cmake,
        "-S",
        source,
        "-B",
        build,
        "-G",
        "Ninja",
        f"-DCMAKE_PREFIX_PATH={prefix}",
        f"-DCMAKE_INSTALL_PREFIX={prefix}",
        f"-DPYTHON_EXECUTABLE={sys.executable}",
        "-DBUILD_TESTING=OFF",
        "-DBUILD_PYTHON_INTERFACE=ON",
        "-DCMAKE_BUILD_TYPE=Release",
    )
    run(cmake, "--build", build, "-j", "2")
    run(cmake, "--install", build)
    (PROJECT / "thirdparty/build_manifest.json").write_text(
        json.dumps({"url": URL, "revision": REVISION, "python": sys.version}, indent=2)
        + "\n"
    )
    run(
        sys.executable,
        "-c",
        "import pinocchio, eigenpy, inekf; print('Native imports OK')",
    )


if __name__ == "__main__":
    main()
