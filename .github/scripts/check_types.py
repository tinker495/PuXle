"""Compare full-product ty diagnostics with the actual PR target revision."""

import argparse
import io
import json
import os
import subprocess
import sys
import sysconfig
import tarfile
import tomllib
from collections import Counter
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict
from urllib.parse import unquote, urlsplit

EDITABLE_DEPENDENCY_PACKAGES: tuple[str, ...] = ("xtructure",)

_SYNC_ENV_OVERRIDES: frozenset[str] = frozenset(
    {
        "UV_ALL_EXTRAS",
        "UV_ALL_GROUPS",
        "UV_DEFAULT_GROUPS",
        "UV_EXTRA",
        "UV_FROZEN",
        "UV_GROUP",
        "UV_INEXACT",
        "UV_LOCKED",
        "UV_NO_DEFAULT_GROUPS",
        "UV_NO_DEV",
        "UV_NO_EDITABLE",
        "UV_NO_GROUP",
        "UV_NO_INSTALL_LOCAL",
        "UV_NO_INSTALL_PACKAGE",
        "UV_NO_INSTALL_PROJECT",
        "UV_NO_INSTALL_WORKSPACE",
        "UV_NO_SYNC",
        "UV_ONLY_DEV",
        "UV_ONLY_GROUP",
        "VIRTUAL_ENV",
    }
)


class Diagnostic(TypedDict):
    path: str
    line: int
    column: int
    name: str
    description: str
    severity: str
    baselined: bool


def _editable_search_paths(interpreter: Path) -> list[Path]:
    if interpreter.parent.parent.resolve() != Path(sys.prefix).resolve():
        return []
    paths: list[Path] = []
    for package in EDITABLE_DEPENDENCY_PACKAGES:
        spec = find_spec(package)
        if spec is None or not spec.submodule_search_locations:
            continue
        pkg_dir = Path(next(iter(spec.submodule_search_locations))).resolve()
        if "site-packages" in pkg_dir.parts or "dist-packages" in pkg_dir.parts:
            continue
        parent = pkg_dir.parent
        if parent not in paths:
            paths.append(parent)
    return paths


def check(root: Path, interpreter: Path) -> list[Diagnostic]:
    search_paths = _editable_search_paths(interpreter)
    command = [
        sys.executable,
        "-m",
        "ty",
        "check",
        "--config-file",
        "ty.toml",
        "--python",
        str(interpreter),
        "--output-format=sarif",
    ]
    for search_path in search_paths:
        command.extend(["--extra-search-path", str(search_path)])
    result = subprocess.run(
        command, cwd=root, capture_output=True, text=True, check=False
    )
    print(result.stderr, file=sys.stderr, end="")
    if result.returncode not in (0, 1):
        raise RuntimeError(f"ty failed with exit code {result.returncode}")
    (run,) = json.loads(result.stdout)["runs"]
    diagnostics: list[Diagnostic] = []
    for error in run["results"]:
        location = error["locations"][0]["physicalLocation"]
        uri = urlsplit(location["artifactLocation"]["uri"])
        if uri.scheme != "file":
            raise ValueError(f"Expected a file URI in ty output: {uri.geturl()}")
        path = Path(unquote(uri.path)).relative_to(root)
        region = location["region"]
        description = (
            error["message"]["text"]
            .replace(str(interpreter.parent.parent), "<python-environment>")
            .replace(str(root), "<repository>")
        )
        for search_path in search_paths:
            description = description.replace(str(search_path), "<python-environment>")
        diagnostics.append(
            Diagnostic(
                path=path.as_posix(),
                line=region["startLine"],
                column=region["startColumn"],
                name=error["ruleId"],
                description=description,
                severity=error["level"],
                baselined=False,
            )
        )
    if result.returncode == 1 and not diagnostics:
        raise RuntimeError("ty failed without reporting diagnostics")
    return diagnostics


def _site_packages_has_project(package_name: str = "puxle") -> bool:
    """Return True if site-packages contains an installed or editable copy of `package_name`."""
    candidates: list[Path] = []
    for key in ("purelib", "platlib"):
        path_str = sysconfig.get_path(key)
        if path_str:
            candidate = Path(path_str)
            if candidate not in candidates and candidate.is_dir():
                candidates.append(candidate)
    for site_dir in candidates:
        if (site_dir / package_name).exists():
            return True
        if any(site_dir.glob(f"*{package_name}*.pth")):
            return True
    return False


def _uv_sync_env(env_dir: Path) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in _SYNC_ENV_OVERRIDES
    }
    env["UV_PROJECT_ENVIRONMENT"] = str(env_dir)
    return env


def _target_sync_command(target: Path, *, check_only: bool = False) -> list[str]:
    manifest = tomllib.loads((target / "pyproject.toml").read_text())
    command = [
        "uv",
        "sync",
        "--quiet",
        "--project",
        str(target),
        "--python",
        sys.executable,
        "--no-default-groups",
        "--no-install-project",
    ]
    if (target / "uv.lock").is_file():
        command.append("--locked")
    if "dependency-groups" in manifest and "dev" in manifest["dependency-groups"]:
        command.extend(["--group", "dev"])
    elif (
        "optional-dependencies" in manifest["project"]
        and "dev" in manifest["project"]["optional-dependencies"]
    ):
        command.extend(["--extra", "dev"])
    if check_only:
        command.extend(["--check", "--offline"])
    return command


def _can_reuse_current_interpreter(root: Path, target: Path) -> bool:
    """Reuse sys.executable only when its isolated venv matches target's uv.lock."""
    prefix = Path(sys.prefix).resolve()
    if prefix == Path(sys.base_prefix).resolve():
        return False
    pyvenv_cfg = prefix / "pyvenv.cfg"
    if not pyvenv_cfg.is_file():
        return False
    for line in pyvenv_cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
        key, sep, value = line.partition("=")
        if (
            sep
            and key.strip().lower() == "include-system-site-packages"
            and value.strip().lower() == "true"
        ):
            return False
    if _site_packages_has_project("puxle"):
        return False
    if _editable_search_paths(Path(sys.executable)):
        return False
    for filename in ("pyproject.toml", "uv.lock"):
        root_file = root / filename
        target_file = target / filename
        if not root_file.is_file() or not target_file.is_file():
            return False
        if root_file.read_bytes() != target_file.read_bytes():
            return False
    try:
        result = subprocess.run(
            _target_sync_command(target, check_only=True),
            cwd=target,
            env=_uv_sync_env(prefix),
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, tomllib.TOMLDecodeError, KeyError):
        return False
    return result.returncode == 0


def target_interpreter(target: Path) -> Path:
    command = _target_sync_command(target, check_only=False)
    if (target / "uv.lock").is_file():
        print("Target dependencies: using the target revision's uv.lock", flush=True)
    else:
        print(
            "Target has no uv.lock; resolving its dependency declarations", flush=True
        )
    subprocess.run(
        command,
        cwd=target,
        env=_uv_sync_env(target / ".venv"),
        check=True,
    )
    return target / ".venv" / "bin" / "python"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main", help="PR target revision")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    base = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{args.base}^{{commit}}"],
        cwd=root,
        text=True,
    ).strip()
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    print(f"ty {version('ty')} | target={base} | head={head}")
    with TemporaryDirectory(prefix="ty-pr-") as directory:
        target = Path(directory) / "target"
        target.mkdir()
        archive = subprocess.check_output(["git", "archive", base], cwd=root)
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            source.extractall(target, filter="data")
        # Keep the checker/config fixed while loading each revision's dependencies.
        (target / "ty.toml").write_bytes((root / "ty.toml").read_bytes())
        if _can_reuse_current_interpreter(root, target):
            print(
                "Target dependencies: reusing current interpreter (manifest/lock unchanged)",
                flush=True,
            )
            base_interpreter = Path(sys.executable)
        else:
            base_interpreter = target_interpreter(target)
        previous = check(target, base_interpreter)
        current = check(root, Path(sys.executable))
    renamed = subprocess.check_output(
        [
            "git",
            "diff",
            "--name-status",
            "-z",
            "--find-renames",
            "--diff-filter=R",
            base,
            head,
        ],
        cwd=root,
        text=True,
    ).split("\0")[:-1]
    paths = dict(zip(renamed[1::3], renamed[2::3], strict=True))
    for error in previous:
        if error["path"] in paths:
            error["path"] = paths[error["path"]]
    # Count identical diagnostics: line movement is harmless, additional copies are new.
    remaining = Counter(
        (error["path"], error["name"], error["description"], error["severity"])
        for error in previous
    )
    for error in current:
        key = (error["path"], error["name"], error["description"], error["severity"])
        if remaining[key] > 0:
            error["baselined"] = True
            remaining[key] -= 1
    new = [
        error
        for error in current
        if not error["baselined"] and error["severity"] == "error"
    ]
    for error in current:
        label = "EXISTING" if error["baselined"] else "NEW"
        print(
            f"{label} {error['path']}:{error['line']}:{error['column']} "
            f"[{error['name']}] {error['description']}"
        )
    print(
        f"Diagnostics: target={len(previous)}, current={len(current)}, new={len(new)}"
    )
    print(f"New diagnostics gate: {'FAIL' if new else 'PASS'}")
    print(f"Full type check: {'FAIL' if current else 'PASS'}")
    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())
