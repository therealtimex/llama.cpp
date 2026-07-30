#!/usr/bin/env python3
"""Validate Mach-O compatibility for a packaged macOS llama-server runtime."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from runtime_packaging import (  # noqa: E402
    assert_safe_zip_entries,
    validate_runtime_zip,
)


DEFAULT_FORBIDDEN_SYMBOLS = ("_posix_spawn_file_actions_addchdir",)
DEFAULT_ALLOWED_ABSOLUTE_DEPENDENCY_PREFIXES = ("/System/Library/", "/usr/lib/")
VERSION_RE = re.compile(r"^\d+(?:\.\d+){0,2}$")


class MacOSRuntimeValidationError(RuntimeError):
    pass


def parse_version(value: str) -> tuple[int, int, int]:
    normalized = value.strip()
    if not VERSION_RE.fullmatch(normalized):
        raise MacOSRuntimeValidationError(
            f"invalid macOS version {value!r}; expected major[.minor[.patch]]"
        )
    parts = [int(part) for part in normalized.split(".")]
    return tuple((parts + [0, 0])[:3])  # type: ignore[return-value]


def parse_otool_deployment_targets(output: str) -> list[str]:
    targets: list[str] = []
    command = ""
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line == "cmd LC_BUILD_VERSION":
            command = "build"
            continue
        if line == "cmd LC_VERSION_MIN_MACOSX":
            command = "legacy"
            continue
        if line.startswith("cmd "):
            command = ""
            continue
        if command == "build" and line.startswith("minos "):
            targets.append(line.split(None, 1)[1])
            command = ""
        elif command == "legacy" and line.startswith("version "):
            targets.append(line.split(None, 1)[1])
            command = ""
    return targets


def parse_otool_dependencies(output: str) -> list[str]:
    dependencies: list[str] = []
    for raw_line in output.splitlines():
        if not raw_line[:1].isspace():
            continue
        fields = raw_line.split()
        if fields:
            dependencies.append(fields[0])
    return dependencies


def run_checked(command: Sequence[str]) -> str:
    try:
        result = subprocess.run(
            list(command),
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        details = ""
        if isinstance(exc, subprocess.CalledProcessError):
            details = (exc.stderr or exc.stdout or "").strip()
        suffix = f": {details}" if details else ""
        raise MacOSRuntimeValidationError(
            f"command failed: {' '.join(command)}{suffix}"
        ) from exc
    return result.stdout


def runtime_macho_candidates(runtime_dir: Path) -> list[Path]:
    server = runtime_dir / "llama-server"
    if not server.is_file():
        raise MacOSRuntimeValidationError(
            f"macOS runtime is missing llama-server: {runtime_dir}"
        )
    candidates = [server]
    candidates.extend(
        path
        for path in sorted(runtime_dir.glob("*.dylib"))
        if path.is_file() and not path.is_symlink()
    )
    return candidates


def validate_macos_runtime_dir(
    runtime_dir: Path,
    *,
    max_deployment_target: str,
    expect_arch: str,
    forbidden_symbols: Sequence[str] = DEFAULT_FORBIDDEN_SYMBOLS,
    command_runner: Callable[[Sequence[str]], str] = run_checked,
) -> list[dict[str, object]]:
    maximum = parse_version(max_deployment_target)
    records: list[dict[str, object]] = []
    for binary in runtime_macho_candidates(runtime_dir):
        architectures = command_runner(("lipo", "-archs", str(binary))).split()
        if expect_arch not in architectures:
            raise MacOSRuntimeValidationError(
                f"{binary.name} does not contain required architecture {expect_arch}: "
                f"{', '.join(architectures) or 'unknown'}"
            )

        deployment_targets = parse_otool_deployment_targets(
            command_runner(("otool", "-l", str(binary)))
        )
        if not deployment_targets:
            raise MacOSRuntimeValidationError(
                f"{binary.name} does not declare a macOS deployment target"
            )
        for target in deployment_targets:
            if parse_version(target) > maximum:
                raise MacOSRuntimeValidationError(
                    f"{binary.name} requires macOS {target}, above supported "
                    f"target {max_deployment_target}"
                )

        dependencies = parse_otool_dependencies(
            command_runner(("otool", "-L", str(binary)))
        )
        nonportable_dependencies = [
            dependency
            for dependency in dependencies
            if dependency.startswith("/")
            and not dependency.startswith(
                DEFAULT_ALLOWED_ABSOLUTE_DEPENDENCY_PREFIXES
            )
        ]
        if nonportable_dependencies:
            raise MacOSRuntimeValidationError(
                f"{binary.name} depends on non-portable absolute libraries: "
                f"{', '.join(nonportable_dependencies)}"
            )

        undefined_symbols = {
            line.split()[-1]
            for line in command_runner(("nm", "-u", str(binary))).splitlines()
            if line.split()
        }
        imported_forbidden = [
            symbol for symbol in forbidden_symbols if symbol in undefined_symbols
        ]
        if imported_forbidden:
            raise MacOSRuntimeValidationError(
                f"{binary.name} imports symbols unavailable on supported macOS: "
                f"{', '.join(imported_forbidden)}"
            )

        records.append(
            {
                "path": binary.name,
                "architectures": architectures,
                "deploymentTargets": deployment_targets,
                "dependencies": dependencies,
            }
        )
    return records


def validate_macos_runtime_zip(
    zip_path: Path,
    *,
    max_deployment_target: str,
    expect_arch: str,
    forbidden_symbols: Sequence[str] = DEFAULT_FORBIDDEN_SYMBOLS,
) -> list[dict[str, object]]:
    archive_result = validate_runtime_zip(
        zip_path,
        expect_platform="darwin",
        expect_arch=expect_arch,
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        with zipfile.ZipFile(zip_path, "r") as runtime_zip:
            assert_safe_zip_entries(runtime_zip.namelist())
            runtime_zip.extractall(root)
        runtime_dir = (root / archive_result.binary_path).parent
        return validate_macos_runtime_dir(
            runtime_dir,
            max_deployment_target=max_deployment_target,
            expect_arch=expect_arch,
            forbidden_symbols=forbidden_symbols,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True, help="Packaged llama-server runtime ZIP")
    parser.add_argument(
        "--max-deployment-target",
        required=True,
        help="Highest permitted Mach-O deployment target, e.g. 15.0",
    )
    parser.add_argument("--expect-arch", default="arm64")
    parser.add_argument(
        "--forbid-symbol",
        action="append",
        default=[],
        help="Reject an imported symbol (repeatable)",
    )
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    forbidden_symbols = tuple(args.forbid_symbol) or DEFAULT_FORBIDDEN_SYMBOLS
    try:
        records = validate_macos_runtime_zip(
            Path(args.zip),
            max_deployment_target=args.max_deployment_target,
            expect_arch=args.expect_arch,
            forbidden_symbols=forbidden_symbols,
        )
    except MacOSRuntimeValidationError as exc:
        raise SystemExit(f"error: {exc}") from exc

    payload = {
        "ok": True,
        "maxDeploymentTarget": args.max_deployment_target,
        "expectedArchitecture": args.expect_arch,
        "files": records,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"OK {args.zip}: {len(records)} Mach-O files target macOS "
            f"{args.max_deployment_target} or earlier"
        )


if __name__ == "__main__":
    main()
