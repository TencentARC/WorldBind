#!/usr/bin/env python3
"""Fail if the clean inference closure regains legacy LagerNVS assembly code."""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
INFERENCE_CLOSURE = (
    ROOT / "scripts/inference/infer_helios_ucpe_diffusers.py",
    ROOT / "helios" / "repencoder",
    ROOT / "helios" / "diffusers_version",
    ROOT / "helios" / "ucpe",
)
BANNED = (
    "helios.lagernvs",
    "build_lagernvs_memory_runtime",
    "LagerNVSRuntimeConfig",
    "--lagernvs-runtime-root",
    "--lagernvs-official-base-path",
    "--lagernvs-stage1-checkpoint-path",
    "--lagernvs-stage2-checkpoint-path",
    "--lagernvs-training-initialization-path",
)


def sources():
    for value in INFERENCE_CLOSURE:
        if value.is_file():
            yield value
        else:
            yield from value.rglob("*.py")


def main() -> None:
    legacy_dir = ROOT / "helios" / "lagernvs"
    if legacy_dir.exists():
        raise SystemExit(f"legacy runtime directory must not exist: {legacy_dir}")
    violations = []
    for path in sources():
        text = path.read_text(encoding="utf-8")
        for token in BANNED:
            if token in text:
                violations.append((str(path.relative_to(ROOT)), token))
    if violations:
        raise SystemExit(f"legacy LagerNVS assembly tokens found: {violations}")
    print("clean_inference_closure_gate=true runtime=helios.repencoder")


if __name__ == "__main__":
    main()
