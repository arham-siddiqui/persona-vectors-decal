"""Configuration loading: YAML defaults + optional quick-mode overlay + CLI overrides."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_value(s: str) -> Any:
    return yaml.safe_load(s)


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """Apply `a.b.c=value` overrides (value parsed as YAML: numbers, lists, null...)."""
    cfg = copy.deepcopy(cfg)
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"Override must look like key.sub=value, got {ov!r}")
        key, val = ov.split("=", 1)
        cur = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = _parse_value(val)
    return cfg


@dataclass
class Paths:
    root: Path
    run: str

    @property
    def results(self) -> Path:
        return self.root / "results" / self.run

    @property
    def plots(self) -> Path:
        return self.root / "plots" / self.run

    @property
    def vectors(self) -> Path:
        return self.root / "vectors" / self.run

    @property
    def cache(self) -> Path:
        return self.root / "cache" / self.run

    @property
    def logs(self) -> Path:
        return self.results / "logs"

    @property
    def judge_dir(self) -> Path:
        # Judge cache and spend ledger are shared across runs (keyed by content hash).
        return self.root / "results" / "_judge"

    def exp(self, name: str) -> Path:
        p = self.results / name
        p.mkdir(parents=True, exist_ok=True)
        return p


def model_short_name(name: str) -> str:
    return name.rstrip("/").split("/")[-1].lower()


def load_config(path: str | Path | None = None, quick: bool = False, overrides: list[str] | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["mode"] = "full"
    if quick:
        with open(ROOT / "configs" / "quick.yaml") as f:
            cfg = deep_update(cfg, yaml.safe_load(f))
        cfg["mode"] = "quick"
    cfg = apply_overrides(cfg, overrides or [])
    if not cfg.get("run_name"):
        cfg["run_name"] = f"{model_short_name(cfg['model']['name'])}_{cfg['mode']}"
    return cfg


def get_paths(cfg: dict) -> Paths:
    return Paths(root=ROOT, run=cfg["run_name"])
