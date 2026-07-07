# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, List


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_layer_models(path: str | Path | None = None) -> Dict[str, Any]:
    if path is None:
        path = repo_root() / "configs" / "layer_models_5_10.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["models"]


def csv_vals(vals) -> str:
    return ",".join(str(v) for v in vals)


def opt(name: str, value) -> str:
    """Return an argparse-safe --name=value token.

    This is important for comma-separated lists whose first entry is negative,
    e.g. --zb_true=-8,-3,2,... .  If we pass ["--zb_true", "-8,-3,..."],
    argparse may interpret the value as another option and exit with code 2.
    """
    return f"--{name}={value}"


def case_command(case_name: str, model: Dict[str, Any], out_h5: Path, *, nz: int, instrument_config: Path, seed: int) -> List[str]:
    root = repo_root()
    return [
        "python", "-m", "lwdem.make_synthetic_gpu_clean",
        opt("out", out_h5),
        opt("instrument_config", instrument_config),
        opt("nz", nz),
        opt("seed", seed),
        opt("rhoh_true", csv_vals(model["rhoh_true"])),
        opt("a_true", csv_vals(model["a_true"])),
        opt("zb_true", csv_vals(model["zb_true"])),
        opt("theta_true_deg", model["theta_true_deg"]),
        opt("rhoh_prior", csv_vals(model["rhoh_prior"])),
        opt("a_prior", csv_vals(model["a_prior"])),
        opt("zb_prior", csv_vals(model["zb_prior"])),
        opt("theta_prior_deg", model["theta_prior_deg"]),
        opt("write_ratio", 1),
    ]
