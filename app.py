"""Flask web app for the planetary-collision predictor.

Run:  python app.py      then open  http://127.0.0.1:5000
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import RAW_FEATURES, build_features, predict_bundle  # noqa: E402
from physics import (CLASSES, HR_VELOCITY_NOMINAL, collision_quantities,  # noqa: E402
                     outcome)

MODEL_PATH = ROOT / "models" / "collision_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

PROJECT_META = {
    "project_name": "Neurova",
    "team_name": "NEUROVA",
    "team_members": " Subhodip Khan , Rajdeep Bhattacharyya , Ankita Paul ",
    "copyright_year": 2026,
    "copyright_holder": "NEUROVA",
    "license_name": "MIT License",
    "repo_url": "https://github.com/rajdeepbhattacharyya25-pixel/neurova",
}

# (min, max) accepted for each input; aligned with UI controls
LIMITS = {
    "target_mass_me": (0.0005, 10.0),
    "mass_ratio": (0.01, 1.0),
    "target_density": (500.0, 9000.0),
    "projectile_density": (500.0, 9000.0),
    "impact_velocity_kms": (0.05, 150.0),
    "impact_angle_deg": (0.0, 90.0),
}

# Support of src/data_generator.py; inputs outside these ranges require extrapolation
TRAINING_DOMAIN = {
    "target_mass_me": (0.001, 5.0),
    "velocity_over_escape": (1.0, 10.0),
    "density_bands": ((800.0, 2000.0), (2500.0, 4500.0), (5000.0, 7800.0)),
}

DESCRIPTIONS = {
    "Perfect Merger": "The bodies combine into one; essentially all mass is retained.",
    "Partial Erosion": "A large remnant survives but some mass is ejected into space.",
    "Catastrophic Disruption": "Both bodies are shattered; the largest remnant holds under half the total mass.",
    "Hit-and-Run": "The projectile grazes the target and escapes; the target stays largely intact.",
}

app = Flask(
    __name__,
    static_folder=str(ROOT / "static"),
    static_url_path="/static",
    template_folder=str(ROOT / "templates"),
)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
app.config["TEMPLATES_AUTO_RELOAD"] = not bool(os.environ.get("VERCEL"))
_METRICS_CACHE: dict[str, object] = {"mtime_ns": None, "data": None}

if not MODEL_PATH.exists():
    raise SystemExit("Model not found. Train it first:  python src/train.py")
BUNDLE = joblib.load(MODEL_PATH)
CLF, REG = BUNDLE["classifier"], BUNDLE["regressor"]


def _in_density_bands(rho: float) -> bool:
    return any(lo <= rho <= hi for lo, hi in TRAINING_DOMAIN["density_bands"])


def _load_metrics() -> dict:
    stat = METRICS_PATH.stat()
    if _METRICS_CACHE["mtime_ns"] != stat.st_mtime_ns:
        _METRICS_CACHE["data"] = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        _METRICS_CACHE["mtime_ns"] = stat.st_mtime_ns
    return _METRICS_CACHE["data"]  # type: ignore[return-value]


def _validate_field(payload: dict, key: str) -> float:
    if key not in payload:
        raise ValueError(f"Missing field: {key}")
    raw = payload[key]
    if isinstance(raw, bool):
        raise ValueError(f"Field '{key}' must be a number")
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"Field '{key}' must be a number")
    if not np.isfinite(val):
        raise ValueError(f"Field '{key}' must be finite")
    lo, hi = LIMITS[key]
    if not lo <= val <= hi:
        raise ValueError(f"Field '{key}' must be between {lo:g} and {hi:g}")
    return val


def parse_inputs(payload: dict):
    """Validate and coerce request JSON. Returns (values, warnings)."""
    values = {key: _validate_field(payload, key) for key in RAW_FEATURES}
    warnings: list[str] = []

    q = collision_quantities(**{
        "m_target_me": values["target_mass_me"], "mass_ratio": values["mass_ratio"],
        "rho_t": values["target_density"], "rho_p": values["projectile_density"],
        "v_kms": values["impact_velocity_kms"], "theta_deg": values["impact_angle_deg"]})
    v_esc_kms = float(q["v_esc"]) / 1e3
    if values["impact_velocity_kms"] < v_esc_kms:
        clamped_v = min(v_esc_kms, LIMITS["impact_velocity_kms"][1])
        warnings.append(
            f"Impact velocity was below the mutual escape velocity ({v_esc_kms:.2f} km/s). "
            "Colliding bodies cannot be slower than this, so it was raised to that value.")
        values["impact_velocity_kms"] = clamped_v
    return values, warnings


def _collect_model_warnings(
    values: dict,
    q: dict,
    pred_label: str,
    remnant: float,
    raw_label: str | None = None,
    p10: float | None = None,
    p90: float | None = None,
) -> list[str]:
    """Flag out-of-distribution inputs and classifier/regressor boundary disagreements."""
    notes: list[str] = []
    m_lo, m_hi = TRAINING_DOMAIN["target_mass_me"]
    if not m_lo <= values["target_mass_me"] <= m_hi:
        notes.append(
            f"Target mass ({values['target_mass_me']:g} M_earth) is outside the training range "
            f"[{m_lo:g}, {m_hi:g}]; model predictions extrapolate.")

    v_ratio = float(q["v_ratio"])
    if v_ratio > TRAINING_DOMAIN["velocity_over_escape"][1]:
        notes.append(
            f"Velocity ratio v/v_esc ({v_ratio:.1f}) exceeds the training range [1, 10]; "
            "predictions may extrapolate.")

    if not (_in_density_bands(values["target_density"]) and _in_density_bands(values["projectile_density"])):
        notes.append(
            "One or both densities fall outside the three trained material bands "
            "(800-2000, 2500-4500, 5000-7800 kg/m^3).")

    regime_mismatch = (
        (pred_label == "Perfect Merger" and remnant < 0.95)
        or (pred_label == "Partial Erosion" and (remnant >= 0.95 or remnant < 0.5))
        or (pred_label == "Catastrophic Disruption" and remnant >= 0.5)
    )
    if raw_label is not None and raw_label != pred_label:
        band = f" (P10-P90: {p10 * 100:.1f}%-{p90 * 100:.1f}%)" if p10 is not None and p90 is not None else ""
        notes.append(
            f"Boundary notice: raw classifier favoured '{raw_label}' while remnant regressor "
            f"estimates {remnant * 100:.1f}%{band}; reconciled to '{pred_label}'.")
    elif regime_mismatch:
        notes.append(
            f"Boundary notice: classifier predicts '{pred_label}' while the regime-conditional regressor "
            f"estimates {remnant * 100:.1f}% largest remnant.")
    return notes


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


@app.errorhandler(HTTPException)
def handle_http_error(exc: HTTPException):
    if request.path.startswith("/api/"):
        return jsonify(error=exc.description or exc.name), exc.code or 500
    return exc


@app.errorhandler(Exception)
def handle_unexpected_error(exc: Exception):
    if request.path.startswith("/api/"):
        app.logger.exception("Unhandled API error")
        return jsonify(error="Internal server error"), 500
    raise exc


@app.get("/")
def index():
    return render_template("index.html", meta=PROJECT_META)


@app.get("/favicon.ico")
def favicon():
    return "", 204


@app.get("/api/health")
def health():
    return jsonify(status="ok", model=BUNDLE["selected_model"], trained_at=BUNDLE["trained_at"])


@app.get("/api/metrics")
def metrics():
    if not METRICS_PATH.exists():
        return jsonify(error="metrics.json not found"), 404
    try:
        return jsonify(_load_metrics())
    except (OSError, json.JSONDecodeError):
        return jsonify(error="metrics.json could not be parsed"), 500


@app.get("/api/limits")
def limits():
    return jsonify(LIMITS)


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object."), 400
    try:
        values, warnings = parse_inputs(payload)
    except ValueError as exc:
        return jsonify(error=str(exc)), 422

    row = pd.DataFrame([values])
    X = build_features(row)
    out = predict_bundle(BUNDLE, X)
    proba = out["proba"][0]
    idx = int(out["pred_idx"][0])
    raw_idx = int(out["raw_idx"][0])
    pred_label = CLASSES[idx]
    remnant = float(out["remnant"][0])
    p10, p90 = float(out["p10"][0]), float(out["p90"][0])

    q = collision_quantities(
        values["target_mass_me"], values["mass_ratio"], values["target_density"],
        values["projectile_density"], values["impact_velocity_kms"], values["impact_angle_deg"])
    ref_label, ref_frac = outcome(q)
    warnings.extend(
        _collect_model_warnings(
            values, q, pred_label, remnant, raw_label=CLASSES[raw_idx], p10=p10, p90=p90
        )
    )

    return jsonify({
        "prediction": pred_label,
        "raw_prediction": CLASSES[raw_idx],
        "description": DESCRIPTIONS[pred_label],
        "confidence": float(proba[idx]),
        "probabilities": {CLASSES[i]: float(p) for i, p in enumerate(proba)},
        "largest_remnant_fraction": remnant,
        "remnant_p10": p10,
        "remnant_p90": p90,
        "remnant_interval": {"p10": p10, "p50": remnant, "p90": p90},
        "physics_reference": CLASSES[int(np.ravel(ref_label)[0])],
        "physics_remnant_fraction": float(np.ravel(ref_frac)[0]),
        "derived": {
            "escape_velocity_kms": float(q["v_esc"]) / 1e3,
            "velocity_over_escape": float(q["v_ratio"]),
            "impact_parameter": float(q["impact_parameter"]),
            "critical_impact_parameter": float(q["b_crit"]),
            "interacting_fraction": float(q["alpha"]),
            "energy_ratio_q_over_qstar": float(q["q_ratio"]),
            "target_radius_km": float(q["r_target"]) / 1e3,
            "projectile_radius_km": float(q["r_projectile"]) / 1e3,
            "total_mass_earth": float(q["m_total"]) / 5.972e24,
        },
        "inputs_used": values,
        "warnings": warnings,
    })


@app.post("/api/phase_space")
def phase_space():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object."), 400
    body_keys = ("target_mass_me", "mass_ratio", "target_density", "projectile_density")
    try:
        body = {k: _validate_field(payload, k) for k in body_keys}
        raw_vmax = payload.get("v_max_ratio", 10.0)
        if isinstance(raw_vmax, bool):
            raise ValueError("Field 'v_max_ratio' must be a number")
        v_max_ratio = float(raw_vmax)
        if not np.isfinite(v_max_ratio) or not 2.0 <= v_max_ratio <= 200.0:
            raise ValueError("Field 'v_max_ratio' must be between 2 and 200")
    except (TypeError, ValueError) as exc:
        return jsonify(error=str(exc)), 422

    q0 = collision_quantities(
        body["target_mass_me"], body["mass_ratio"],
        body["target_density"], body["projectile_density"],
        1.0, 0.0,
    )
    v_esc_kms = float(q0["v_esc"]) / 1e3
    b_crit = float(q0["b_crit"])

    nb, nv = 44, 32
    b_vals = np.linspace(0.0, 0.999, nb)
    v_ratios = np.geomspace(1.0, v_max_ratio, nv)
    bb, vv = np.meshgrid(b_vals, v_ratios)
    thetas = np.degrees(np.arcsin(bb.ravel()))
    vels = vv.ravel() * v_esc_kms

    grid_df = pd.DataFrame({
        "target_mass_me": np.full(nb * nv, body["target_mass_me"]),
        "mass_ratio": np.full(nb * nv, body["mass_ratio"]),
        "target_density": np.full(nb * nv, body["target_density"]),
        "projectile_density": np.full(nb * nv, body["projectile_density"]),
        "impact_velocity_kms": vels,
        "impact_angle_deg": thetas,
    })
    out = predict_bundle(BUNDLE, build_features(grid_df), include_quantiles=False)
    grid = out["pred_idx"].reshape(nv, nb).tolist()

    return jsonify({
        "b_values": b_vals.tolist(),
        "v_ratios": v_ratios.tolist(),
        "grid": grid,
        "b_crit": b_crit,
        "hr_velocity": HR_VELOCITY_NOMINAL,
        "v_esc_kms": v_esc_kms,
    })


def _is_port_available(host: str, port: int) -> bool:
    """Return True if (host, port) can be bound exclusively right now."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    bind_host = host or "127.0.0.1"
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((bind_host, port))
            return True
        except OSError:
            return False


def _resolve_port(host: str, preferred_port: int, allow_fallback: bool, max_offsets: int = 50) -> int:
    """Use preferred_port when free, or fall back to the next open local port."""
    if os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        return preferred_port
    if _is_port_available(host, preferred_port):
        return preferred_port
    if not allow_fallback:
        raise SystemExit(
            f"Port {preferred_port} on {host} is already in use. "
            "Pass --port <free_port> or omit --port to auto-select an open port."
        )
    for offset in range(1, max_offsets + 1):
        candidate = preferred_port + offset
        if candidate <= 65535 and _is_port_available(host, candidate):
            print(f"Port {preferred_port} is already in use; switching to http://{host}:{candidate}")
            return candidate
    raise SystemExit(f"No available ports found in range {preferred_port}-{preferred_port + max_offsets}.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run Neurova web server.")
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=None, help="Explicit port (auto-falls back from 5000 if omitted)")
    ap.add_argument("--dev", action="store_true", help="Use Flask development server with reloader")
    args = ap.parse_args()

    env_port = os.environ.get("PORT")
    explicit_port = args.port is not None or env_port is not None
    requested_port = args.port if args.port is not None else int(env_port or "5000")
    port = _resolve_port(args.host, requested_port, allow_fallback=not explicit_port)

    dev_mode = args.dev or os.environ.get("FLASK_DEBUG", "0").lower() in {"1", "true", "yes"}
    if dev_mode:
        app.run(host=args.host, port=port, debug=True)
    else:
        from waitress import serve

        print(f"Serving Neurova (Waitress WSGI) on http://{args.host}:{port}")
        serve(app, host=args.host, port=port, threads=4)
