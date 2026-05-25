"""
python3 chain_prediction_pipeline_v2.py \
  --data-dir data/Co-ordinates3 \
  --out-dir outputs_chain_pred_v2 \
  --val-patients 1 2 3 4 5 6
"""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

LEVEL_ORDER = (
    ["T1","T2","T3","T4","T5","T6","T7","T8","T9","T10","T11","T12"]
    + ["L1","L2","L3","L4","L5","S1","S2"]
)

CORNERS = ["lp", "la", "ra", "rp"]

COLUMN_MAP = {
    "AL": "la",
    "AR": "ra",
    "PL": "lp",
    "PR": "rp",
}

TARGETS = [
    "delta_rel_rot_x",
    "delta_rel_rot_y",
    "delta_rel_rot_z",
    "delta_rel_tx",
    "delta_rel_ty",
    "delta_rel_tz",
]

COLUMN_DELTA_TARGETS = [
    "delta_AL_length",
    "delta_AR_length",
    "delta_PL_length",
    "delta_PR_length",
]

FEATURE_COLS = [
    "upper_level_index",
    "lower_level_index",
    "pre_rel_rot_x",
    "pre_rel_rot_y",
    "pre_rel_rot_z",
    "pre_rel_tx",
    "pre_rel_ty",
    "pre_rel_tz",
    "pre_centroid_dist",
    "pre_w_post_upper",
    "pre_w_ant_upper",
    "pre_d_left_upper",
    "pre_d_right_upper",
    "pre_w_post_lower",
    "pre_w_ant_lower",
    "pre_d_left_lower",
    "pre_d_right_lower",
    "pre_coronal_upper",
    "pre_coronal_lower",
    "pre_axial_upper",
    "pre_axial_lower",
    "pre_sagittal_upper",
    "pre_sagittal_lower",
    "pre_delta_coronal",
    "pre_delta_axial",
    "pre_delta_sagittal",
    "is_thoracic_segment",
    "is_lumbar_segment",
    "is_tl_junction_segment",
    "pre_coronal_axial_upper",
    "pre_coronal_axial_lower",
    "pre_coronal_sagittal_upper",
    "pre_coronal_sagittal_lower",
    "pre_axial_sagittal_upper",
    "pre_axial_sagittal_lower",
    "pre_combined_tilt_upper",
    "pre_combined_tilt_lower",
    "pre_3d_deformity_upper",
    "pre_3d_deformity_lower",
    "pre_AL_length",
    "pre_AR_length",
    "pre_PL_length",
    "pre_PR_length",
    "pre_anterior_mean",
    "pre_posterior_mean",
    "pre_left_mean",
    "pre_right_mean",
    "pre_AP_diff",
    "pre_LR_diff",
    "pre_AP_ratio",
    "pre_LR_ratio",
    "pre_diag_AL_minus_PR",
    "pre_diag_AR_minus_PL",
    "pre_column_length_std",
    "pre_column_length_range",
]

REGIME_FEATURE_COLS = [
    "pre_spline_left_anterior",
    "pre_spline_right_anterior",
    "pre_spline_left_posterior",
    "pre_spline_right_posterior",
    "pre_spline_anterior_mean",
    "pre_spline_posterior_mean",
    "pre_spline_left_mean",
    "pre_spline_right_mean",
    "pre_spline_anterior_minus_posterior",
    "pre_spline_left_minus_right",
    "pre_spline_anterior_posterior_ratio",
    "pre_spline_left_right_ratio",
    "pre_spline_anterior_asymmetry",
    "pre_spline_posterior_asymmetry",
    "pre_plumb_r",
    "pre_plumb_a",
    "pre_plumb_s",
    "pre_plumb_3d_length",
    "pre_plumb_rs_coronal_offset",
    "pre_plumb_as_sagittal_offset",
    "pre_plumb_horizontal_offset",
    "pre_plumb_r_per_s",
    "pre_plumb_a_per_s",
    "pre_chain_centroid_length",
    "pre_chain_to_plumb_length_ratio",
]

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def level_index(lvl: str) -> int:
    try:
        return LEVEL_ORDER.index(str(lvl).strip().upper())
    except ValueError:
        return 99


def normalise(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def axis_wrap_deg(x: float) -> float:
    if pd.isna(x):
        return np.nan
    return float((x + 90.0) % 180.0 - 90.0)


def axis_diff_deg(a: float, b: float) -> float:
    return axis_wrap_deg(a - b)


def rotvec_from_R(Rm: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(Rm).as_rotvec()


def R_from_rotvec(rv: np.ndarray) -> np.ndarray:
    return Rotation.from_rotvec(rv).as_matrix()


def choose_anchor_level(levels: list) -> str:
    available = set(levels)
    if "S2" in available:
        return "S2"
    if "S1" in available:
        return "S1"
    return sorted(levels, key=level_index)[-1]


def rel_transform(lower: dict, upper: dict):
    R_rel = lower["R"].T @ upper["R"]
    t_rel = lower["R"].T @ (upper["centroid"] - lower["centroid"])
    return R_rel, t_rel


def rigid_offsets(v: dict) -> dict:
    return {k: v["R"].T @ (v[k] - v["centroid"]) for k in CORNERS}


# ─────────────────────────────────────────────────────────────────────────────
# Data loading 
# ─────────────────────────────────────────────────────────────────────────────

def find_coord_files(data_dir: Path, patient_id: int, timepoint: str, debug: bool = True) -> dict:
    base_folder = None
    for candidate in [
        data_dir / f"ID {patient_id}" / timepoint,
        data_dir / f"ID_{patient_id}" / timepoint,
        data_dir / str(patient_id) / timepoint,
    ]:
        if candidate.exists():
            base_folder = candidate
            break

    if base_folder is None:
        if debug:
            print(f"[P{patient_id} {timepoint}] No folder found")
        return {k: None for k in ["lp", "la", "rp", "ra"]}

    search_folders = []

    if timepoint.lower().replace("-", " ") in ["pre op", "preop"]:
        spline_checked = base_folder / "Spline Check - Resolved"
        if spline_checked.exists() and spline_checked.is_dir():
            search_folders.append(spline_checked)

    search_folders.append(base_folder)
    search_folders.extend([
        p for p in base_folder.iterdir()
        if p.is_dir() and p.name != "Spline Check - Resolved"
    ])

    all_csvs = []
    chosen_folder = None

    for folder in search_folders:
        csvs = [
            f for f in folder.glob("*.csv")
            if "info" not in f.name.lower()
            and "screw_info" not in f.name.lower()
        ]
        if csvs:
            all_csvs = csvs
            chosen_folder = folder
            break

    if debug:
        print(f"\n[P{patient_id} {timepoint}]")
        print(f"  Base folder:   {base_folder}")
        print(f"  Chosen folder: {chosen_folder}")
        print(f"  CSVs found:    {len(all_csvs)}")
        for f in all_csvs:
            print(f"    - {f.name}")

    result = {}
    for key, side, pos in [
        ("lp", "left", "posterior"),
        ("la", "left", "anterior"),
        ("rp", "right", "posterior"),
        ("ra", "right", "anterior"),
    ]:
        matches = [
            f for f in all_csvs
            if side in f.name.lower()
            and pos in f.name.lower()
            and not (side == "left" and "right" in f.name.lower())
            and not (side == "right" and "left" in f.name.lower())
        ]
        result[key] = matches[0] if matches else None

    if debug:
        print("  Matched files:")
        for k, v in result.items():
            print(f"    {k}: {v.name if v else None}")

    return result

def load_coord_csv(path: Optional[Path], key: str) -> pd.DataFrame:
    cols = ["level", f"{key}_r", f"{key}_a", f"{key}_s"]
    if path is None or not path.exists():
        return pd.DataFrame(columns=cols)

    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame(columns=cols)

    df.columns = df.columns.str.strip().str.lower()
    label_col = next((c for c in df.columns if "label" in c), None)

    if label_col is None or not all(c in df.columns for c in ["r", "a", "s"]):
        return pd.DataFrame(columns=cols)

    def parse_level(label):
        m = re.search(r"(T\d+|L\d+|S\d+)", str(label), re.IGNORECASE)
        return m.group(1).upper() if m else None

    df["level"] = df[label_col].apply(parse_level)
    df = df.dropna(subset=["level"])
    return (
        df[["level", "r", "a", "s"]]
        .rename(columns={"r": f"{key}_r", "a": f"{key}_a", "s": f"{key}_s"})
        .drop_duplicates(subset=["level"])
        .reset_index(drop=True)
    )


def load_timepoint_verts(data_dir: Path, patient_id: int, timepoint: str) -> list:
    files = find_coord_files(data_dir, patient_id, timepoint)
    frames = {k: load_coord_csv(files[k], k) for k in ["lp", "la", "rp", "ra"]}

    merged = frames["lp"]
    for k in ["la", "rp", "ra"]:
        if not frames[k].empty:
            merged = merged.merge(frames[k], on="level", how="inner")

    if merged.empty or len(merged) < 2:
        return []

    merged["level_index"] = merged["level"].apply(level_index)
    merged = merged.sort_values("level_index").reset_index(drop=True)

    verts = []
    for _, row in merged.iterrows():
        def pt(prefix):
            return np.array([row[f"{prefix}_r"], row[f"{prefix}_a"], row[f"{prefix}_s"]], dtype=float)

        lp, la, rp, ra = pt("lp"), pt("la"), pt("rp"), pt("ra")
        centroid = (lp + la + rp + ra) / 4.0

        x_ax = normalise(lp - rp)
        y_raw = ((la - lp) + (ra - rp)) / 2.0
        y_ax = normalise(y_raw - np.dot(y_raw, x_ax) * x_ax)
        z_ax = normalise(np.cross(x_ax, y_ax))

        R = np.column_stack([x_ax, y_ax, z_ax])
        if np.linalg.det(R) < 0:
            z_ax = -z_ax
            R = np.column_stack([x_ax, y_ax, z_ax])

        post_conn = rp - lp
        cor_raw = float(np.degrees(np.arctan2(post_conn[2], post_conn[0])))
        coronal = axis_wrap_deg(cor_raw)

        x_proj = np.array([x_ax[0], x_ax[1], 0.0])
        x_ref = np.array([-1.0, 0.0, 0.0])
        cos_ang = np.clip(np.dot(normalise(x_proj), x_ref), -1.0, 1.0)
        axial = float(np.degrees(np.arccos(cos_ang)))
        if x_ax[1] > 0:
            axial = -axial
        axial = axis_wrap_deg(axial)

        screw_left = la - lp
        screw_right = ra - rp
        sag_left = float(np.degrees(np.arctan2(screw_left[2], screw_left[1])))
        sag_right = float(np.degrees(np.arctan2(screw_right[2], screw_right[1])))
        sagittal = axis_wrap_deg(float(np.nanmean([sag_left, sag_right])))

        verts.append({
            "level": row["level"],
            "level_index": int(row["level_index"]),
            "centroid": centroid,
            "lp": lp, "la": la, "ra": ra, "rp": rp,
            "R": R,
            "x_axis": x_ax, "y_axis": y_ax, "z_axis": z_ax,
            "coronal": coronal, "axial": axial, "sagittal": sagittal,
            "w_post": float(np.linalg.norm(rp - lp)),
            "w_ant": float(np.linalg.norm(ra - la)),
            "d_left": float(np.linalg.norm(la - lp)),
            "d_right": float(np.linalg.norm(ra - rp)),
        })

    return sorted(verts, key=lambda v: v["level_index"])


# ─────────────────────────────────────────────────────────────────────────────
# Spline / plumbline features? Not sure if this will work
# ─────────────────────────────────────────────────────────────────────────────

def read_spline_length_file(path: Optional[Path]) -> float:
    if path is None or not path.exists():
        return np.nan
    try:
        text = path.read_text(errors="ignore")
    except Exception:
        return np.nan
    m = re.search(r"Spline\s+length\s*:\s*([-+]?\d*\.?\d+)", text, re.IGNORECASE)
    if m:
        return float(m.group(1))
    nums = re.findall(r"[-+]?\d*\.?\d+", text)
    return float(nums[0]) if nums else np.nan


def find_spline_length_files(data_dir: Path, patient_id: int, timepoint: str) -> dict:
    folder = None
    for candidate in [
        data_dir / f"ID {patient_id}" / timepoint,
        data_dir / f"ID_{patient_id}" / timepoint,
        data_dir / str(patient_id) / timepoint,
    ]:
        if candidate.exists():
            folder = candidate
            break

    if folder is None:
        return {k: None for k in ["left_anterior", "right_anterior", "left_posterior", "right_posterior"]}

    txts = list(folder.glob("*.txt")) + list(folder.glob("*/*.txt"))
    result = {}
    for key, side, pos in [
        ("left_anterior", "left", "anterior"),
        ("right_anterior", "right", "anterior"),
        ("left_posterior", "left", "posterior"),
        ("right_posterior", "right", "posterior"),
    ]:
        matches = [
            f for f in txts
            if "spline" in f.name.lower()
            and side in f.name.lower()
            and pos in f.name.lower()
            and not (side == "left" and "right" in f.name.lower())
            and not (side == "right" and "left" in f.name.lower())
        ]
        result[key] = matches[0] if matches else None
    return result


def load_spline_lengths(data_dir: Path, patient_id: int, timepoint: str) -> dict:
    files = find_spline_length_files(data_dir, patient_id, timepoint)
    return {k: read_spline_length_file(v) for k, v in files.items()}


def compute_spline_features(lengths: dict, prefix: str) -> dict:
    la = lengths.get("left_anterior", np.nan)
    ra = lengths.get("right_anterior", np.nan)
    lp = lengths.get("left_posterior", np.nan)
    rp = lengths.get("right_posterior", np.nan)
    anterior_mean = np.nanmean([la, ra])
    posterior_mean = np.nanmean([lp, rp])
    left_mean = np.nanmean([la, lp])
    right_mean = np.nanmean([ra, rp])
    return {
        f"{prefix}_spline_left_anterior": la,
        f"{prefix}_spline_right_anterior": ra,
        f"{prefix}_spline_left_posterior": lp,
        f"{prefix}_spline_right_posterior": rp,
        f"{prefix}_spline_anterior_mean": anterior_mean,
        f"{prefix}_spline_posterior_mean": posterior_mean,
        f"{prefix}_spline_left_mean": left_mean,
        f"{prefix}_spline_right_mean": right_mean,
        f"{prefix}_spline_anterior_minus_posterior": anterior_mean - posterior_mean,
        f"{prefix}_spline_left_minus_right": left_mean - right_mean,
        f"{prefix}_spline_anterior_posterior_ratio": anterior_mean / posterior_mean if posterior_mean and not np.isnan(posterior_mean) else np.nan,
        f"{prefix}_spline_left_right_ratio": left_mean / right_mean if right_mean and not np.isnan(right_mean) else np.nan,
        f"{prefix}_spline_anterior_asymmetry": la - ra,
        f"{prefix}_spline_posterior_asymmetry": lp - rp,
    }


def compute_plumbline_features(verts: list, prefix: str) -> dict:
    if len(verts) < 2:
        return {}
    vdict = {v["level"]: v for v in verts}
    levels = [v["level"] for v in verts]
    anchor_level = choose_anchor_level(levels)
    cranial_level = sorted(levels, key=level_index)[0]
    caudal = vdict[anchor_level]["centroid"]
    cranial = vdict[cranial_level]["centroid"]
    vec = cranial - caudal
    r, a, s = float(vec[0]), float(vec[1]), float(vec[2])
    length_3d = float(np.linalg.norm(vec))
    horizontal = float(np.linalg.norm(vec[:2]))
    chain_len = float(np.sum([
        np.linalg.norm(verts[i + 1]["centroid"] - verts[i]["centroid"])
        for i in range(len(verts) - 1)
    ]))
    return {
        f"{prefix}_plumb_r": r,
        f"{prefix}_plumb_a": a,
        f"{prefix}_plumb_s": s,
        f"{prefix}_plumb_3d_length": length_3d,
        f"{prefix}_plumb_rs_coronal_offset": abs(r),
        f"{prefix}_plumb_as_sagittal_offset": abs(a),
        f"{prefix}_plumb_horizontal_offset": horizontal,
        f"{prefix}_plumb_r_per_s": r / s if abs(s) > 1e-9 else np.nan,
        f"{prefix}_plumb_a_per_s": a / s if abs(s) > 1e-9 else np.nan,
        f"{prefix}_chain_centroid_length": chain_len,
        f"{prefix}_chain_to_plumb_length_ratio": chain_len / length_3d if length_3d > 1e-9 else np.nan,
    }


def patient_global_features(data_dir: Path, patient_id: int, pre_verts: list) -> dict:
    out = {}
    out.update(compute_spline_features(load_spline_lengths(data_dir, patient_id, "Pre Op"), "pre"))
    out.update(compute_plumbline_features(pre_verts, "pre"))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Segment column lengths 
# ─────────────────────────────────────────────────────────────────────────────

def segment_column_lengths(upper: dict, lower: dict) -> dict:
    out = {}
    for col_name, corner in COLUMN_MAP.items():
        out[f"{col_name}_length"] = float(np.linalg.norm(lower[corner] - upper[corner]))
    out["anterior_mean"] = float(np.nanmean([out["AL_length"], out["AR_length"]]))
    out["posterior_mean"] = float(np.nanmean([out["PL_length"], out["PR_length"]]))
    out["left_mean"] = float(np.nanmean([out["AL_length"], out["PL_length"]]))
    out["right_mean"] = float(np.nanmean([out["AR_length"], out["PR_length"]]))
    out["AP_diff"] = out["anterior_mean"] - out["posterior_mean"]
    out["LR_diff"] = out["left_mean"] - out["right_mean"]
    out["AP_ratio"] = out["anterior_mean"] / out["posterior_mean"] if abs(out["posterior_mean"]) > 1e-9 else np.nan
    out["LR_ratio"] = out["left_mean"] / out["right_mean"] if abs(out["right_mean"]) > 1e-9 else np.nan
    out["diag_AL_minus_PR"] = out["AL_length"] - out["PR_length"]
    out["diag_AR_minus_PL"] = out["AR_length"] - out["PL_length"]
    vals = np.array([out["AL_length"], out["AR_length"], out["PL_length"], out["PR_length"]], dtype=float)
    out["column_length_std"] = float(np.nanstd(vals))
    out["column_length_range"] = float(np.nanmax(vals) - np.nanmin(vals))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Region-specific interaction terms
# ─────────────────────────────────────────────────────────────────────────────

def add_region_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add interaction features between coronal/axial/sagittal angles and region
    indicators.  These capture region-specific correction mechanics (e.g. thoracic
    coronal correction behaves differently from lumbar).
    """
    df = df.copy()
    for plane in ["coronal", "axial", "sagittal"]:
        for side in ["upper", "lower"]:
            col = f"pre_{plane}_{side}"
            if col in df.columns:
                for region in ["is_thoracic_segment", "is_lumbar_segment", "is_tl_junction_segment"]:
                    if region in df.columns:
                        tag = region.replace("is_", "").replace("_segment", "")
                        df[f"{col}_x_{tag}"] = df[col] * df[region]
        delta_col = f"pre_delta_{plane}"
        if delta_col in df.columns:
            for region in ["is_thoracic_segment", "is_lumbar_segment", "is_tl_junction_segment"]:
                if region in df.columns:
                    tag = region.replace("is_", "").replace("_segment", "")
                    df[f"{delta_col}_x_{tag}"] = df[delta_col] * df[region]
    return df


REGION_INTERACTION_COLS: list[str] = []  # populated lazily after first call


# ─────────────────────────────────────────────────────────────────────────────
# Inter-segment continuity features
# ─────────────────────────────────────────────────────────────────────────────

def add_intersegment_continuity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each segment row, attach pre-op column lengths from the adjacent segments
    (one above and one below in the spine) and compute first-order gradients.

    The join is done on (patient_id, upper_level_index) by matching the
    lower_level of the segment above and the upper_level of the segment below.
    """
    df = df.copy()

    col_feats = ["pre_AL_length", "pre_AR_length", "pre_PL_length", "pre_PR_length"]
    available = [c for c in col_feats if c in df.columns]

    if not available:
        return df

    # Build a lookup: (patient_id, upper_level_index) -> column lengths
    seg_lookup = df.set_index(["patient_id", "upper_level_index"])[available].to_dict("index")

    above_rows = []
    below_rows = []

    for _, row in df.iterrows():
        pid = row["patient_id"]
        ul_idx = int(row["upper_level_index"])
        ll_idx = int(row["lower_level_index"])

        # Segment above: lower_level_index == ul_idx - 1 (upper_level_index == ul_idx - 2)
        # We key on (pid, upper_level_index) so the segment above has upper_level_index = ul_idx - 1
        above = seg_lookup.get((pid, ul_idx - 1), {})
        below = seg_lookup.get((pid, ll_idx), {})   # segment below has upper_level_index == our lower_level_index

        above_rows.append({f"above_{c}": above.get(c, np.nan) for c in available})
        below_rows.append({f"below_{c}": below.get(c, np.nan) for c in available})

    above_df = pd.DataFrame(above_rows, index=df.index)
    below_df = pd.DataFrame(below_rows, index=df.index)

    df = pd.concat([df, above_df, below_df], axis=1)

    # Gradients: change in column length from the segment above/below to current
    for c in available:
        df[f"grad_above_{c}"] = df[c] - df[f"above_{c}"]
        df[f"grad_below_{c}"] = df[c] - df[f"below_{c}"]

    return df


def get_intersegment_cols(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c.startswith("above_pre_") or c.startswith("below_pre_") or c.startswith("grad_above_") or c.startswith("grad_below_")]


# ─────────────────────────────────────────────────────────────────────────────
# Patient similarity weighting 
# ─────────────────────────────────────────────────────────────────────────────

def compute_patient_similarity_weights(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    regime_cols: list,
    bandwidth: float = 1.0,
    min_weight: float = 0.15,
) -> np.ndarray:
    available = [
        c for c in regime_cols
        if c in train_df.columns and c in test_df.columns
        and pd.to_numeric(train_df[c], errors="coerce").notna().sum() >= 3
    ]
    if len(available) < 3:
        return np.ones(len(train_df), dtype=float)

    train_patient = train_df.groupby("patient_id")[available].first()
    test_vec = test_df[available].iloc[0:1]
    combined = pd.concat([train_patient, test_vec], axis=0)

    imp = SimpleImputer(strategy="median")
    X = imp.fit_transform(combined.to_numpy(dtype=float))
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train = X[:-1]
    x_test = X[-1]
    distances = np.linalg.norm(X_train - x_test, axis=1)

    sigma = np.nanmedian(distances)
    if not np.isfinite(sigma) or sigma < 1e-9:
        sigma = 1.0

    weights_by_patient = np.exp(-(distances ** 2) / (2 * (bandwidth * sigma) ** 2))
    weights_by_patient = np.maximum(weights_by_patient, min_weight)
    patient_to_weight = {int(pid): float(w) for pid, w in zip(train_patient.index, weights_by_patient)}
    return train_df["patient_id"].map(patient_to_weight).fillna(1.0).to_numpy(dtype=float)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset builder
# ─────────────────────────────────────────────────────────────────────────────

def build_chain_rows(
    patient_id: int,
    pre: list,
    post: list,
    global_features: Optional[dict] = None,
) -> list:
    pre_dict = {v["level"]: v for v in pre}
    post_dict = {v["level"]: v for v in post}
    global_features = global_features or {}

    common = [lvl for lvl in LEVEL_ORDER if lvl in pre_dict]
    rows = []

    for upper_lvl, lower_lvl in zip(common[:-1], common[1:]):
        upper_pre = pre_dict[upper_lvl]
        lower_pre = pre_dict[lower_lvl]

        R_pre, t_pre = rel_transform(lower_pre, upper_pre)
        rv_pre = rotvec_from_R(R_pre)
        dist_pre = float(np.linalg.norm(upper_pre["centroid"] - lower_pre["centroid"]))

        row = {
            "patient_id": patient_id,
            "upper_level": upper_lvl,
            "lower_level": lower_lvl,
            "upper_level_index": level_index(upper_lvl),
            "lower_level_index": level_index(lower_lvl),
            "pre_rel_rot_x": rv_pre[0],
            "pre_rel_rot_y": rv_pre[1],
            "pre_rel_rot_z": rv_pre[2],
            "pre_rel_tx": t_pre[0],
            "pre_rel_ty": t_pre[1],
            "pre_rel_tz": t_pre[2],
            "pre_centroid_dist": dist_pre,
            "pre_w_post_upper": upper_pre["w_post"],
            "pre_w_ant_upper": upper_pre["w_ant"],
            "pre_d_left_upper": upper_pre["d_left"],
            "pre_d_right_upper": upper_pre["d_right"],
            "pre_w_post_lower": lower_pre["w_post"],
            "pre_w_ant_lower": lower_pre["w_ant"],
            "pre_d_left_lower": lower_pre["d_left"],
            "pre_d_right_lower": lower_pre["d_right"],
            "pre_coronal_upper": upper_pre["coronal"],
            "pre_coronal_lower": lower_pre["coronal"],
            "pre_axial_upper": upper_pre["axial"],
            "pre_axial_lower": lower_pre["axial"],
            "pre_sagittal_upper": upper_pre["sagittal"],
            "pre_sagittal_lower": lower_pre["sagittal"],
            "pre_delta_coronal": axis_diff_deg(upper_pre["coronal"], lower_pre["coronal"]),
            "pre_delta_axial": axis_diff_deg(upper_pre["axial"], lower_pre["axial"]),
            "pre_delta_sagittal": axis_diff_deg(upper_pre["sagittal"], lower_pre["sagittal"]),
            "pre_coronal_axial_upper": upper_pre["coronal"] * upper_pre["axial"],
            "pre_coronal_axial_lower": lower_pre["coronal"] * lower_pre["axial"],
            "pre_coronal_sagittal_upper": upper_pre["coronal"] * upper_pre["sagittal"],
            "pre_coronal_sagittal_lower": lower_pre["coronal"] * lower_pre["sagittal"],
            "pre_axial_sagittal_upper": upper_pre["axial"] * upper_pre["sagittal"],
            "pre_axial_sagittal_lower": lower_pre["axial"] * lower_pre["sagittal"],
            "pre_combined_tilt_upper": np.sqrt(upper_pre["coronal"]**2 + upper_pre["sagittal"]**2),
            "pre_combined_tilt_lower": np.sqrt(lower_pre["coronal"]**2 + lower_pre["sagittal"]**2),
            "pre_3d_deformity_upper": np.sqrt(upper_pre["coronal"]**2 + upper_pre["axial"]**2 + upper_pre["sagittal"]**2),
            "pre_3d_deformity_lower": np.sqrt(lower_pre["coronal"]**2 + lower_pre["axial"]**2 + lower_pre["sagittal"]**2),
            "is_thoracic_segment": float(upper_lvl.startswith("T") and lower_lvl.startswith("T")),
            "is_lumbar_segment": float(upper_lvl.startswith("L") and lower_lvl.startswith("L")),
            "is_tl_junction_segment": float(upper_lvl in ["T11", "T12"] or lower_lvl in ["L1", "L2"]),
        }

        pre_col = segment_column_lengths(upper_pre, lower_pre)
        for k, v in pre_col.items():
            row[f"pre_{k}"] = v

        row.update(global_features)

        if upper_lvl in post_dict and lower_lvl in post_dict:
            upper_post = post_dict[upper_lvl]
            lower_post = post_dict[lower_lvl]

            R_post, t_post = rel_transform(lower_post, upper_post)
            rv_post = rotvec_from_R(R_post)

            post_col = segment_column_lengths(upper_post, lower_post)

            row.update({
                "post_rel_rot_x": rv_post[0],
                "post_rel_rot_y": rv_post[1],
                "post_rel_rot_z": rv_post[2],
                "post_rel_tx": t_post[0],
                "post_rel_ty": t_post[1],
                "post_rel_tz": t_post[2],
                "delta_rel_rot_x": rv_post[0] - rv_pre[0],
                "delta_rel_rot_y": rv_post[1] - rv_pre[1],
                "delta_rel_rot_z": rv_post[2] - rv_pre[2],
                "delta_rel_tx": t_post[0] - t_pre[0],
                "delta_rel_ty": t_post[1] - t_pre[1],
                "delta_rel_tz": t_post[2] - t_pre[2],
                "post_centroid_dist": float(np.linalg.norm(upper_post["centroid"] - lower_post["centroid"])),
                "post_delta_coronal": axis_diff_deg(upper_post["coronal"], lower_post["coronal"]),
                "post_delta_axial": axis_diff_deg(upper_post["axial"], lower_post["axial"]),
                "post_delta_sagittal": axis_diff_deg(upper_post["sagittal"], lower_post["sagittal"]),
                "post_AL_length": post_col["AL_length"],
                "post_AR_length": post_col["AR_length"],
                "post_PL_length": post_col["PL_length"],
                "post_PR_length": post_col["PR_length"],
                "delta_AL_length": post_col["AL_length"] - pre_col["AL_length"],
                "delta_AR_length": post_col["AR_length"] - pre_col["AR_length"],
                "delta_PL_length": post_col["PL_length"] - pre_col["PL_length"],
                "delta_PR_length": post_col["PR_length"] - pre_col["PR_length"],
            })

        rows.append(row)

    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Feature-set selector 
# ─────────────────────────────────────────────────────────────────────────────

def get_feature_columns(df: pd.DataFrame, mode: str) -> list:
    """
    Mode strings accepted:
      base, segment_columns, global_direct, segment_columns_global_direct   (v1)
      stage2_continuity          base + inter-segment continuity
      stage4_region_interactions base + region interaction terms
      stage2_stage4              base + continuity + region interactions
    """
    base_cols, segment_col_feats, global_cols = [], [], []

    for c in FEATURE_COLS:
        if c not in df.columns:
            continue
        if c.startswith("pre_AL_") or c.startswith("pre_AR_") or c.startswith("pre_PL_") or c.startswith("pre_PR_") or c in [
            "pre_anterior_mean", "pre_posterior_mean", "pre_left_mean", "pre_right_mean",
            "pre_AP_diff", "pre_LR_diff", "pre_AP_ratio", "pre_LR_ratio",
            "pre_diag_AL_minus_PR", "pre_diag_AR_minus_PL",
            "pre_column_length_std", "pre_column_length_range",
        ]:
            segment_col_feats.append(c)
        else:
            base_cols.append(c)

    for c in REGIME_FEATURE_COLS:
        if c in df.columns:
            global_cols.append(c)

    # Stage 2: inter-segment continuity
    continuity_cols = get_intersegment_cols(df)

    # Stage 4: region interaction terms
    region_int_cols = [c for c in df.columns if "_x_thoracic" in c or "_x_lumbar" in c or "_x_tl_junction" in c]

    if mode == "base":
        return base_cols
    if mode == "segment_columns":
        return base_cols + segment_col_feats
    if mode == "global_direct":
        return base_cols + global_cols
    if mode == "segment_columns_global_direct":
        return base_cols + segment_col_feats + global_cols
    if mode == "stage2_continuity":
        return base_cols + segment_col_feats + continuity_cols
    if mode == "stage4_region_interactions":
        return base_cols + segment_col_feats + region_int_cols
    if mode == "stage2_stage4":
        return base_cols + segment_col_feats + continuity_cols + region_int_cols
    raise ValueError(f"Unknown feature mode: {mode}")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1: predict column-length deltas, append as features
# ─────────────────────────────────────────────────────────────────────────────

def predict_column_deltas_loo(
    df: pd.DataFrame,
    val_patients: list,
    base_feature_cols: list,
    use_pca: bool = False,
    n_pca_components: int = 3,
) -> pd.DataFrame:
    """
    For each held-out patient, train a RidgeCV on the training set to predict
    [delta_AL, delta_AR, delta_PL, delta_PR] (or their PCA projections if
    use_pca=True) and return a DataFrame of predicted column deltas aligned to
    the original df index.

    If use_pca=True (Stage 3), the four raw deltas are replaced by their PCA
    scores as targets; the inverse PCA transform reconstructs raw deltas for
    the returned DataFrame.
    """
    pred_cols = {t: np.full(len(df), np.nan) for t in COLUMN_DELTA_TARGETS}

    for test_pid in val_patients:
        train_mask = df["patient_id"] != test_pid
        test_mask = df["patient_id"] == test_pid

        train = df[train_mask].copy()
        test = df[test_mask].copy()

        # Raw targets matrix
        Y_raw_train = train[COLUMN_DELTA_TARGETS].to_numpy(dtype=float)
        Y_raw_test = test[COLUMN_DELTA_TARGETS].to_numpy(dtype=float)

        valid_train = ~np.any(np.isnan(Y_raw_train), axis=1)
        valid_test = ~np.any(np.isnan(Y_raw_test), axis=1)

        if valid_train.sum() < 8:
            continue

        train_sub = train[valid_train]
        test_sub_idx = test[valid_test].index

        X_train = train_sub[base_feature_cols].to_numpy(dtype=float)
        X_test = test.loc[valid_test, base_feature_cols].to_numpy(dtype=float)

        imp = SimpleImputer(strategy="mean")
        X_train = imp.fit_transform(X_train)
        if X_test.shape[0] == 0:
            continue
        X_test = imp.transform(X_test)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        Y_train = Y_raw_train[valid_train]

        if use_pca and Y_train.shape[0] >= n_pca_components:
            # Stage 3: fit PCA on training column deltas
            pca = PCA(n_components=min(n_pca_components, Y_train.shape[1]))
            Y_train_pca = pca.fit_transform(Y_train)

            # Predict PCA scores
            preds_pca = np.zeros((X_test.shape[0], Y_train_pca.shape[1]))
            for j in range(Y_train_pca.shape[1]):
                model = RidgeCV(alphas=np.logspace(-3, 3, 40))
                model.fit(X_train, Y_train_pca[:, j])
                preds_pca[:, j] = model.predict(X_test)

            # Inverse PCA to get raw delta predictions
            preds_raw = pca.inverse_transform(preds_pca)
        else:
            # Direct multi-output prediction (one Ridge per target)
            preds_raw = np.zeros((X_test.shape[0], len(COLUMN_DELTA_TARGETS)))
            for j, _ in enumerate(COLUMN_DELTA_TARGETS):
                model = RidgeCV(alphas=np.logspace(-3, 3, 40))
                model.fit(X_train, Y_train[:, j])
                preds_raw[:, j] = model.predict(X_test)

        for j, col in enumerate(COLUMN_DELTA_TARGETS):
            for idx, val in zip(test_sub_idx, preds_raw[:, j]):
                pred_cols[col][df.index.get_loc(idx)] = val

    pred_df = pd.DataFrame(pred_cols, index=df.index)
    pred_df.columns = [f"stage1_pred_{c}" for c in COLUMN_DELTA_TARGETS]
    return pred_df


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4: region-specific model blending
# ─────────────────────────────────────────────────────────────────────────────

def run_region_specific_loo(
    df: pd.DataFrame,
    val_patients: list,
    feature_mode: str,
    use_regime_weights: bool = True,
    regime_bandwidth: float = 1.0,
) -> tuple:
    """
    Train three separate RidgeCV models (thoracic / lumbar / TL-junction) per
    target and blend predictions by region membership weight.

    Segments that span regions (e.g. T12-L1) get contributions from both
    relevant regional models, weighted by their indicator values.
    """
    region_cols = {
        "thoracic": "is_thoracic_segment",
        "lumbar": "is_lumbar_segment",
        "tl": "is_tl_junction_segment",
    }

    avail_features = get_feature_columns(df, feature_mode)
    all_preds = []
    summary = {}

    for target in TARGETS:
        target_preds = []

        for test_pid in val_patients:
            train = df[df["patient_id"] != test_pid].copy()
            test = df[df["patient_id"] == test_pid].copy()

            y_train = pd.to_numeric(train[target], errors="coerce")
            y_test = pd.to_numeric(test[target], errors="coerce")

            train_mask = y_train.notna()
            test_mask = y_test.notna()

            if train_mask.sum() < 8 or test_mask.sum() < 2:
                continue

            train_sub = train[train_mask].copy()
            test_sub = test[test_mask].copy()

            X_train_raw = train_sub[avail_features].to_numpy(dtype=float)
            X_test_raw = test_sub[avail_features].to_numpy(dtype=float)
            y_tr = y_train[train_mask].to_numpy(dtype=float)
            y_te = y_test[test_mask].to_numpy(dtype=float)

            imp = SimpleImputer(strategy="mean")
            X_train_raw = imp.fit_transform(X_train_raw)
            X_test_raw = imp.transform(X_test_raw)

            scaler = StandardScaler()
            X_train_sc = scaler.fit_transform(X_train_raw)
            X_test_sc = scaler.transform(X_test_raw)

            # Global model as fallback
            global_model = RidgeCV(alphas=np.logspace(-3, 3, 40))
            if use_regime_weights:
                sw = compute_patient_similarity_weights(train_sub, test_sub, REGIME_FEATURE_COLS, regime_bandwidth)
                global_model.fit(X_train_sc, y_tr, sample_weight=sw)
            else:
                global_model.fit(X_train_sc, y_tr)
            global_pred = global_model.predict(X_test_sc)

            # Regional models
            region_preds = {}
            for reg_name, reg_col in region_cols.items():
                if reg_col not in train_sub.columns:
                    continue
                reg_mask = train_sub[reg_col].astype(float) > 0
                if reg_mask.sum() < 4:
                    continue
                Xr = X_train_sc[reg_mask.to_numpy()]
                yr = y_tr[reg_mask.to_numpy()]
                rm = RidgeCV(alphas=np.logspace(-3, 3, 40))
                rm.fit(Xr, yr)
                region_preds[reg_name] = (rm.predict(X_test_sc), reg_col)

            # Blend: weighted sum of applicable regional models, fall back to global
            blend = np.zeros(len(test_sub))
            weight_sum = np.zeros(len(test_sub))

            for reg_name, (rpred, reg_col) in region_preds.items():
                if reg_col in test_sub.columns:
                    w = test_sub[reg_col].astype(float).to_numpy()
                    blend += w * rpred
                    weight_sum += w

            # Where no regional model fires, use global
            no_region = weight_sum < 1e-6
            blend[no_region] = global_pred[no_region]
            weight_sum[~no_region] = 1.0  # normalize
            blended_pred = np.where(weight_sum > 1e-6, blend / weight_sum, global_pred)

            for (_, row), actual, yhat in zip(test_sub.iterrows(), y_te, blended_pred):
                target_preds.append({
                    "patient_id": int(row["patient_id"]),
                    "upper_level": row["upper_level"],
                    "lower_level": row["lower_level"],
                    "upper_level_index": int(row["upper_level_index"]),
                    "lower_level_index": int(row["lower_level_index"]),
                    "target": target,
                    "actual": float(actual),
                    "predicted": float(yhat),
                    "error": float(yhat - actual),
                    "abs_error": float(abs(yhat - actual)),
                    "feature_mode": feature_mode,
                    "use_regime_weights": use_regime_weights,
                    "regime_bandwidth": regime_bandwidth,
                })

        if target_preds:
            pred_df_t = pd.DataFrame(target_preds)
            all_preds.append(pred_df_t)
            summary[target] = {
                "r2": float(r2_score(pred_df_t["actual"], pred_df_t["predicted"])),
                "mae": float(mean_absolute_error(pred_df_t["actual"], pred_df_t["predicted"])),
                "n": int(len(pred_df_t)),
                "feature_mode": feature_mode,
                "use_regime_weights": use_regime_weights,
                "regime_bandwidth": regime_bandwidth,
                "n_features": int(len(avail_features)),
            }

    if all_preds:
        return pd.concat(all_preds, ignore_index=True), summary
    return pd.DataFrame(), summary


# ─────────────────────────────────────────────────────────────────────────────
# LOO
# ─────────────────────────────────────────────────────────────────────────────

def run_loo_predictions(
    df: pd.DataFrame,
    val_patients: list,
    feature_mode: str = "base",
    use_regime_weights: bool = True,
    regime_bandwidth: float = 1.0,
    extra_feature_cols: Optional[list] = None,
) -> tuple:
    all_preds = []
    summary = {}

    avail_features = get_feature_columns(df, feature_mode)
    if extra_feature_cols:
        avail_features = avail_features + [c for c in extra_feature_cols if c in df.columns and c not in avail_features]

    for target in TARGETS:
        target_preds = []

        for test_pid in val_patients:
            train = df[df["patient_id"] != test_pid].copy()
            test = df[df["patient_id"] == test_pid].copy()

            y_train = pd.to_numeric(train[target], errors="coerce")
            y_test = pd.to_numeric(test[target], errors="coerce")

            train_mask = y_train.notna()
            test_mask = y_test.notna()

            if train_mask.sum() < 8 or test_mask.sum() < 2:
                continue

            train_sub = train[train_mask].copy()
            test_sub = test[test_mask].copy()

            X_train = train_sub[avail_features].to_numpy(dtype=float)
            X_test = test_sub[avail_features].to_numpy(dtype=float)
            y_train_arr = y_train[train_mask].to_numpy(dtype=float)
            y_test_arr = y_test[test_mask].to_numpy(dtype=float)

            imp = SimpleImputer(strategy="mean")
            X_train = imp.fit_transform(X_train)
            X_test = imp.transform(X_test)

            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

            model = RidgeCV(alphas=np.logspace(-3, 3, 40))

            if use_regime_weights:
                sw = compute_patient_similarity_weights(train_sub, test_sub, REGIME_FEATURE_COLS, regime_bandwidth)
                model.fit(X_train, y_train_arr, sample_weight=sw)
            else:
                model.fit(X_train, y_train_arr)

            pred = model.predict(X_test)

            for (_, row), actual, yhat in zip(test_sub.iterrows(), y_test_arr, pred):
                target_preds.append({
                    "patient_id": int(row["patient_id"]),
                    "upper_level": row["upper_level"],
                    "lower_level": row["lower_level"],
                    "upper_level_index": int(row["upper_level_index"]),
                    "lower_level_index": int(row["lower_level_index"]),
                    "target": target,
                    "actual": float(actual),
                    "predicted": float(yhat),
                    "error": float(yhat - actual),
                    "abs_error": float(abs(yhat - actual)),
                    "feature_mode": feature_mode,
                    "use_regime_weights": use_regime_weights,
                    "regime_bandwidth": regime_bandwidth,
                })

        if target_preds:
            pred_df = pd.DataFrame(target_preds)
            all_preds.append(pred_df)
            summary[target] = {
                "r2": float(r2_score(pred_df["actual"], pred_df["predicted"])),
                "mae": float(mean_absolute_error(pred_df["actual"], pred_df["predicted"])),
                "n": int(len(pred_df)),
                "feature_mode": feature_mode,
                "use_regime_weights": use_regime_weights,
                "regime_bandwidth": regime_bandwidth,
                "n_features": int(len(avail_features)),
            }

    if all_preds:
        return pd.concat(all_preds, ignore_index=True), summary
    return pd.DataFrame(), summary


# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────

def summarize_variant(summary: dict, variant_name: str) -> dict:
    row = {"variant": variant_name}
    for target, vals in summary.items():
        row[f"{target}_r2"] = vals.get("r2", np.nan)
        row[f"{target}_mae"] = vals.get("mae", np.nan)
    if summary:
        first = next(iter(summary.values()))
        row["feature_mode"] = first.get("feature_mode", "")
        row["use_regime_weights"] = first.get("use_regime_weights", False)
        row["regime_bandwidth"] = first.get("regime_bandwidth", np.nan)
        row["n_features"] = first.get("n_features", np.nan)
    mae_cols = [v.get("mae", np.nan) for v in summary.values()]
    r2_cols = [v.get("r2", np.nan) for v in summary.values()]
    row["mean_target_mae"] = float(np.nanmean(mae_cols)) if mae_cols else np.nan
    row["mean_target_r2"] = float(np.nanmean(r2_cols)) if r2_cols else np.nan
    return row


def prediction_lookup(pred_df: pd.DataFrame, patient_id: int) -> dict:
    lookup = {}
    if pred_df.empty:
        return lookup
    sub = pred_df[pred_df["patient_id"] == patient_id]
    for _, row in sub.iterrows():
        key = (str(row["upper_level"]), str(row["lower_level"]), str(row["target"]))
        lookup[key] = float(row["predicted"])
    return lookup


def reconstruct_patient_chain(patient_id: int, pre: list, pred_df: pd.DataFrame) -> pd.DataFrame:
    pre_dict = {v["level"]: v for v in pre}
    levels = [lvl for lvl in LEVEL_ORDER if lvl in pre_dict]
    if len(levels) < 2:
        return pd.DataFrame()

    anchor = choose_anchor_level(levels)
    lookup = prediction_lookup(pred_df, patient_id)
    offsets = {lvl: rigid_offsets(pre_dict[lvl]) for lvl in levels}
    recon = {}

    anchor_pre = pre_dict[anchor]
    recon[anchor] = {
        "level": anchor,
        "level_index": level_index(anchor),
        "centroid": anchor_pre["centroid"].copy(),
        "R": anchor_pre["R"].copy(),
    }

    levels_desc = sorted(levels, key=level_index, reverse=True)
    for lower_lvl in levels_desc:
        lower_idx = level_index(lower_lvl)
        upper_candidates = [lvl for lvl in levels if level_index(lvl) == lower_idx - 1]
        if not upper_candidates or lower_lvl not in recon:
            continue

        upper_lvl = upper_candidates[0]
        lower_rec = recon[lower_lvl]

        def get_pred_or_pre(tgt, fallback):
            return lookup.get((upper_lvl, lower_lvl, tgt), fallback)

        R_pre_rel, t_pre_rel = rel_transform(pre_dict[lower_lvl], pre_dict[upper_lvl])
        rv_pre = rotvec_from_R(R_pre_rel)

        rv = rv_pre + np.array([
            get_pred_or_pre("delta_rel_rot_x", 0.0),
            get_pred_or_pre("delta_rel_rot_y", 0.0),
            get_pred_or_pre("delta_rel_rot_z", 0.0),
        ], dtype=float)
        t = t_pre_rel + np.array([
            get_pred_or_pre("delta_rel_tx", 0.0),
            get_pred_or_pre("delta_rel_ty", 0.0),
            get_pred_or_pre("delta_rel_tz", 0.0),
        ], dtype=float)

        R_rel = R_from_rotvec(rv)
        upper_R = lower_rec["R"] @ R_rel
        upper_centroid = lower_rec["centroid"] + lower_rec["R"] @ t

        recon[upper_lvl] = {
            "level": upper_lvl,
            "level_index": level_index(upper_lvl),
            "centroid": upper_centroid,
            "R": upper_R,
        }

    rows = []
    for lvl in sorted(recon.keys(), key=level_index):
        rec = recon[lvl]
        row = {
            "patient_id": patient_id,
            "level": lvl,
            "level_index": level_index(lvl),
            "anchor_level": anchor,
            "pred_cen_r": rec["centroid"][0],
            "pred_cen_a": rec["centroid"][1],
            "pred_cen_s": rec["centroid"][2],
        }
        for corner in CORNERS:
            p = rec["centroid"] + rec["R"] @ offsets[lvl][corner]
            row[f"pred_{corner}_r"] = p[0]
            row[f"pred_{corner}_a"] = p[1]
            row[f"pred_{corner}_s"] = p[2]

        lp = np.array([row["pred_lp_r"], row["pred_lp_a"], row["pred_lp_s"]])
        la = np.array([row["pred_la_r"], row["pred_la_a"], row["pred_la_s"]])
        ra = np.array([row["pred_ra_r"], row["pred_ra_a"], row["pred_ra_s"]])
        rp = np.array([row["pred_rp_r"], row["pred_rp_a"], row["pred_rp_s"]])

        pre_v = pre_dict[lvl]
        row["qc_w_post_error"] = float(np.linalg.norm(rp - lp) - pre_v["w_post"])
        row["qc_w_ant_error"] = float(np.linalg.norm(ra - la) - pre_v["w_ant"])
        row["qc_d_left_error"] = float(np.linalg.norm(la - lp) - pre_v["d_left"])
        row["qc_d_right_error"] = float(np.linalg.norm(ra - rp) - pre_v["d_right"])
        rows.append(row)

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/Co-ordinates3")
    parser.add_argument("--out-dir", default="outputs_chain_pred_v2")
    parser.add_argument("--val-patients", nargs="+", type=int, default=[1,2,3,4,5,6])
    parser.add_argument("--no-regime-weights", action="store_true")
    parser.add_argument("--regime-bandwidth", type=float, default=1.0)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\nChain Prediction Pipeline v2")
    print("=" * 60)
    print(f"Data dir: {data_dir}")
    print(f"Out dir:  {out_dir}")
    print(f"Validation patients: {args.val_patients}")

    # ── Load data ────────────────────────────────────────────────────────────
    patient_data = {}
    rows = []

    print("\n[1] Loading coordinates and building chain dataset ...")
    for pid in args.val_patients:
        pre = load_timepoint_verts(data_dir, pid, "Pre Op")
        post = load_timepoint_verts(data_dir, pid, "Post Op")
        if len(pre) < 2:
            print(f"  P{pid}: skipped, insufficient pre-op levels")
            continue
        global_features = patient_global_features(data_dir, pid, pre)
        patient_data[pid] = {"pre": pre, "post": post}
        rows.extend(build_chain_rows(pid, pre, post, global_features))
        print(f"  P{pid}: {len(pre)} pre levels, {len(post)} post levels, {max(len(pre)-1,0)} segments")

    df_base = pd.DataFrame(rows)

    # ── Stage 2: add inter-segment continuity ────────────────────────────────
    print("\n[2] Adding Stage 2 inter-segment continuity features ...")
    df = add_intersegment_continuity_features(df_base)

    # ── Stage 4: add region interaction terms ────────────────────────────────
    print("[3] Adding Stage 4 region interaction features ...")
    df = add_region_interaction_features(df)

    dataset_path = out_dir / "chain_dataset.csv"
    df.to_csv(dataset_path, index=False)
    print(f"  Saved: {dataset_path}")

    # ── Stage 1 / 3: predict column deltas (LOO) ────────────────────────────
    print("\n[4] Stage 1 — predicting column-length deltas (LOO) ...")
    base_feat_for_stage1 = get_feature_columns(df, "segment_columns")
    stage1_preds = predict_column_deltas_loo(df, args.val_patients, base_feat_for_stage1, use_pca=False)
    df = pd.concat([df, stage1_preds], axis=1)

    print("[5] Stage 3 — PCA-coupled column delta predictions (LOO) ...")
    stage3_preds = predict_column_deltas_loo(df, args.val_patients, base_feat_for_stage1, use_pca=True)
    stage3_preds.columns = [c.replace("stage1_", "stage3_") for c in stage3_preds.columns]
    df = pd.concat([df, stage3_preds], axis=1)

    stage1_cols = [c for c in df.columns if c.startswith("stage1_pred_")]
    stage3_cols = [c for c in df.columns if c.startswith("stage3_pred_")]

    # ── Variant definitions ───────────────────────────────────────────────────
    print("\n[6] Running all prediction variants ...")

    # (name, feature_mode, use_weights, bandwidth, extra_cols, use_region_model)
    variants = [
        # ── v1 originals ──────────────────────────────────────────────────────
        ("base_unweighted",                          "base",                            False, 1.0,  None,        False),
        ("base_regime_bw0p75",                       "base",                            True,  0.75, None,        False),
        ("base_regime_bw1p0",                        "base",                            True,  1.0,  None,        False),
        ("base_regime_bw1p25",                       "base",                            True,  1.25, None,        False),
        ("segment_columns_unweighted",               "segment_columns",                 False, 1.0,  None,        False),
        ("segment_columns_regime_bw0p75",            "segment_columns",                 True,  0.75, None,        False),
        ("segment_columns_regime_bw1p0",             "segment_columns",                 True,  1.0,  None,        False),
        ("segment_columns_regime_bw1p25",            "segment_columns",                 True,  1.25, None,        False),
        ("global_direct_unweighted",                 "global_direct",                   False, 1.0,  None,        False),
        ("seg_col_global_direct_unweighted",         "segment_columns_global_direct",   False, 1.0,  None,        False),

        # ── Stage 1: two-stage with raw column delta predictions ─────────────
        ("stage1_seg_col_unweighted",                "segment_columns",                 False, 1.0,  stage1_cols, False),
        ("stage1_seg_col_regime_bw1p0",              "segment_columns",                 True,  1.0,  stage1_cols, False),

        # ── Stage 2: inter-segment continuity ────────────────────────────────
        ("stage2_continuity_unweighted",             "stage2_continuity",               False, 1.0,  None,        False),
        ("stage2_continuity_regime_bw1p0",           "stage2_continuity",               True,  1.0,  None,        False),

        # ── Stage 3: PCA-coupled column delta predictions ────────────────────
        ("stage3_pca_seg_col_unweighted",            "segment_columns",                 False, 1.0,  stage3_cols, False),
        ("stage3_pca_seg_col_regime_bw1p0",          "segment_columns",                 True,  1.0,  stage3_cols, False),

        # ── Stage 4: region interaction terms ────────────────────────────────
        ("stage4_region_int_unweighted",             "stage4_region_interactions",      False, 1.0,  None,        False),
        ("stage4_region_specific_regime_bw1p0",      "stage4_region_interactions",      True,  1.0,  None,        True),

        # ── Combined: Stages 1 + 2 ───────────────────────────────────────────
        ("stage1_stage2_unweighted",                 "stage2_continuity",               False, 1.0,  stage1_cols, False),
        ("stage1_stage2_regime_bw1p0",               "stage2_continuity",               True,  1.0,  stage1_cols, False),

        # ── Combined: all four stages ─────────────────────────────────────────
        ("all_stages_unweighted",                    "stage2_stage4",                   False, 1.0,  stage1_cols, False),
        ("all_stages_regime_bw1p0",                  "stage2_stage4",                   True,  1.0,  stage1_cols, False),
        ("all_stages_pca_regime_bw1p0",              "stage2_stage4",                   True,  1.0,  stage3_cols, False),
    ]

    all_variant_preds = []
    variant_rows = []
    variant_summaries = {}

    for vname, fmode, use_w, bw, extra_cols, use_region in variants:
        print(f"  {vname} ...")

        if use_region:
            pred_df, summary = run_region_specific_loo(df, args.val_patients, fmode, use_w, bw)
        else:
            pred_df, summary = run_loo_predictions(df, args.val_patients, fmode, use_w, bw, extra_cols)

        pred_df["variant"] = vname
        all_variant_preds.append(pred_df)
        variant_rows.append(summarize_variant(summary, vname))
        variant_summaries[vname] = (pred_df, summary)

    comparison_df = pd.DataFrame(variant_rows).sort_values("mean_target_r2", ascending=False)
    comparison_path = out_dir / "variant_comparison_summary.csv"
    comparison_df.to_csv(comparison_path, index=False)
    print(f"\n  Saved: {comparison_path}")

    all_preds_df = pd.concat(all_variant_preds, ignore_index=True)
    all_preds_path = out_dir / "all_variant_segment_predictions.csv"
    all_preds_df.to_csv(all_preds_path, index=False)
    print(f"  Saved: {all_preds_path}")

    print("\nVariant comparison (sorted by mean target R²):")
    display_cols = ["variant", "mean_target_r2", "mean_target_mae", "n_features"]
    display_cols += [c for c in comparison_df.columns if c.endswith("_r2") and c != "mean_target_r2"]
    display_cols = [c for c in display_cols if c in comparison_df.columns]
    print(comparison_df[display_cols].to_string(index=False))

    # ── Reconstruction using best variant ────────────────────────────────────
    best_variant = str(comparison_df.iloc[0]["variant"])
    best_pred_df = variant_summaries[best_variant][0]

    pred_path = out_dir / "loo_segment_predictions.csv"
    best_pred_df.to_csv(pred_path, index=False)
    print(f"\nBest variant for reconstruction: {best_variant}")
    print(f"  Saved best predictions: {pred_path}")

    summary = variant_summaries[best_variant][1]
    summary_df = pd.DataFrame([{"target": k, **v} for k, v in summary.items()])
    summary_path = out_dir / "chain_prediction_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"  Saved best summary: {summary_path}")

    print("\n[7] Reconstructing predicted post-op chains ...")
    for pid, pdata in patient_data.items():
        recon = reconstruct_patient_chain(pid, pdata["pre"], best_pred_df)
        path = out_dir / f"reconstruction_chain_P{pid}.csv"
        recon.to_csv(path, index=False)
        if not recon.empty:
            max_rigid_err = recon[
                ["qc_w_post_error", "qc_w_ant_error", "qc_d_left_error", "qc_d_right_error"]
            ].abs().max().max()
            print(f"  P{pid}: saved {path}, max rigid geometry error={max_rigid_err:.6f} mm")
        else:
            print(f"  P{pid}: reconstruction empty")

    print("\nDone.")


if __name__ == "__main__":
    main()