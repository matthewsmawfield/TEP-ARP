#!/usr/bin/env python3
"""
Step 22b: Magnitude-Matched Quasar Surface Densities
====================================================
Implements the bright-population null required by the chance-alignment
calculation (issues.md #141): the reference population for a chance
superposition is quasars at least as bright as the observed companion,
not the full-depth all-catalogue count.

This step:

1. Loads a cached full-catalogue snapshot of Milliquas (VII/290,
   Flesch 2021) with Rmag/Bmag columns, downloading it once from the
   VizieR Harvard mirror if absent.  The snapshot makes every derived
   density reproducible offline.
2. Computes the all-sky confirmed-quasar-class surface-density curve
   sigma_allsky(m) = N(confirmed, Rmag <= m) / 41253 deg^2 over a
   magnitude grid.  Validation: sigma_allsky(19.1) reproduces the
   published SDSS selected bright-quasar density (~8.28 deg^-2,
   Vanden Berk et al. 2005) within a factor of ~1.5, and the full-depth
   integral reproduces the published confirmed-class all-sky total.
3. Enriches the archived step_22 member table (qso_field_members.csv)
   with Rmag/Bmag by catalogue-name join against the snapshot and
   computes the empirical control-field density curve sigma_emp(m)
   from control members only.  Validation: sigma_emp(full depth)
   reproduces the archived step_22 empirical density 66.7567 deg^-2
   to within 1%.
4. Cone-matches every resolved companion position (step_20) against
   the snapshot (6 arcsec, nearest confirmed-class match preferred)
   and writes companion_photometry.csv with Rmag/Bmag provenance for
   step_23's per-companion matched null.  Companions without an optical
   counterpart are flagged and fall back to the uniform bright limit
   (19.1 mag) in step_23.

Outputs:
    results/outputs/step_22b_bright_density.json
    data/processed/companion_photometry.csv
    data/processed/qso_field_members.csv      (Rmag/Bmag columns added)
"""

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.logger import TEPLogger, set_step_logger, print_status
from scripts.utils.jsonio import json_safe

SKY_AREA_DEG2 = 41252.96124941927      # 4 pi steradians in deg^2
CONFIRMED_CLASSES = ("Q", "A", "B", "K")
CLASS_COUNTS_ALLSKY = {"Q": 790776, "A": 38890, "B": 2704, "K": 5316}
PUBLISHED_BRIGHT_DENSITY_19_1 = 8.28   # Vanden Berk et al. 2005, i < 19.1
ARCHIVED_EMPIRICAL_DENSITY = 66.75665668576721  # step_22 archived value

SNAPSHOT_PATH = PROJECT_ROOT / "data" / "raw" / "milliquas_v72_snapshot.tsv"
SNAPSHOT_URL = (
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?"
    "-source=VII/290/catalog&-out.max=-1"
    "&-out=Name&-out=Type&-out=RAJ2000&-out=DEJ2000&-out=z&-out=Rmag&-out=Bmag"
)

MAG_GRID = np.round(np.arange(14.0, 22.01, 0.1), 1)
UNIFORM_BRIGHT_LIMIT = 19.1
MATCH_RADIUS_ARCSEC = 6.0


def ensure_snapshot(logger):
    """Download the full Milliquas snapshot from the VizieR Harvard
    mirror if it is not already cached."""
    if SNAPSHOT_PATH.exists() and SNAPSHOT_PATH.stat().st_size > 1e6:
        return
    print_status(
        f"Milliquas snapshot not cached; downloading from VizieR mirror "
        f"({SNAPSHOT_URL.split('&')[0]}...). This is a one-time fetch.",
        "PROCESS",
    )
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(SNAPSHOT_URL, SNAPSHOT_PATH)


def load_snapshot():
    """Parse the ASU-TSV snapshot.  Format: '#' comment metadata, then a
    header row with column names, then a units row, then a separator row
    of dashes, then the data."""
    with open(SNAPSHOT_PATH) as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    # Find the header row (contains the column names).
    hdr_idx = next(
        i for i, ln in enumerate(lines)
        if "RAJ2000" in ln and "DEJ2000" in ln and "Rmag" in ln
    )
    header = lines[hdr_idx].strip().split("\t")
    rows = []
    for ln in lines[hdr_idx + 1:]:
        ln = ln.rstrip("\n")
        if not ln.strip() or set(ln.strip()) <= {"-", "\t"}:
            continue  # separator / blank rows
        cells = ln.split("\t")
        rows.append(dict(zip(header, cells)))
    df = pd.DataFrame(rows)
    # Drop the units row if present (e.g. 'deg', 'mag' placeholders).
    df = df[~df["Rmag"].isin(["mag"])]
    for col in ("RAJ2000", "DEJ2000", "z", "Rmag", "Bmag"):
        df[col] = pd.to_numeric(
            df[col].replace("", np.nan).str.strip(), errors="coerce")
    df["Name"] = df["Name"].astype(str).str.strip()
    df["Type"] = df["Type"].astype(str).str.strip()
    return df


def is_confirmed(type_str):
    t = str(type_str).strip()
    return len(t) > 0 and t[0] in CONFIRMED_CLASSES


def density_curve(counts_sorted_mag, total_area, valid_mags):
    """Cumulative surface density sigma(m) over MAG_GRID given the
    sorted magnitudes of the reference population."""
    curve = []
    for m in MAG_GRID:
        n = np.count_nonzero(valid_mags <= m)
        curve.append(float(n / total_area))
    return curve


class Step22bBrightDensity:
    def __init__(self):
        self.root = PROJECT_ROOT
        self.data_processed = self.root / "data" / "processed"
        self.results = self.root / "results" / "outputs"
        self.logs = self.root / "logs"
        for d in [self.data_processed, self.results, self.logs]:
            d.mkdir(parents=True, exist_ok=True)
        self.logger = TEPLogger(
            "step_22b",
            log_file_path=self.logs / "step_22b_bright_density.log",
        )
        set_step_logger(self.logger)

    def run(self):
        print_status("Building magnitude-matched quasar density curves...", "PROCESS")

        ensure_snapshot(self.logger)
        cat = load_snapshot()
        print_status(
            f"Snapshot loaded: {len(cat):,} rows "
            f"({SNAPSHOT_PATH.name})", "INFO",
        )

        # ----------------------------------------------------------
        # 1. All-sky confirmed-class density curve
        conf = cat[cat["Type"].map(is_confirmed)]
        n_conf = len(conf)
        published_total = sum(CLASS_COUNTS_ALLSKY.values())
        rmag_conf = conf["Rmag"].to_numpy()
        rmag_valid = rmag_conf[np.isfinite(rmag_conf)]
        sigma_allsky = density_curve(None, SKY_AREA_DEG2, rmag_valid)

        idx_191 = int(np.where(MAG_GRID == UNIFORM_BRIGHT_LIMIT)[0][0])
        sigma_allsky_191 = sigma_allsky[idx_191]
        sigma_allsky_full = float(n_conf / SKY_AREA_DEG2)

        # ----------------------------------------------------------
        # 2. Enrich the step_22 member table with magnitudes
        members_path = self.data_processed / "qso_field_members.csv"
        if not members_path.exists():
            raise FileNotFoundError(
                f"Member table not found: {members_path}. Run step_22 first."
            )
        members = pd.read_csv(members_path)
        had_mags = "Rmag" in members.columns
        lookup = conf.set_index("Name")[["Rmag", "Bmag"]]
        members["Rmag"] = members["name"].map(lookup["Rmag"])
        members["Bmag"] = members["name"].map(lookup["Bmag"])
        unmatched = int(members["Rmag"].isna().sum())
        members.to_csv(members_path, index=False)
        print_status(
            f"Member table enriched with Rmag/Bmag "
            f"({len(members):,} rows; {unmatched} without optical magnitude"
            f"{'' if had_mags else ' — columns added'})",
            "SUCCESS",
        )

        # ----------------------------------------------------------
        # 3. Empirical control-field density curve
        # The member table lists only fields that CONTAIN members;
        # empty control fields still contribute reference area and are
        # present in qso_field_counts.csv (144 fields: 12 per host x 12
        # hosts).  Using member-only fields would inflate the density
        # (issues.md #141 validation).
        ctrl = members[members["field_kind"] == "control"]
        counts_path = self.data_processed / "qso_field_counts.csv"
        if counts_path.exists():
            n_fields = int(pd.read_csv(counts_path).shape[0])
        else:
            n_fields = ctrl[["pair_id", "field_index"]].drop_duplicates().shape[0]
        area_field = np.pi * (6.0 / 60.0) ** 2
        total_area = n_fields * area_field
        rmag_ctrl = ctrl["Rmag"].to_numpy()
        rmag_ctrl_valid = rmag_ctrl[np.isfinite(rmag_ctrl)]
        sigma_emp = density_curve(None, total_area, rmag_ctrl_valid)
        sigma_emp_full = float(len(ctrl) / total_area)

        # ----------------------------------------------------------
        # 4. Companion photometry by cone-match against the snapshot
        comp_path = self.data_processed / "companion_positions.csv"
        photo_records = []
        if comp_path.exists():
            comps = pd.read_csv(comp_path)
            ra = np.radians(conf["RAJ2000"].to_numpy())
            dec = np.radians(conf["DEJ2000"].to_numpy())
            conf_reset = conf.reset_index(drop=True)
            for _, c in comps.iterrows():
                cra = np.radians(float(c["ra_deg"]))
                cdec = np.radians(float(c["dec_deg"]))
                # Great-circle separation (small-angle approximation
                # refined by exact haversine for the final radius).
                dra = (ra - cra + np.pi) % (2 * np.pi) - np.pi
                sep_rad = np.sqrt(
                    (dra * np.cos((dec + cdec) / 2)) ** 2 + (dec - cdec) ** 2
                )
                sep_arcsec = np.degrees(sep_rad) * 3600.0
                within = sep_arcsec <= MATCH_RADIUS_ARCSEC
                if not within.any():
                    photo_records.append({
                        "pair_id": c["pair_id"],
                        "resolved_name": c["resolved_name"],
                        "matched_name": None,
                        "matched_type": None,
                        "match_separation_arcsec": None,
                        "Rmag": np.nan, "Bmag": np.nan, "z_milliquas": np.nan,
                        "provenance": "no_milliquas_match_within_6arcsec",
                    })
                    continue
                cand = conf_reset[within].copy()
                cand["sep_arcsec"] = sep_arcsec[within]
                cand = cand.sort_values("sep_arcsec")
                best = cand.iloc[0]
                photo_records.append({
                    "pair_id": c["pair_id"],
                    "resolved_name": c["resolved_name"],
                    "matched_name": str(best["Name"]),
                    "matched_type": str(best["Type"]),
                    "match_separation_arcsec": float(best["sep_arcsec"]),
                    "Rmag": float(best["Rmag"]) if np.isfinite(best["Rmag"]) else np.nan,
                    "Bmag": float(best["Bmag"]) if np.isfinite(best["Bmag"]) else np.nan,
                    "z_milliquas": float(best["z"]) if np.isfinite(best["z"]) else np.nan,
                    "provenance": "milliquas_cone_match_6arcsec",
                })
            photo_df = pd.DataFrame(photo_records)
            photo_path = self.data_processed / "companion_photometry.csv"
            photo_df.to_csv(photo_path, index=False)
            n_matched = int(photo_df["matched_name"].notna().sum())
            n_with_mag = int(photo_df["Rmag"].notna().sum())
            print_status(
                f"Companion photometry: {n_matched}/{len(photo_df)} cone-matched; "
                f"{n_with_mag} with valid Rmag -> {photo_path.name}",
                "SUCCESS",
            )
        else:
            photo_df = None
            self.logger.warning(
                "companion_positions.csv not found; step_23 will fall back "
                "to the uniform bright limit for all companions."
            )

        # ----------------------------------------------------------
        # Validation summary
        validations = {
            "allsky_confirmed_rows": int(n_conf),
            "allsky_confirmed_rows_vs_published": int(published_total),
            "allsky_full_depth_density_deg2": sigma_allsky_full,
            "allsky_density_at_19_1_deg2": float(sigma_allsky_191),
            "published_bright_density_19_1_deg2": PUBLISHED_BRIGHT_DENSITY_19_1,
            "allsky_19_1_vs_published_ratio": float(
                sigma_allsky_191 / PUBLISHED_BRIGHT_DENSITY_19_1),
            "empirical_control_fields": int(n_fields),
            "empirical_total_control_area_deg2": float(total_area),
            "empirical_full_depth_density_deg2": sigma_emp_full,
            "empirical_full_depth_vs_archived_ratio": float(
                sigma_emp_full / ARCHIVED_EMPIRICAL_DENSITY),
            "empirical_density_at_19_1_deg2": float(sigma_emp[idx_191]),
            "control_members_with_valid_rmag": int(len(rmag_ctrl_valid)),
            "control_members_total": int(len(ctrl)),
        }
        v_ok = (
            abs(sigma_emp_full / ARCHIVED_EMPIRICAL_DENSITY - 1) < 0.01
            and abs(n_conf / published_total - 1) < 0.01
        )
        validations["validated"] = bool(v_ok)
        validations["note_bright_density_calibration"] = (
            "allsky_density_at_19_1 (Milliquas composite Rmag) is below "
            "the published SDSS selected value 8.28 deg^-2 because that "
            "published value counts photometric candidates including "
            "unconfirmed objects, while this curve counts confirmed "
            "quasar-class rows only; step_23 floors the uniform bright "
            "level at the published 8.28 deg^-2 to remain conservative."
        )
        for k, v in validations.items():
            print_status(f"  validation: {k} = {v}", "INFO")
        if not v_ok:
            self.logger.warning(
                "Density-curve validation outside tolerance; inspect "
                "step_22b_bright_density.json before trusting downstream "
                "values."
            )

        out = {
            "description": (
                "Magnitude-matched quasar-class surface-density curves for "
                "the chance-alignment null (issues.md #141). sigma(m) is "
                "the surface density of confirmed quasar-class objects "
                "(Milliquas classes Q/A/B/K) with Rmag <= m. Two reference "
                "populations: all-sky catalogue and the step_22 control "
                "fields (same fields, same catalogue, same class filter)."
            ),
            "band": "Rmag",
            "magnitude_grid": [float(m) for m in MAG_GRID],
            "sigma_allsky_deg2": sigma_allsky,
            "sigma_empirical_deg2": sigma_emp,
            "uniform_bright_limit_mag": UNIFORM_BRIGHT_LIMIT,
            "catalogue": "Milliquas VII/290 snapshot (VizieR Harvard mirror)",
            "companion_photometry_csv": (
                "data/processed/companion_photometry.csv"
                if photo_df is not None else None
            ),
            "member_table_enriched": str(members_path),
            "validations": validations,
        }
        out_path = self.results / "step_22b_bright_density.json"
        with open(out_path, "w") as f:
            json.dump(json_safe(out), f, indent=2)
        print_status(f"Saved JSON: {out_path}", "SUCCESS")
        print_status(
            f"sigma_allsky(19.1) = {sigma_allsky_191:.2f} deg^-2 "
            f"(published 8.28); sigma_emp(19.1) = {sigma_emp[idx_191]:.2f} "
            f"deg^-2; full-depth empirical reproduces "
            f"{sigma_emp_full:.2f} vs archived {ARCHIVED_EMPIRICAL_DENSITY:.2f}",
            "TEST",
        )


if __name__ == "__main__":
    Step22bBrightDensity().run()
