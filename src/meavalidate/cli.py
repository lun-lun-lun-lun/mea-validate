"""User-facing CLI for running mea-validate on arbitrary user neural MEA datasets.

Subcommands:
  - ``meavalidate reml``: Fit crossed/nested Woodbury REML variance components, Satterthwaite /
    Kenward-Roger fixed-effect table, Type-III omnibus ANOVA, and optional bootstrap ICC CIs.
  - ``meavalidate power``: Run 3-level or 4-level multi-site / multi-dose Dunnett / QC-dropout
    Monte Carlo power & Type-I calibration simulations (with built-in empirical MEA presets).
  - ``meavalidate audit-cv``: Run Rung 1 (leaky) vs grouped / crossed-axis leakage-free CV with
    unit-preserving permutation nulls on any tabular feature CSV.
  - ``meavalidate extract-spikes``: Extract 9- or 15-feature (STTC + Log-ISI/MaxInterval +
    scale-invariant envelope network bursts incl. AIMS #NU01 #spikes/NB) window tables from an
    Axion AxIS spike-list CSV, MCS .h5, MaxWell .raw.h5, Cortical Labs CL1 .h5, or NWB file.
  - ``meavalidate bmc``: Fit US EPA ``tcplfit2``-style 3-/4-parameter Hill concentration-response
    curves and compute Benchmark Concentration (``BMC``) & ``AC50`` with hierarchical
    cluster-bootstrap 95% CIs (plate/donor/date resampling vs. naive well bootstrap).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from meavalidate.adapters import (
    load_axion_nmt_csv,
    load_axion_spike_list_csv,
    spikes_from_cortical_labs_h5,
    spikes_from_maxwell_h5,
    spikes_from_mcs_h5,
    spikes_from_nwb,
)
from meavalidate.dose_response import fit_hill_bmc
from meavalidate.leakage_ladder import (
    GroupedMEACV,
    evaluate_cv_rung,
    extract_window_features_from_unit,
)
from meavalidate.variance_power import (
    bootstrap_variance_components,
    fit_reml_variance_components,
    simulate_multisite_power_cell,
    simulate_nested_power_cell,
)

EMPIRICAL_PRESETS: Dict[str, Dict[str, float]] = {
    "pavlinek": {"var_top": 0.0155, "var_mid": 0.5275, "var_resid": 0.4570, "var_top_x_trt": 0.00},
    "pavlinek_het": {"var_top": 0.0155, "var_mid": 0.5275, "var_resid": 0.4570, "var_top_x_trt": 0.15},
    "epa_nfa": {"var_top": 0.4607, "var_mid": 0.1388, "var_resid": 0.4004, "var_top_x_trt": 0.00},
    "kosnik_bic": {"var_top": 0.5084, "var_mid": 0.1222, "var_resid": 0.3694, "var_top_x_trt": 0.3009},
}


def _json_sanitize(obj: Any) -> Any:
    """Convert non-finite floats (NaN/Inf) and NumPy scalars to strict RFC 8259 JSON types."""
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    return obj


def _dumps_rfc8259(obj: Any) -> str:
    return json.dumps(_json_sanitize(obj), indent=2, allow_nan=False)


def _parse_ref_levels(items: Optional[List[str]]) -> Optional[Dict[str, str]]:
    if not items:
        return None
    out: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected --ref entries as col=level, got {item!r}")
        col, lvl = item.split("=", 1)
        out[col.strip()] = lvl.strip()
    return out


def _cmd_reml(args: argparse.Namespace) -> int:
    df = load_axion_nmt_csv(args.csv) if args.axion_nmt else pd.read_csv(args.csv)
    fixed_cols = args.fixed or []
    vc_cols = args.vc or []
    ref_levels = _parse_ref_levels(args.ref)
    fit = fit_reml_variance_components(
        df,
        y_col=args.y,
        fixed_cols=fixed_cols,
        vc_cols=vc_cols,
        endpoint_label=args.y,
        cross_check_statsmodels=args.cross_check_statsmodels,
        categorical_fixed_cols=args.categorical,
        continuous_fixed_cols=args.continuous,
        reference_levels=ref_levels,
        drop_rank_deficient=args.drop_rank_deficient,
    )
    ci: Dict[str, Any] = {}
    if args.boot > 0:
        ci = bootstrap_variance_components(
            df, args.y, fixed_cols, vc_cols, fit, n_boot=args.boot, seed=args.seed,
            categorical_fixed_cols=args.categorical,
            continuous_fixed_cols=args.continuous,
            reference_levels=ref_levels,
            drop_rank_deficient=args.drop_rank_deficient,
        )
    summ = fit.fixed_effects_summary(method=args.method, warn_singular=False)
    anova_df = fit.anova(method=args.method, warn_singular=False) if args.anova else None
    if args.diagnostics_csv:
        fit.diagnostics().to_csv(args.diagnostics_csv, index=False)

    payload: Dict[str, Any] = {
        "endpoint": fit.endpoint,
        "n_obs": fit.n_obs,
        "converged": fit.converged,
        "reml_loglik": fit.reml_loglik,
        "is_singular": fit.is_singular,
        "boundary_zero_vcs": fit.boundary_zero_vcs,
        "dropped_fixed_cols": fit.dropped_fixed_cols,
        "fixed_col_types": fit.fixed_col_types,
        "group_counts": fit.group_counts,
        "variances": fit.variances,
        "iccs": fit.iccs,
        "bootstrap_ci95": {k: list(v) for k, v in ci.items()} if ci else None,
        "fixed_effects_method": args.method,
        "fixed_effects": summ.to_dict(orient="records"),
        "anova": anova_df.to_dict(orient="records") if anova_df is not None else None,
    }
    json_text = _dumps_rfc8259(payload)
    if args.json_out:
        pathlib.Path(args.json_out).write_text(json_text, encoding="utf-8")
    if args.format == "json":
        print(json_text)
    else:
        print(f"Endpoint: {fit.endpoint} (N={fit.n_obs}, converged={fit.converged}, singular={fit.is_singular}, REML LL={fit.reml_loglik:.3f})")
        if fit.fixed_col_types:
            ft_str = ", ".join(f"{k}={v}" for k, v in fit.fixed_col_types.items())
            print(f"Fixed-effect typing: {ft_str}")
        print("\nVariance components & ICCs:")
        for k in fit.vc_names:
            ci_s = f"  95% CI [{ci[k][0]:.3f}, {ci[k][1]:.3f}]" if k in ci else ""
            print(f"  {k:<22} var={fit.variances[k]:.5f}  ICC={fit.iccs[k]:.4f}{ci_s}")
        print(f"\nFixed effects ({args.method}):")
        print(summ.to_string(index=False))
        if anova_df is not None and len(anova_df) > 0:
            print(f"\nType-III Omnibus ANOVA ({args.method}):")
            print(anova_df.to_string(index=False))
    return 0


def _parse_int_or_list(val: str) -> int | List[int]:
    parts = [p.strip() for p in val.split(",") if p.strip()]
    if len(parts) == 1:
        return int(parts[0])
    return [int(p) for p in parts]


def _parse_float_or_list(val: str) -> float | List[float]:
    parts = [p.strip() for p in val.split(",") if p.strip()]
    if len(parts) == 1:
        return float(parts[0])
    return [float(p) for p in parts]


def _cmd_power(args: argparse.Namespace) -> int:
    preset = EMPIRICAL_PRESETS[args.preset] if args.preset else {}
    vt = args.var_top if args.var_top is not None else preset.get("var_top", 0.0155)
    vm = args.var_mid if args.var_mid is not None else preset.get("var_mid", 0.5275)
    vr = args.var_resid if args.var_resid is not None else preset.get("var_resid", 0.4570)
    vi = args.var_top_x_trt if args.var_top_x_trt is not None else preset.get("var_top_x_trt", 0.0)
    eff = _parse_float_or_list(args.d)
    trt_var_scale = _parse_float_or_list(args.trt_var_scale)

    if args.L > 1:
        design_4 = "unpaired_site" if args.design == "unpaired_top" else args.design
        res = simulate_multisite_power_cell(
            n_sites=args.L,
            n_top_per_site=_parse_int_or_list(args.K),
            n_mid_per_top=_parse_int_or_list(args.P),
            n_wells_per_cond_per_mid=args.W,
            var_site=args.var_site,
            var_top=vt,
            var_mid=vm,
            var_resid=vr,
            effect_sd=eff,
            design=design_4,
            var_site_x_trt=args.var_site_x_trt,
            var_top_x_trt=vi,
            n_sims=args.sims,
            alpha=args.alpha,
            seed=args.seed,
            n_wells_veh_per_mid=args.W_veh,
            well_dropout_rate=args.dropout,
            n_doses=args.doses,
            dose_interaction_corr=args.dose_corr,
            trt_resid_var_scale=trt_var_scale,
        )
    else:
        k_val = _parse_int_or_list(args.K)
        p_val = _parse_int_or_list(args.P)
        if isinstance(k_val, list) or isinstance(p_val, list):
            raise ValueError("Comma-separated K/P schedules require --L >= 2 (multi-site mode).")
        design_3 = "unpaired_top" if args.design == "unpaired_site" else args.design
        res = simulate_nested_power_cell(
            n_top=k_val,
            n_mid_per_top=p_val,
            n_wells_per_cond_per_mid=args.W,
            var_top=vt,
            var_mid=vm,
            var_resid=vr,
            effect_sd=eff,
            design=design_3,
            var_top_x_trt=vi,
            n_sims=args.sims,
            alpha=args.alpha,
            seed=args.seed,
            n_wells_veh_per_mid=args.W_veh,
            well_dropout_rate=args.dropout,
            n_doses=args.doses,
            dose_interaction_corr=args.dose_corr,
            trt_resid_var_scale=trt_var_scale,
        )

    text = _dumps_rfc8259(res)
    if args.json_out:
        pathlib.Path(args.json_out).write_text(text, encoding="utf-8")
    print(text)
    return 0


def _cmd_audit_cv(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    gcol: Optional[Any] = None
    if args.group:
        gcol = args.group[0] if len(args.group) == 1 else list(args.group)
        if len(args.group) > 1 and not args.perm_unit:
            print(
                f"Note: --perm-unit not specified with 2D --group={args.group}; "
                f"using primary axis '{args.group[0]}' for label permutations.",
                file=sys.stderr,
            )
    frames = []
    if args.compare_leaky:
        frames.append(
            evaluate_cv_rung(
                df,
                feature_cols=args.features,
                label_col=args.label,
                splitter=GroupedMEACV("random_leaky", n_splits=args.splits, random_state=args.seed),
                group_col=None,
                perm_unit_col=args.perm_unit or (args.group[0] if args.group else None),
                n_permutations=args.perms,
                seed=args.seed,
                dataset_name=pathlib.Path(args.csv).stem,
                task_name=args.label,
                rung_name="Rung1_Random_Leaky",
            )
        )
    splitter = GroupedMEACV(
        mode=args.mode,
        n_splits=args.splits,
        random_state=args.seed,
        exempt_secondary_values=args.exempt,
    )
    frames.append(
        evaluate_cv_rung(
            df,
            feature_cols=args.features,
            label_col=args.label,
            splitter=splitter,
            group_col=gcol,
            perm_unit_col=args.perm_unit or (args.group[0] if args.group else None),
            n_permutations=args.perms,
            seed=args.seed,
            dataset_name=pathlib.Path(args.csv).stem,
            task_name=args.label,
            rung_name=f"Grouped_{args.mode}",
        )
    )
    out = pd.concat(frames, ignore_index=True)
    if args.csv_out:
        out.to_csv(args.csv_out, index=False)
    show_cols = ["rung", "classifier", "oof_auroc", "oof_bal_acc", "perm_auroc_mean", "perm_p_value"]
    if "train_retained_frac_mean" in out.columns and (out["train_retained_frac_mean"] < 0.9999).any():
        show_cols.insert(2, "train_retained_frac_mean")
    print(out[show_cols].to_string(index=False))
    return 0


def _cmd_extract_spikes(args: argparse.Namespace) -> int:
    min_active_hz = float(args.min_active_spikes_per_min) / 60.0
    t_start = float(args.t_start)
    nb_kwargs = {"preset": args.network_preset} if args.network else None

    def _extract_one(ch_dict: Dict[str, np.ndarray], dur_v: float) -> pd.DataFrame:
        return extract_window_features_from_unit(
            ch_dict,
            duration_sec=dur_v,
            window_sec=args.window,
            n_total_channels=args.n_channels,
            burst_method=args.burst_method,
            include_network_features=args.network,
            min_active_rate_hz=min_active_hz,
            t_start=t_start,
            network_burst_kwargs=nb_kwargs,
        )

    if args.axion_spikes:
        spikes_by_well, dur = load_axion_spike_list_csv(
            args.axion_spikes,
            exclude_channels=args.axion_exclude,
            duration_sec=args.duration,
        )
        frames = []
        for w, ch_dict in sorted(spikes_by_well.items()):
            wdf = _extract_one(ch_dict, dur)
            wdf.insert(0, "well_id", w)
            frames.append(wdf)
        out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    elif args.nwb:
        spikes_obj, dur = spikes_from_nwb(
            args.nwb,
            units_path=args.nwb_units_path,
            group_by_column=args.nwb_group_col,
            duration_sec=args.duration,
            zero_origin=args.zero_origin,
        )
        if args.nwb_group_col:
            frames = []
            for grp_val, ch_dict in sorted(spikes_obj.items()):
                wdf = _extract_one(ch_dict, dur)
                wdf.insert(0, args.nwb_group_col, grp_val)
                frames.append(wdf)
            out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        else:
            out = _extract_one(spikes_obj, dur)
    elif args.mcs_h5:
        gbw_arg = getattr(args, "mcs_group_by_well", "auto")
        group_by_well = None if gbw_arg == "auto" else (gbw_arg == "true")
        spikes_obj, dur = spikes_from_mcs_h5(
            args.mcs_h5,
            recording_index=args.mcs_recording_index,
            stream_index=args.mcs_stream_index,
            duration_sec=args.duration,
            group_by_well=group_by_well,
            stream_type=args.mcs_stream_type,
        )
        if spikes_obj and isinstance(next(iter(spikes_obj.values())), dict):
            frames = []
            for wkey, ch_dict in sorted(spikes_obj.items()):
                wdf = _extract_one(ch_dict, dur)
                wdf.insert(0, "well_id", wkey)
                frames.append(wdf)
            out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        else:
            out = _extract_one(spikes_obj, dur)
    elif args.maxwell_h5:
        spikes_obj, dur = spikes_from_maxwell_h5(
            args.maxwell_h5,
            well_id=args.maxwell_well_id,
            rec_name=args.maxwell_rec_name,
            sampling_rate_hz=args.maxwell_sampling_rate,
            duration_sec=args.duration,
        )
        if spikes_obj and isinstance(next(iter(spikes_obj.values())), dict):
            frames = []
            for wkey, ch_dict in sorted(spikes_obj.items()):
                wdf = _extract_one(ch_dict, dur)
                wdf.insert(0, "well_id", wkey)
                frames.append(wdf)
            out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        else:
            out = _extract_one(spikes_obj, dur)
    elif args.cortical_labs_h5:
        spikes_obj, dur = spikes_from_cortical_labs_h5(
            args.cortical_labs_h5,
            spikes_path=args.cl_spikes_path,
            sampling_rate_hz=args.cl_sampling_rate,
            duration_sec=args.duration,
            exclude_channels=args.cl_exclude,
        )
        out = _extract_one(spikes_obj, dur)
    else:
        raise ValueError(
            "Provide one of --axion-spikes, --nwb, --mcs-h5, --maxwell-h5, or --cortical-labs-h5."
        )

    if args.csv_out:
        out.to_csv(args.csv_out, index=False)
        print(f"Wrote {len(out)} window rows to {args.csv_out}")
    else:
        print(out.head(20).to_string(index=False))
    return 0


def _cmd_bmc(args: argparse.Namespace) -> int:
    df = load_axion_nmt_csv(args.csv) if args.axion_nmt else pd.read_csv(args.csv)
    res = fit_hill_bmc(
        df,
        conc_col=args.conc,
        y_col=args.y,
        cluster_col=args.cluster,
        bmr_mode=args.bmr_mode,
        bmr_value=args.bmr_value,
        direction=args.direction,
        fix_baseline_to_vehicle=args.fix_baseline,
        n_boot=args.boot,
        compare_naive_ci=args.compare_naive,
        seed=args.seed,
        endpoint_label=args.y,
    )
    payload = res.to_dict()
    json_text = _dumps_rfc8259(payload)
    if args.json_out:
        pathlib.Path(args.json_out).write_text(json_text, encoding="utf-8")
    if args.format == "json":
        print(json_text)
    else:
        print(
            f"Endpoint: {res.endpoint} (N={res.n_obs}, clusters={res.n_clusters}, "
            f"{res.n_params}-param Hill, hit_call={res.hit_call}, R2={res.r_squared:.3f}, dAICc={res.delta_aicc:.2f})"
        )
        print(f"  E0={res.e0:.4f}  Emax={res.emax:.4f}  AC50={res.ac50:.4g}  Hill={res.hill_slope:.3f}")
        print(f"  BMR ({res.bmr_mode}={res.bmr_value:g}): delta={res.bmr_delta:.4f} -> BMC={res.bmc:.4g}")
        if math.isfinite(res.bmc_ci95[0]):
            print(f"  Cluster-bootstrap 95% CI: BMC [{res.bmc_ci95[0]:.4g}, {res.bmc_ci95[1]:.4g}]  AC50 [{res.ac50_ci95[0]:.4g}, {res.ac50_ci95[1]:.4g}]")
        if res.naive_bmc_ci95 is not None and math.isfinite(res.naive_bmc_ci95[0]):
            print(f"  Naive well-bootstrap 95% CI: BMC [{res.naive_bmc_ci95[0]:.4g}, {res.naive_bmc_ci95[1]:.4g}]")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meavalidate",
        description="Neural MEA REML variance audit, FDA NAM power calculator, spike biomarker extractor, and leakage-free CV CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_reml = sub.add_parser("reml", help="Fit exact Woodbury REML variance components & Satterthwaite/KR inference.")
    p_reml.add_argument("--csv", required=True, help="Input tabular CSV (or Axion NMT CSV with --axion-nmt).")
    p_reml.add_argument("--axion-nmt", action="store_true", help="Parse input via Axion Neural Metric Tool CSV adapter.")
    p_reml.add_argument("--y", required=True, help="Outcome column name.")
    p_reml.add_argument("--fixed", nargs="*", default=[], help="Fixed-effect terms (supports 'a*b' and 'a:b').")
    p_reml.add_argument("--vc", nargs="*", default=[], help="Random-effect grouping columns (supports 'plate/well').")
    p_reml.add_argument("--categorical", nargs="*", default=None, help="Explicitly treat listed fixed columns as categorical.")
    p_reml.add_argument("--continuous", nargs="*", default=None, help="Explicitly treat listed numeric fixed columns as continuous.")
    p_reml.add_argument("--ref", nargs="*", default=None, help="Explicit reference levels as col=level (e.g. treatment=DMSO).")
    p_reml.add_argument("--drop-rank-deficient", action="store_true", help="Drop aliased fixed-effect columns (e.g. missing interaction cells).")
    p_reml.add_argument("--diagnostics-csv", default=None, help="Optional path to write marginal/conditional fits & residuals CSV.")
    p_reml.add_argument("--method", choices=["satterthwaite", "kenward_roger"], default="kenward_roger")
    p_reml.add_argument("--anova", action="store_true", help="Include Type-III omnibus ANOVA F-table.")
    p_reml.add_argument("--boot", type=int, default=0, help="Parametric bootstrap resamples for ICC 95%% CIs.")
    p_reml.add_argument("--cross-check-statsmodels", action="store_true")
    p_reml.add_argument("--seed", type=int, default=20261218)
    p_reml.add_argument("--format", choices=["text", "json"], default="text")
    p_reml.add_argument("--json-out", default=None)
    p_reml.set_defaults(func=_cmd_reml)

    p_pwr = sub.add_parser("power", help="Simulate 3- or 4-level multi-site / multi-dose Dunnett MEA power.")
    p_pwr.add_argument("--preset", choices=sorted(EMPIRICAL_PRESETS.keys()), default="pavlinek")
    p_pwr.add_argument("--design", choices=["within_plate", "between_plate", "unpaired_top", "unpaired_site"], default="within_plate")
    p_pwr.add_argument("--L", type=int, default=1, help="Number of labs/sites (1 = single-site, >=2 = multi-site).")
    p_pwr.add_argument("--K", default="4", help="Donors/dates per lab (int or comma list for unbalanced multi-site).")
    p_pwr.add_argument("--P", default="2", help="Plates per donor/date (int or comma list for unbalanced multi-site).")
    p_pwr.add_argument("--W", type=int, default=6, help="Drug wells per plate.")
    p_pwr.add_argument("--W-veh", dest="W_veh", type=int, default=None, help="Vehicle wells per plate (defaults to W).")
    p_pwr.add_argument("--doses", type=int, default=1, help="Number of test concentrations vs shared vehicle.")
    p_pwr.add_argument("--dropout", type=float, default=0.0, help="Well QC dropout rate in [0, 0.8).")
    p_pwr.add_argument("--dose-corr", dest="dose_corr", type=float, default=0.0, help="Cross-dose donor/site interaction corr in [0, 1].")
    p_pwr.add_argument("--trt-var-scale", dest="trt_var_scale", default="1.0", help="Multiplicative treated-well residual variance scale (> 0; scalar or comma list matching --doses).")
    p_pwr.add_argument("--d", default="1.0", help="Effect size(s) in baseline SD units (scalar or comma list matching --doses).")
    p_pwr.add_argument("--alpha", type=float, default=0.05)
    p_pwr.add_argument("--var-top", type=float, default=None)
    p_pwr.add_argument("--var-mid", type=float, default=None)
    p_pwr.add_argument("--var-resid", type=float, default=None)
    p_pwr.add_argument("--var-top-x-trt", type=float, default=None)
    p_pwr.add_argument("--var-site", type=float, default=0.15)
    p_pwr.add_argument("--var-site-x-trt", type=float, default=0.15)
    p_pwr.add_argument("--sims", type=int, default=2000)
    p_pwr.add_argument("--seed", type=int, default=20261218)
    p_pwr.add_argument("--json-out", default=None)
    p_pwr.set_defaults(func=_cmd_power)

    p_cv = sub.add_parser("audit-cv", help="Audit ML generalization & split leakage on a feature CSV.")
    p_cv.add_argument("--csv", required=True)
    p_cv.add_argument("--features", nargs="+", required=True)
    p_cv.add_argument("--label", required=True)
    p_cv.add_argument("--group", nargs="+", default=None, help="1 or more grouping columns (2D crossed holdout supported).")
    p_cv.add_argument("--exempt", nargs="*", default=None, help="Secondary-axis values exempt from pruning (e.g. DMSO).")
    p_cv.add_argument("--perm-unit", default=None)
    p_cv.add_argument("--mode", choices=["group_kfold", "leave_one_group_out"], default="group_kfold")
    p_cv.add_argument("--splits", type=int, default=5)
    p_cv.add_argument("--perms", type=int, default=20)
    p_cv.add_argument("--compare-leaky", action="store_true", help="Also run Rung 1 random leaky split for comparison.")
    p_cv.add_argument("--seed", type=int, default=42)
    p_cv.add_argument("--csv-out", default=None)
    p_cv.set_defaults(func=_cmd_audit_cv)

    p_sp = sub.add_parser("extract-spikes", help="Extract windowed MEA spike/STTC/Log-ISI/network-burst features.")
    p_sp.add_argument("--axion-spikes", default=None, help="Path to Axion AxIS *_spike_list.csv.")
    p_sp.add_argument("--axion-exclude", dest="axion_exclude", nargs="*", default=None, help="Optional noisy electrode IDs to drop from Axion spike-list CSV (e.g. A1_12 B2_34).")
    p_sp.add_argument("--nwb", default=None, help="Path to NWB (.nwb) HDF5 file.")
    p_sp.add_argument("--nwb-units-path", dest="nwb_units_path", default="units", help="HDF5 path to NWB units table (default 'units').")
    p_sp.add_argument("--nwb-group-col", default=None, help="Optional units table column to group NWB units (e.g. well_id).")
    p_sp.add_argument("--mcs-h5", dest="mcs_h5", default=None, help="Path to Multi Channel Systems (.h5) spike-timestamp HDF5 file.")
    p_sp.add_argument("--mcs-recording-index", dest="mcs_recording_index", type=int, default=0, help="MCS HDF5 Recording_<index> (default 0).")
    p_sp.add_argument("--mcs-stream-index", dest="mcs_stream_index", type=int, default=0, help="MCS HDF5 Stream_<index> (default 0).")
    p_sp.add_argument("--mcs-stream-type", dest="mcs_stream_type", choices=["auto", "timestamp", "segment"], default="auto", help="MCS HDF5 spike stream layout (auto detects TimeStampStream vs SegmentStream).")
    p_sp.add_argument("--mcs-group-by-well", dest="mcs_group_by_well", choices=["auto", "true", "false"], default="auto", help="Group MCS HDF5 spikes by well (auto detects Multiwell-MEA vs single-well).")
    p_sp.add_argument("--maxwell-h5", dest="maxwell_h5", default=None, help="Path to MaxWell Biosystems MaxOne/MaxTwo (.raw.h5/.h5) file.")
    p_sp.add_argument("--maxwell-well-id", dest="maxwell_well_id", default=None, help="Optional specific MaxTwo well ID (e.g. well000) to extract.")
    p_sp.add_argument("--maxwell-rec-name", dest="maxwell_rec_name", default="rec0000", help="MaxTwo recording subgroup name (default 'rec0000').")
    p_sp.add_argument("--maxwell-sampling-rate", dest="maxwell_sampling_rate", type=float, default=None, help="Override MaxWell sampling rate in Hz (auto-detected from HDF5 metadata if omitted).")
    p_sp.add_argument("--cortical-labs-h5", dest="cortical_labs_h5", default=None, help="Path to Cortical Labs CL1 / cl-sdk (.h5) recording file.")
    p_sp.add_argument("--cl-spikes-path", dest="cl_spikes_path", default=None, help="Optional HDF5 dataset path for Cortical Labs spikes table (auto-detects 'spikes', 'data/spikes', 'recorded_spikes').")
    p_sp.add_argument("--cl-sampling-rate", dest="cl_sampling_rate", type=float, default=None, help="Override Cortical Labs sampling rate in Hz (defaults to metadata or 25000 Hz).")
    p_sp.add_argument("--cl-exclude", dest="cl_exclude", nargs="*", default=None, help="Optional electrode channel IDs to exclude from Cortical Labs CL1 recording (e.g. 0 7 56 63).")
    p_sp.add_argument("--zero-origin", dest="zero_origin", action="store_true", help="Shift NWB spike timestamps to start at 0.0 s (for offset session clocks).")
    p_sp.add_argument("--window", type=float, default=30.0)
    p_sp.add_argument("--duration", type=float, default=None)
    p_sp.add_argument("--t-start", dest="t_start", type=float, default=0.0, help="Recording start time in seconds (default 0.0; set non-zero for offset/sliced recordings).")
    p_sp.add_argument("--n-channels", type=int, default=None)
    p_sp.add_argument("--burst-method", choices=["isi", "max_interval", "log_isi"], default="log_isi")
    p_sp.add_argument("--min-active-spikes-per-min", dest="min_active_spikes_per_min", type=float, default=0.0, help="Min spikes/min for active electrodes (0 = any spike; 5.0 = HESI/AIMS #NU01).")
    p_sp.add_argument("--network", action="store_true", help="Include STTC + scale-invariant envelope network bursts (incl. AIMS #NU01 #spikes/NB).")
    p_sp.add_argument("--network-preset", dest="network_preset", choices=["cortical", "organoid"], default="cortical", help="Network-burst envelope smoothing preset ('cortical' default or 'organoid' for slow 1-4 s 3D bursts).")
    p_sp.add_argument("--csv-out", default=None)
    p_sp.set_defaults(func=_cmd_extract_spikes)

    p_bmc = sub.add_parser("bmc", help="Fit 3-/4-parameter Hill curve and cluster-bootstrap BMC / AC50 95%% CIs.")
    p_bmc.add_argument("--csv", required=True, help="Input concentration-response CSV (or Axion NMT CSV with --axion-nmt).")
    p_bmc.add_argument("--axion-nmt", action="store_true")
    p_bmc.add_argument("--conc", required=True, help="Concentration column name (0 = vehicle).")
    p_bmc.add_argument("--y", required=True, help="Response endpoint column name.")
    p_bmc.add_argument("--cluster", default=None, help="Cluster column for hierarchical bootstrap (e.g. plate_id, donor, date).")
    p_bmc.add_argument("--bmr-mode", dest="bmr_mode", choices=["sd", "rel_pct", "abs"], default="sd")
    p_bmc.add_argument("--bmr-value", dest="bmr_value", type=float, default=1.0)
    p_bmc.add_argument("--direction", choices=["auto", "up", "down"], default="auto")
    p_bmc.add_argument("--fix-baseline", dest="fix_baseline", action="store_true", help="Fix E0 to vehicle mean (3-parameter Hill).")
    p_bmc.add_argument("--boot", type=int, default=300, help="Bootstrap resamples (default 300; 0 disables).")
    p_bmc.add_argument("--compare-naive", dest="compare_naive", action="store_true", help="Also compute naive well-level CIs for comparison.")
    p_bmc.add_argument("--seed", type=int, default=20261230)
    p_bmc.add_argument("--format", choices=["text", "json"], default="text")
    p_bmc.add_argument("--json-out", default=None)
    p_bmc.set_defaults(func=_cmd_bmc)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
