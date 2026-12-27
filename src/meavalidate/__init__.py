"""meavalidate: Empirical REML variance components, FDA NAM statistical power
simulations, and leakage-free GroupedMEACV validation for neural MEA pharmacology.
"""
from meavalidate.leakage_ladder import (
    LFP_FEATURE_NAMES,
    WINDOW_FEATURE_NAMES,
    GroupedMEACV,
    adjust_pvalues_bh_holm,
    evaluate_cross_species_transfer,
    evaluate_cv_rung,
    extract_lfp_window_features,
    extract_window_features_from_unit,
)
from meavalidate.variance_power import (
    VarianceComponentResult,
    bootstrap_variance_components,
    build_reference_panel_ci_table,
    clopper_pearson_ci,
    fit_reml_variance_components,
    simulate_multisite_power_cell,
    simulate_nested_power_cell,
    wilson_ci,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "VarianceComponentResult",
    "fit_reml_variance_components",
    "bootstrap_variance_components",
    "simulate_nested_power_cell",
    "simulate_multisite_power_cell",
    "clopper_pearson_ci",
    "wilson_ci",
    "build_reference_panel_ci_table",
    "GroupedMEACV",
    "WINDOW_FEATURE_NAMES",
    "LFP_FEATURE_NAMES",
    "adjust_pvalues_bh_holm",
    "extract_window_features_from_unit",
    "extract_lfp_window_features",
    "evaluate_cv_rung",
    "evaluate_cross_species_transfer",
]
