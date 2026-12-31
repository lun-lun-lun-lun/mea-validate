"""meavalidate: Empirical Woodbury REML variance components with Satterthwaite & Kenward-Roger
fixed-effect / multi-df contrast / Type-III ANOVA inference, 3- & 4-level nested/multi-site
FDA NAM statistical power simulations (asymmetric wells, dropout-safe REML/HKSJ, pooled-SE
Dunnett FWER + disjunctive power), Axion/SpikeInterface/NWB adapters, field-standard MEA
spike/network-burst/STTC & LFP feature extraction, and scikit-learn-compatible leakage-free
GroupedMEACV validation for neural MEA pharmacology.
"""
from meavalidate.adapters import (
    load_axion_nmt_csv,
    load_axion_spike_list_csv,
    load_cortical_labs_metadata,
    spikes_from_cortical_labs_h5,
    spikes_from_cortical_labs_recording,
    spikes_from_maxwell_h5,
    spikes_from_mcs_h5,
    spikes_from_nwb,
    spikes_from_spikeinterface,
)
from meavalidate.leakage_ladder import (
    EXTENDED_WINDOW_FEATURE_NAMES,
    LFP_FEATURE_NAMES,
    NETWORK_BURST_PRESETS,
    NETWORK_FEATURE_NAMES,
    WINDOW_FEATURE_NAMES,
    GroupedMEACV,
    adjust_pvalues_bh_holm,
    compute_sttc,
    detect_bursts_log_isi,
    detect_bursts_max_interval,
    detect_network_bursts,
    evaluate_cross_species_transfer,
    evaluate_cv_rung,
    extract_lfp_window_features,
    extract_window_features_from_unit,
)
from meavalidate.dose_response import (
    HillBMCResult,
    fit_hill_bmc,
    hill_curve,
)
from meavalidate.reml_extended import (
    MMRMResult,
    RandomSlopeREMLResult,
    fit_correlated_random_slopes_reml,
    fit_mmrm_reml,
)
from meavalidate.variance_power import (
    VarianceComponentResult,
    bootstrap_variance_components,
    build_reference_panel_ci_table,
    clopper_pearson_ci,
    dunnett_critical_value,
    dunnett_disjunctive_power,
    fit_reml_variance_components,
    simulate_multisite_power_cell,
    simulate_nested_power_cell,
    wilson_ci,
)

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "VarianceComponentResult",
    "RandomSlopeREMLResult",
    "MMRMResult",
    "HillBMCResult",
    "fit_reml_variance_components",
    "fit_correlated_random_slopes_reml",
    "fit_mmrm_reml",
    "fit_hill_bmc",
    "hill_curve",
    "bootstrap_variance_components",
    "dunnett_critical_value",
    "dunnett_disjunctive_power",
    "simulate_nested_power_cell",
    "simulate_multisite_power_cell",
    "clopper_pearson_ci",
    "wilson_ci",
    "build_reference_panel_ci_table",
    "GroupedMEACV",
    "WINDOW_FEATURE_NAMES",
    "NETWORK_FEATURE_NAMES",
    "EXTENDED_WINDOW_FEATURE_NAMES",
    "LFP_FEATURE_NAMES",
    "NETWORK_BURST_PRESETS",
    "adjust_pvalues_bh_holm",
    "compute_sttc",
    "detect_bursts_max_interval",
    "detect_bursts_log_isi",
    "detect_network_bursts",
    "extract_window_features_from_unit",
    "extract_lfp_window_features",
    "evaluate_cv_rung",
    "evaluate_cross_species_transfer",
    "load_axion_nmt_csv",
    "load_axion_spike_list_csv",
    "load_cortical_labs_metadata",
    "spikes_from_cortical_labs_h5",
    "spikes_from_cortical_labs_recording",
    "spikes_from_mcs_h5",
    "spikes_from_maxwell_h5",
    "spikes_from_spikeinterface",
    "spikes_from_nwb",
]
