"""Real-world neural MEA format adapters for upstream vendor & community ecosystems.

Bridges ``meavalidate`` directly with:
  - Axion BioSystems AxIS / Neural Metric Tool (NMT) well-average metric CSVs (comma or semicolon delimited)
  - Axion BioSystems AxIS ``*_spike_list.csv`` spike-time exports
  - Multi Channel Systems (MCS) HDF5 (``.h5``) ``TimeStampStream`` spike-timestamp exports
  - MaxWell Biosystems MaxOne / MaxTwo HDF5 (``.raw.h5`` / ``.h5``) spike exports
  - Cortical Labs CL1 / ``cl-sdk`` HDF5 (``.h5``) recordings & duck-typed ``RecordingView`` objects
  - SpikeInterface ``BaseSorting`` objects (duck-typed; zero hard dependency on spikeinterface)
  - Neurodata Without Borders (``.nwb``) HDF5 files (via core ``h5py`` dependency)
"""
from __future__ import annotations

import ast
import collections.abc
import csv
import io
import json
import pathlib
import pickle
import pickletools
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd


# Matches all standard 6-, 12-, 24-, 48-, 96-, and 384-well MEA plate coordinates (A1..P24)
_WELL_TOKEN_RE = re.compile(r"^[A-P](?:0?[1-9]|1[0-9]|2[0-4])$", re.IGNORECASE)
_ELECTRODE_TOKEN_RE = re.compile(r"^[A-P](?:0?[1-9]|1[0-9]|2[0-4])_\d+$", re.IGNORECASE)
_NMT_METADATA_ROW_PREFIXES = ("treatment", "concentration", "dose", "group", "condition")
_NMT_SECTION_BREAK_PREFIXES = (
    "treatment",
    "plate ",
    "measurement",
    "well std",
    "well standard",
    "well averages",
    "electrode averages",
    "electrode std",
    "electrode standard",
    "electrode metrics",
    "electrode summary",
    "summary",
    "statistics",
    "burst list",
    "network burst list",
)


def _clean_metric_name(name: str) -> str:
    s = str(name).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _normalize_well_id(raw: Any) -> str:
    """Canonicalize standard MEA plate coordinates (e.g., ``'a01'`` -> ``'A1'``, ``'H09'`` -> ``'H9'``)."""
    s = str(raw).strip().upper()
    m = re.match(r"^([A-P])0+([1-9]\d*)$", s)
    if m:
        return f"{m.group(1)}{m.group(2)}"
    return s


def _parse_float_locale(raw: str, decimal_comma: bool = False) -> float:
    s = raw.strip()
    if decimal_comma and "," in s and "." not in s:
        s = s.replace(",", ".")
    return float(s)


def _detect_csv_format(raw_lines: Sequence[str]) -> Tuple[str, bool]:
    """Auto-detect CSV delimiter (',' vs ';') and decimal comma usage from leading non-empty lines.

    Unlike naively assuming ';' always implies comma decimals, checks actual numeric tokens so
    European ';'-delimited files that still use '.' decimal points (e.g. ``1.23;4.56``) are parsed
    accurately as floats rather than strings.
    """
    n_semi = sum(ln.count(";") for ln in raw_lines)
    n_comma = sum(ln.count(",") for ln in raw_lines)
    delimiter = ";" if (n_semi >= 3 and n_semi > n_comma) else ","
    if delimiter != ";":
        return delimiter, False
    n_dec_comma = 0
    n_dec_dot = 0
    for ln in raw_lines:
        for tok in ln.split(";"):
            t = tok.strip().strip('"').strip("'")
            if re.match(r"^[+-]?\d+,\d+(?:[eE][+-]?\d+)?$", t):
                n_dec_comma += 1
            elif re.match(r"^[+-]?\d+\.\d+(?:[eE][+-]?\d+)?$", t):
                n_dec_dot += 1
    decimal_comma = (n_dec_comma > 0) and (n_dec_comma >= n_dec_dot)
    return delimiter, decimal_comma


_NA_TOKENS = {"", "na", "nan", "n/a", "null", "none", "-", "--"}


def load_axion_nmt_csv(
    path: str | pathlib.Path,
    plate_id: Optional[str] = None,
    well_col: Optional[str] = None,
    all_well_blocks: bool = False,
) -> pd.DataFrame:
    """Load an Axion BioSystems Neural Metric Tool (NMT) / AxIS well-average CSV into a tidy DataFrame.

    Automatically handles the two standard Axion CSV layouts:
      1. **Transposed AxIS / NMT block export:** Optional metadata preamble rows (of any length,
         scanning up to 500 lines) followed by a row whose headers are well IDs
         (``A1, A2, ..., D6 / H12 / P24``) and whose first column lists metric names
         (``Number of Spikes``, ``Mean Firing Rate (Hz)``, ``Network Burst Frequency``, ...).
         Preserves all-NA metric rows inside the active Well Averages block so silent plates retain
         a consistent schema when concatenated across plates. Pass ``all_well_blocks=True`` to
         parse time-binned NMT exports containing multiple Well Averages blocks (adds a
         ``block_idx`` column; skips Std Dev / Electrode / Plate / Treatment summary blocks).
      2. **Tidy / tabular well-per-row export:** Standard CSV with a well identifier column
         (``Well``, ``well_id``, ``WellID``, etc.) and metric columns.

    Auto-detects comma vs semicolon delimiters and dot vs comma decimal separators independently.
    Returns a tidy DataFrame with one row per well, numeric metric columns, normalized ``well_id``,
    and optional ``plate_id`` (defaults to file stem if omitted and not present in the CSV).
    """
    p = pathlib.Path(path)
    raw_head_lines: List[str] = []
    with p.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        for _ in range(120):
            line = fh.readline()
            if not line:
                break
            if line.strip():
                raw_head_lines.append(line)
    if not raw_head_lines:
        raise ValueError(f"Empty Axion NMT CSV: {p}")
    delimiter, decimal_comma = _detect_csv_format(raw_head_lines)

    # Detect AxIS/NMT transposed metric-by-well block (header row containing >= 3 well tokens like A1, A2, B1)
    parsed_rows: List[List[str]] = []
    with p.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter=delimiter)
        for row in reader:
            parsed_rows.append(row)
    if not parsed_rows:
        raise ValueError(f"Empty Axion NMT CSV: {p}")

    header_idx: Optional[int] = None
    for idx, row in enumerate(parsed_rows[:500]):
        cells = [c.strip() for c in row]
        well_hits = [c for c in cells[1:] if _WELL_TOKEN_RE.match(c)]
        if len(well_hits) >= 3:
            header_idx = idx
            break

    if header_idx is not None:
        _skip_block_prefixes = (
            "well std",
            "well sd",
            "well standard",
            "treatment",
            "plate avg",
            "plate average",
            "electrode",
        )

        def _parse_transposed_block(start_idx: int) -> Tuple[pd.DataFrame, int]:
            header_cells = [c.strip() for c in parsed_rows[start_idx]]
            well_positions: List[Tuple[int, str]] = [
                (j, _normalize_well_id(c))
                for j, c in enumerate(header_cells)
                if j >= 1 and _WELL_TOKEN_RE.match(c)
            ]
            metrics_by_well: Dict[str, Dict[str, Any]] = {w: {"well_id": w} for _, w in well_positions}
            seen_metrics: set[str] = set()
            next_idx = len(parsed_rows)
            for rel_i, row in enumerate(parsed_rows[start_idx + 1 :], start=start_idx + 1):
                if not row or not any(c.strip() for c in row):
                    continue
                cells = [c.strip() for c in row]
                if not cells or not cells[0]:
                    continue
                m_name = _clean_metric_name(cells[0])
                low = m_name.lower()
                is_meta_row = any(low.startswith(pref) for pref in _NMT_METADATA_ROW_PREFIXES)
                # Stop cleanly at secondary AxIS/NMT blocks (Well Std Dev, Electrode Averages,
                # Treatment/Well Averages, Plate Averages, or repeated Well/Electrode header rows)
                if seen_metrics:
                    well_hdr_hits = sum(1 for c in cells[1:] if _WELL_TOKEN_RE.match(c))
                    elec_hdr_hits = sum(1 for c in cells[1:] if _ELECTRODE_TOKEN_RE.match(c))
                    if (
                        well_hdr_hits >= 3
                        or elec_hdr_hits >= 3
                        or any(low.startswith(pref) for pref in _NMT_SECTION_BREAK_PREFIXES)
                    ):
                        next_idx = rel_i
                        break
                elif is_meta_row:
                    # Capture per-well metadata rows (Treatment, Concentration, Dose, Group, Condition)
                    # placed above electrophysiological metrics (numeric or string) without triggering footer stop.
                    col_key = "treatment" if low == "treatment" else m_name
                    raw_vals = [cells[j] if j < len(cells) else "" for j, _ in well_positions]
                    if any(raw_vals):
                        num_vals: List[float] = []
                        all_nonempty_numeric = True
                        for rv in raw_vals:
                            if not rv:
                                num_vals.append(np.nan)
                            else:
                                try:
                                    num_vals.append(_parse_float_locale(rv, decimal_comma=decimal_comma))
                                except ValueError:
                                    all_nonempty_numeric = False
                                    break
                        if all_nonempty_numeric:
                            for (_, w), fv in zip(well_positions, num_vals):
                                metrics_by_well[w][col_key] = fv
                        else:
                            for (_, w), rv in zip(well_positions, raw_vals):
                                metrics_by_well[w][col_key] = rv if rv else np.nan
                    continue
                elif low.startswith("plate ") or low.startswith("measurement"):
                    continue
                if m_name in seen_metrics:
                    continue
                vals = []
                any_numeric = False
                all_na_like = True
                has_well_cells = len(cells) >= (max(j for j, _ in well_positions) + 1)
                for j, w in well_positions:
                    raw_v = cells[j] if j < len(cells) else ""
                    try:
                        fv = _parse_float_locale(raw_v, decimal_comma=decimal_comma)
                        any_numeric = True
                        all_na_like = False
                    except ValueError:
                        fv = np.nan
                        if raw_v.strip().lower() not in _NA_TOKENS:
                            all_na_like = False
                    vals.append((w, fv))
                # Keep numeric rows AND genuine all-NA metric rows (e.g. Synchrony Index on a silent plate)
                # that span all well columns, while ignoring single-cell section banners.
                if any_numeric or (seen_metrics and has_well_cells and all_na_like):
                    seen_metrics.add(m_name)
                    for w, fv in vals:
                        metrics_by_well[w][m_name] = fv
            return pd.DataFrame(list(metrics_by_well.values())), next_idx

        if not all_well_blocks:
            df, _ = _parse_transposed_block(header_idx)
        else:
            block_frames: List[pd.DataFrame] = []
            scan_idx = header_idx
            b_idx = 0
            last_banner = ""
            while scan_idx < len(parsed_rows):
                cells = [c.strip() for c in parsed_rows[scan_idx]]
                well_hits = [c for c in cells[1:] if _WELL_TOKEN_RE.match(c)]
                if len(well_hits) >= 3:
                    hdr_c0 = cells[0].lower() if cells else ""
                    banner_low = last_banner.lower()
                    is_excluded = (
                        any(hdr_c0.startswith(pref) for pref in _skip_block_prefixes)
                        or any(banner_low.startswith(pref) for pref in _skip_block_prefixes)
                    )
                    blk_df, next_idx = _parse_transposed_block(scan_idx)
                    if not is_excluded and len(blk_df.columns) > 1:
                        blk_df.insert(0, "block_idx", b_idx)
                        block_frames.append(blk_df)
                        b_idx += 1
                    last_banner = ""
                    scan_idx = max(next_idx, scan_idx + 1)
                else:
                    if cells and cells[0]:
                        last_banner = cells[0]
                    scan_idx += 1
            df = pd.concat(block_frames, ignore_index=True) if block_frames else pd.DataFrame(columns=["block_idx", "well_id"])
    else:
        df = pd.read_csv(
            p,
            sep=delimiter,
            decimal="," if decimal_comma else ".",
            na_values=["NA", "NaN", "", "nan", "N/A"],
        )
        df.columns = [_clean_metric_name(c) for c in df.columns]
        if well_col is None:
            for cand in ("well_id", "WellID", "Well", "well", "Well ID"):
                if cand in df.columns:
                    well_col = cand
                    break
        if well_col is not None and well_col in df.columns:
            df["well_id"] = df[well_col].map(_normalize_well_id)

    if "plate_id" not in df.columns:
        df["plate_id"] = plate_id if plate_id is not None else p.stem
    elif plate_id is not None:
        df["plate_id"] = plate_id
    return df.reset_index(drop=True)


def load_axion_spike_list_csv(
    path: str | pathlib.Path,
    exclude_channels: Optional[Sequence[str]] = None,
    duration_sec: Optional[float] = None,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], float]:
    """Load an Axion BioSystems AxIS ``*_spike_list.csv`` directly into per-well spike trains.

    Auto-detects standard AxIS column names:
      - Time column: ``Time (s)``, ``Time``, ``time_sec``, ``Timestamp``
      - Electrode/channel column: ``Electrode``, ``Channel``, ``electrode``, ``channel``
        (format ``A1_11``, ``B4_23``, etc., where the prefix before ``_`` is the well ID)

    Returns
    -------
    spikes_by_well : dict[str, dict[str, ndarray]]
        Nested mapping ``{well_id: {channel_id: sorted_spike_times_sec}}``, directly consumable by
        :func:`meavalidate.extract_window_features_from_unit`.
    duration_sec : float
        Recording duration in seconds (explicitly supplied or inferred from max spike timestamp).
    """
    p = pathlib.Path(path)
    time_cands = ("time (s)", "time", "time_sec", "timestamp", "timestamp (s)")
    ch_cands = ("electrode", "channel", "electrode_id", "channel_id")

    # Auto-detect delimiter (comma vs European semicolon) and decimal separator from leading lines
    raw_head_lines: List[str] = []
    with p.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        for _ in range(120):
            line = fh.readline()
            if not line:
                break
            if line.strip():
                raw_head_lines.append(line)
    delimiter, decimal_comma = _detect_csv_format(raw_head_lines) if raw_head_lines else (",", False)

    # Scan up to 100 leading lines to skip optional AxIS metadata preamble and locate exact columns
    header_row_idx: Optional[int] = None
    time_col: Optional[str] = None
    ch_col: Optional[str] = None
    first_cols: List[str] = []
    with p.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter=delimiter)
        for idx, row in enumerate(reader):
            if idx >= 100:
                break
            if idx == 0:
                first_cols = row
            cmap = {c.strip().lower(): c for c in row if c.strip()}
            tc = next((cmap[c] for c in time_cands if c in cmap), None)
            cc = next((cmap[c] for c in ch_cands if c in cmap), None)
            if tc is not None and cc is not None:
                header_row_idx = idx
                time_col = tc
                ch_col = cc
                break

    if header_row_idx is None or time_col is None or ch_col is None:
        raise ValueError(
            f"Could not identify time/electrode columns in {p}; found columns: {first_cols}"
        )

    # Read only the two required columns so multi-GB AxIS spike lists do not load unused waveform/amplitude columns
    df = pd.read_csv(
        p,
        sep=delimiter,
        decimal="," if decimal_comma else ".",
        skiprows=header_row_idx,
        usecols=[time_col, ch_col],
        encoding="utf-8-sig",
        low_memory=False,
    )

    times_all = pd.to_numeric(df[time_col], errors="coerce")
    ch_all = df[ch_col].astype(str).str.strip()
    valid = np.isfinite(times_all.to_numpy(dtype=np.float64)) & (ch_all != "")
    sub = pd.DataFrame({"ch": ch_all[valid], "t": times_all[valid].to_numpy(dtype=np.float64)})

    if exclude_channels:
        excl = set(str(c).strip() for c in exclude_channels)
        sub = sub[~sub["ch"].isin(excl)]

    if sub.empty:
        return {}, float(duration_sec or 0.0)

    sub["well"] = sub["ch"].str.split("_").str[0].map(_normalize_well_id)
    t_max = float(sub["t"].max())
    dur = float(duration_sec) if duration_sec is not None else t_max

    spikes_by_well: Dict[str, Dict[str, np.ndarray]] = {}
    for (w, ch), grp in sub.groupby(["well", "ch"], sort=True):
        spikes_by_well.setdefault(str(w), {})[str(ch)] = np.sort(grp["t"].to_numpy(dtype=np.float64))
    return spikes_by_well, dur


def spikes_from_spikeinterface(
    sorting: Any,
    segment_index: int = 0,
    unit_ids: Optional[Sequence[Any]] = None,
    duration_sec: Optional[float] = None,
    group_by_property: Optional[str] = None,
    exclude_noise: bool = False,
    zero_origin: bool = False,
) -> Tuple[Dict[str, Any], float]:
    """Convert any SpikeInterface ``BaseSorting`` or ``SortingAnalyzer`` (duck-typed) into
    ``{unit_id: spike_times_sec}``.

    Works with any ``BaseSorting`` (implementing ``get_unit_ids()``, ``get_unit_spike_train(...)``,
    and ``get_sampling_frequency()``) or SpikeInterface ``SortingAnalyzer`` (automatically unwrapping
    ``analyzer.sorting``) without requiring ``spikeinterface`` as a mandatory install. Uses
    SpikeInterface's canonical ``return_times=True`` API when supported (preserving registered
    recording ``t_start`` and custom time vectors), falling back cleanly to frame division by ``fs``.

    Parameters
    ----------
    group_by_property : str, optional
        Optional unit property name (e.g., ``'group'`` or ``'well_id'``) retrieved via
        ``sorting.get_property(group_by_property)`` to return nested
        ``{group_val: {unit_id: spike_times_sec}}`` for multi-well MEA sortings.
    exclude_noise : bool, default False
        If True and the sorting exposes a ``'quality'`` or ``'KSLabel'`` unit property, drops
        units labeled ``'noise'`` (case-insensitive) before feature extraction.
    zero_origin : bool, default False
        If True, shifts returned spike times to start at ``0.0 s`` (using the attached recording's
        ``get_start_time(segment_index)`` if available, otherwise the earliest spike timestamp) so
        offset session recordings align directly with ``extract_window_features_from_unit(..., t_start=0.0)``
        and ``duration_sec`` reflects elapsed recording duration rather than raw clock offset.
    """
    orig_obj = sorting
    if not hasattr(sorting, "get_unit_spike_train") and hasattr(sorting, "sorting"):
        sorting = sorting.sorting
    for req in ("get_unit_ids", "get_unit_spike_train", "get_sampling_frequency"):
        if not hasattr(sorting, req):
            raise TypeError(f"Expected a SpikeInterface-compatible sorting or SortingAnalyzer implementing {req}().")

    fs = float(sorting.get_sampling_frequency())
    if fs <= 0:
        raise ValueError(f"Invalid sampling frequency from sorting: {fs}")
    all_uids = list(sorting.get_unit_ids())
    uid_to_idx = {uid: i for i, uid in enumerate(all_uids)}
    uids = list(unit_ids) if unit_ids is not None else all_uids

    def _get_prop(prop_name: str) -> Optional[List[Any]]:
        if hasattr(sorting, "get_property"):
            try:
                vals = sorting.get_property(prop_name)
                if vals is not None and len(vals) == len(all_uids):
                    return list(vals)
            except Exception:
                pass
        if hasattr(sorting, "get_unit_property"):
            try:
                return [sorting.get_unit_property(uid, prop_name) for uid in all_uids]
            except Exception:
                pass
        return None

    # Optional noise-unit curation filter
    if exclude_noise:
        for qprop in ("quality", "KSLabel", "curation_label"):
            qvals = _get_prop(qprop)
            if qvals is not None:
                uids = [
                    uid for uid in uids
                    if str(qvals[uid_to_idx[uid]]).strip().lower() != "noise"
                ]
                break

    # Optional group/well property extraction
    group_map: Optional[Dict[Any, str]] = None
    if group_by_property is not None:
        gvals = _get_prop(group_by_property)
        if gvals is None:
            raise KeyError(
                f"Property {group_by_property!r} missing or misaligned on sorting "
                "(requires sorting.get_property() or sorting.get_unit_property())."
            )
        group_map = {uid: str(gvals[uid_to_idx[uid]]).strip() for uid in uids}

    spikes_flat: Dict[str, np.ndarray] = {}
    t_min: Optional[float] = None
    t_max = 0.0
    for uid in uids:
        try:
            train = sorting.get_unit_spike_train(
                unit_id=uid, segment_index=segment_index, return_times=True
            )
            arr = np.sort(np.asarray(train, dtype=np.float64).ravel())
        except TypeError:
            train = sorting.get_unit_spike_train(unit_id=uid, segment_index=segment_index)
            arr = np.sort(np.asarray(train, dtype=np.float64).ravel() / fs)
        if arr.size > 0:
            t_min = float(arr[0]) if t_min is None else min(t_min, float(arr[0]))
            t_max = max(t_max, float(arr[-1]))
        spikes_flat[str(uid)] = arr

    if zero_origin:
        origin: Optional[float] = None
        rec_obj = getattr(orig_obj, "recording", None) or getattr(sorting, "_recording", None)
        if rec_obj is not None and hasattr(rec_obj, "get_start_time"):
            try:
                origin = float(rec_obj.get_start_time(segment_index=segment_index))
            except TypeError:
                try:
                    origin = float(rec_obj.get_start_time())
                except Exception:
                    origin = None
            except Exception:
                origin = None
        if origin is None:
            origin = t_min if t_min is not None else 0.0
        if origin != 0.0:
            for k_u, arr in spikes_flat.items():
                spikes_flat[k_u] = arr - origin
            t_max = max(0.0, t_max - origin)

    dur = float(duration_sec) if duration_sec is not None else t_max
    if group_map is None:
        return spikes_flat, dur

    out_grouped: Dict[str, Dict[str, np.ndarray]] = {}
    for uid in uids:
        gkey = group_map[uid]
        out_grouped.setdefault(gkey, {})[str(uid)] = spikes_flat[str(uid)]
    return out_grouped, dur


def _resolve_nwb_column_values(f: h5py.File, ds: h5py.Dataset) -> List[str]:
    """Resolve string, bytes, numeric, HDF5 object-reference (e.g. ``electrode_group``),
    or NWB ``DynamicTableRegion`` column entries into human-readable group labels.
    """
    raw = ds[:]
    # Case 1: NWB DynamicTableRegion (integer row indices pointing to a target table attr)
    table_ref = ds.attrs.get("table", None)
    if isinstance(table_ref, h5py.Reference) and bool(table_ref) and np.issubdtype(raw.dtype, np.integer):
        target_tbl = f[table_ref]
        label_col = next(
            (c for c in ("group_name", "location", "label", "well_id", "group", "id") if c in target_tbl),
            None,
        )
        if label_col is not None:
            target_labels = _resolve_nwb_column_values(f, target_tbl[label_col])
            return [
                target_labels[int(idx)] if 0 <= int(idx) < len(target_labels) else f"row_{int(idx)}"
                for idx in raw
            ]

    out: List[str] = []
    for v in raw:
        if isinstance(v, h5py.Reference):
            if not bool(v):
                out.append("unassigned")
            else:
                obj = f[v]
                name = getattr(obj, "name", "") or ""
                out.append(name.rsplit("/", 1)[-1] if name else "unassigned")
        elif isinstance(v, (bytes, np.bytes_)):
            out.append(v.decode("utf-8", errors="replace").strip())
        else:
            out.append(str(v).strip())
    return out


def spikes_from_nwb(
    path: str | pathlib.Path,
    units_path: str = "units",
    group_by_column: Optional[str] = None,
    duration_sec: Optional[float] = None,
    zero_origin: bool = False,
) -> Tuple[Dict[str, Any], float]:
    """Read spike trains from a Neurodata Without Borders (``.nwb``) HDF5 file using ``h5py``.

    Reads standard NWB DynamicTable ragged arrays ``<units_path>/spike_times`` and
    ``<units_path>/spike_times_index`` (plus optional ``id`` and ``group_by_column``, e.g.,
    ``'well_id'``, ``'electrode_group'`` HDF5 references, or ``'electrodes'`` DynamicTableRegion).

    Parameters
    ----------
    zero_origin : bool, default False
        If True, shifts all spike times by ``-min(spike_times)`` so recordings referenced to a
        non-zero session clock align directly with ``extract_window_features_from_unit(..., t_start=0.0)``
        and inferred ``duration_sec`` equals the elapsed span ``max - min``.

    Returns
    -------
    spikes : dict
        - If ``group_by_column`` is None: ``{unit_id: sorted_spike_times_sec}``.
        - If ``group_by_column`` is provided: ``{group_val: {unit_id: sorted_spike_times_sec}}``.
    duration_sec : float
        Recording duration in seconds (explicitly supplied or inferred from max spike time).
    """
    p = pathlib.Path(path)
    with h5py.File(p, "r") as f:
        if units_path not in f:
            raise KeyError(f"NWB group {units_path!r} not found in {p}; top-level keys: {list(f.keys())}")
        ugrp = f[units_path]
        if "spike_times" not in ugrp or "spike_times_index" not in ugrp:
            raise KeyError(f"NWB '{units_path}' must contain 'spike_times' and 'spike_times_index'.")
        all_times = np.asarray(ugrp["spike_times"][:], dtype=np.float64).ravel()
        idx_ends = np.asarray(ugrp["spike_times_index"][:], dtype=np.int64).ravel()
        n_units = int(idx_ends.size)

        if "id" in ugrp:
            unit_ids = _resolve_nwb_column_values(f, ugrp["id"])
        else:
            unit_ids = [f"u{i}" for i in range(n_units)]

        group_vals: Optional[List[str]] = None
        if group_by_column is not None:
            if group_by_column not in ugrp:
                raise KeyError(f"Column {group_by_column!r} not found in NWB '{units_path}'.")
            resolved_g = _resolve_nwb_column_values(f, ugrp[group_by_column])
            idx_col = f"{group_by_column}_index"
            if len(resolved_g) != n_units and idx_col in ugrp:
                # Ragged NWB DynamicTableRegion (e.g. units/electrodes + units/electrodes_index)
                g_ends = np.asarray(ugrp[idx_col][:], dtype=np.int64).ravel()
                per_unit_g: List[str] = []
                g_st = 0
                for g_en in g_ends:
                    g_en_i = int(g_en)
                    slice_vals = resolved_g[g_st:g_en_i]
                    per_unit_g.append(slice_vals[0] if slice_vals else "unassigned")
                    g_st = g_en_i
                group_vals = per_unit_g
            else:
                group_vals = resolved_g

    if zero_origin and all_times.size > 0:
        all_times = all_times - float(np.min(all_times))
    t_max = float(np.max(all_times)) if all_times.size > 0 else 0.0
    dur = float(duration_sec) if duration_sec is not None else t_max

    if group_vals is None:
        out_flat: Dict[str, np.ndarray] = {}
        start = 0
        for uid, end in zip(unit_ids, idx_ends):
            end_i = int(end)
            out_flat[uid] = np.sort(all_times[start:end_i])
            start = end_i
        return out_flat, dur

    out_grouped: Dict[str, Dict[str, np.ndarray]] = {}
    start = 0
    for uid, gval, end in zip(unit_ids, group_vals, idx_ends):
        end_i = int(end)
        out_grouped.setdefault(gval, {})[uid] = np.sort(all_times[start:end_i])
        start = end_i
    return out_grouped, dur


def _decode_h5_str(val: Any) -> str:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="replace").strip()
    return str(val).strip()


def spikes_from_mcs_h5(
    path: str | pathlib.Path,
    recording_index: int = 0,
    stream_index: int = 0,
    duration_sec: Optional[float] = None,
    group_by_well: Optional[bool] = None,
    stream_type: str = "auto",
) -> Tuple[Dict[str, Any], float]:
    """Read spike timestamps from a Multi Channel Systems (MCS) HDF5 file (``.h5``) using ``h5py``.

    Supports both standard MCS-HDF5 spike-export stream layouts:
      - **TimeStampStream:** ``/Data/Recording_<recording_index>/TimeStampStream/Stream_<stream_index>/TimeStampEntity_*``
        with ``InfoTimeStamp`` metadata.
      - **SegmentStream (MCS Spike Cutouts):** ``/Data/Recording_<recording_index>/SegmentStream/Stream_<stream_index>/SegmentData_ts_*``
        with ``InfoSegment`` metadata (selected automatically when ``stream_type='auto'`` and no
        ``TimeStampStream`` is present, or explicitly via ``stream_type='segment'``).

    Converts timestamps to sorted seconds via ``Exponent`` metadata when present (defaulting to
    standard MCS microseconds ``1e-6 s``), and labels channels from ``InfoTimeStamp`` / ``InfoSegment``
    (``Label`` or ``SourceChannelLabels``).

    Multiwell-MEA safety:
      When ``group_by_well`` is None (default auto-detect), automatically groups channels into
      ``{well_id: {ch_label: spike_times_sec}}`` if metadata declares ``>= 2`` distinct
      ``GroupID`` / ``Well`` values OR channel labels carry explicit ``<Well>_<Electrode>``
      tokens (e.g. ``A1_12``, ``B2_34`` across ``>= 2`` wells), preventing cross-well STTC and
      network-burst pooling on 24-/96-well MCS Multiwell-MEA plates while keeping single-well
      60-electrode recordings flat ``{ch_label: spike_times_sec}``.
    """
    if stream_type not in ("auto", "timestamp", "segment"):
        raise ValueError(f"Unsupported stream_type={stream_type!r}; choose 'auto', 'timestamp', or 'segment'.")

    p = pathlib.Path(path)
    ts_path = f"Data/Recording_{recording_index}/TimeStampStream/Stream_{stream_index}"
    seg_path = f"Data/Recording_{recording_index}/SegmentStream/Stream_{stream_index}"
    with h5py.File(p, "r") as f:
        if stream_type == "timestamp":
            if ts_path not in f:
                raise KeyError(f"MCS TimeStampStream path {ts_path!r} not found in {p}.")
            chosen_kind, stream_path = "timestamp", ts_path
        elif stream_type == "segment":
            if seg_path not in f:
                raise KeyError(f"MCS SegmentStream path {seg_path!r} not found in {p}.")
            chosen_kind, stream_path = "segment", seg_path
        else:
            if ts_path in f:
                chosen_kind, stream_path = "timestamp", ts_path
            elif seg_path in f:
                chosen_kind, stream_path = "segment", seg_path
            else:
                raise KeyError(
                    f"Neither MCS TimeStampStream ({ts_path!r}) nor SegmentStream ({seg_path!r}) found in {p}."
                )

        sgrp = f[stream_path]
        rec_grp = f[f"Data/Recording_{recording_index}"]

        info_key = "InfoTimeStamp" if chosen_kind == "timestamp" else "InfoSegment"
        ds_prefix = "TimeStampEntity_" if chosen_kind == "timestamp" else "SegmentData_ts_"
        id_candidates = (
            ("TimeStampEntityID", "EntityID", "ChannelID")
            if chosen_kind == "timestamp"
            else ("SegmentID", "EntityID", "ChannelID")
        )

        # Optional channel-label, well/GroupID, and time-scale lookup from InfoTimeStamp / InfoSegment
        label_by_eid: Dict[str, str] = {}
        well_by_eid: Dict[str, str] = {}
        scale_by_eid: Dict[str, float] = {}
        if info_key in sgrp:
            info = sgrp[info_key][:]
            fields = info.dtype.names or ()
            id_field = next((c for c in id_candidates if c in fields), None)
            lbl_field = next((c for c in ("Label", "SourceChannelLabels", "SourceChannelIDs") if c in fields), None)
            grp_field = next((c for c in ("Well", "WellID", "GroupID") if c in fields), None)
            exp_field = next((c for c in ("Exponent", "TimeExponent") if c in fields), None)
            if id_field is not None:
                for row in info:
                    eid = (
                        str(int(row[id_field]))
                        if np.issubdtype(type(row[id_field]), np.integer)
                        else _decode_h5_str(row[id_field])
                    )
                    if lbl_field is not None:
                        lbl = _decode_h5_str(row[lbl_field])
                        if lbl:
                            label_by_eid[eid] = lbl
                    if grp_field is not None:
                        gv = row[grp_field]
                        g_str = (
                            f"well_{int(gv)}"
                            if np.issubdtype(type(gv), np.integer)
                            else _normalize_well_id(_decode_h5_str(gv))
                        )
                        if g_str:
                            well_by_eid[eid] = g_str
                    if exp_field is not None:
                        try:
                            exp_v = int(row[exp_field])
                            scale_by_eid[eid] = float(10.0 ** exp_v)
                        except (ValueError, TypeError):
                            pass

        spikes_by_ch: Dict[str, np.ndarray] = {}
        well_for_ch: Dict[str, Optional[str]] = {}
        t_max = 0.0
        for key in sorted(sgrp.keys()):
            if not key.startswith(ds_prefix):
                continue
            eid = key.split(ds_prefix, 1)[1]
            ch_label = label_by_eid.get(eid, f"ch_{eid}")
            ts_scale = scale_by_eid.get(eid, 1e-6)
            arr_raw = np.asarray(sgrp[key][:], dtype=np.float64).ravel()
            arr_sec = np.sort(arr_raw * ts_scale)
            if arr_sec.size > 0:
                t_max = max(t_max, float(arr_sec[-1]))
            spikes_by_ch[ch_label] = arr_sec
            # Resolve well from explicit underscore token (A1_12) first, then Info GroupID/Well
            if _ELECTRODE_TOKEN_RE.match(ch_label):
                well_for_ch[ch_label] = _normalize_well_id(ch_label.split("_", 1)[0])
            elif eid in well_by_eid:
                well_for_ch[ch_label] = well_by_eid[eid]
            else:
                well_for_ch[ch_label] = None

        if duration_sec is not None:
            dur = float(duration_sec)
        elif "Duration" in rec_grp.attrs:
            dur = float(rec_grp.attrs["Duration"]) * 1e-6
        else:
            dur = t_max

    distinct_wells = {w for w in well_for_ch.values() if w is not None}
    should_group = group_by_well if group_by_well is not None else (len(distinct_wells) >= 2)
    if should_group:
        out_multi: Dict[str, Dict[str, np.ndarray]] = {}
        for ch_lbl, arr in spikes_by_ch.items():
            w_key = well_for_ch.get(ch_lbl) or "well_0"
            out_multi.setdefault(w_key, {})[ch_lbl] = arr
        return out_multi, dur
    return spikes_by_ch, dur


def spikes_from_maxwell_h5(
    path: str | pathlib.Path,
    well_id: Optional[str] = None,
    rec_name: str = "rec0000",
    sampling_rate_hz: Optional[float] = None,
    duration_sec: Optional[float] = None,
    zero_origin: bool = True,
    start_frame: Optional[int] = None,
) -> Tuple[Dict[str, Any], float]:
    """Read spike timestamps from a MaxWell Biosystems MaxOne / MaxTwo HDF5 file (``.raw.h5`` / ``.h5``).

    Auto-detects all standard MaxLab Live HDF5 layouts:
      1. **Multi-well (MaxTwo ``wells/``):** ``wells/<well00X>/<rec_name>/spikes`` or ``wells/<well00X>/spikes``
      2. **Multi-well or single-well (MaxLab Live ``data_store/``):** ``data_store/data0000/spikes``,
         ``data_store/data0001/spikes``, … (returns ``{well_key: {ch: times}}`` when ``>= 2`` streams
         exist and ``well_id is None``, or flat ``{ch: times}`` for single-stream files).
      3. **Single-well (legacy MaxOne):** ``proc0/spikeTimes`` or root ``spikes``.

    Origin & leading-silence preservation:
      When ``zero_origin=True``, prefers exact recording ``start_frame`` (explicit parameter, or
      automatically read from ``groups/routed/frame_nos[0]`` / ``frame_nos[0]`` / ``attrs['start_frame']``)
      in exact ``int64`` arithmetic so silent leading periods are preserved and wells remain synchronized.
      Falls back to ``min(frameno)`` only when no recording start-frame metadata is present in the HDF5 group.
    """
    p = pathlib.Path(path)

    def _read_fs(grp: h5py.Group, root: h5py.File) -> float:
        if sampling_rate_hz is not None:
            fs_v = float(sampling_rate_hz)
            if fs_v <= 0:
                raise ValueError(f"sampling_rate_hz must be > 0, got {fs_v}")
            return fs_v
        for cand in (grp, root):
            if "settings" in cand and "sampling" in cand["settings"]:
                v = np.asarray(cand["settings"]["sampling"][:]).ravel()
                if v.size > 0 and float(v[0]) > 0:
                    return float(v[0])
            if "sampling" in cand.attrs and float(cand.attrs["sampling"]) > 0:
                return float(cand.attrs["sampling"])
        return 20000.0

    def _read_h5_checked(ds: h5py.Dataset, idx: Any = slice(None)) -> Any:
        try:
            return ds[idx]
        except OSError as exc:
            msg = str(exc).lower()
            if any(tok in msg for tok in ("filter", "decompress", "plugin", "codec")):
                raise OSError(
                    f"Failed to read compressed MaxWell HDF5 dataset '{ds.name}' in {p}: {exc}. "
                    "Install `hdf5plugin` / MaxWell's HDF5 compression plugin, or load via SpikeInterface "
                    "and pass the sorting to `spikes_from_spikeinterface()`."
                ) from exc
            raise

    def _read_start_frame_and_dur(grp: h5py.Group, root: h5py.File, fs: float) -> Tuple[Optional[int], Optional[float]]:
        if start_frame is not None:
            return int(start_frame), None
        for cand in (grp, root):
            for fn_path in ("groups/routed/frame_nos", "frame_nos"):
                if fn_path in cand:
                    fn_ds = cand[fn_path]
                    if fn_ds.size > 0:
                        f0 = int(_read_h5_checked(fn_ds, 0))
                        f_last = int(_read_h5_checked(fn_ds, -1))
                        f_span = max(f_last - f0, int(fn_ds.size))
                        f_dur = float(f_span) / fs
                        return f0, f_dur
            for attr_k in ("start_frame", "first_frame"):
                if attr_k in cand.attrs:
                    return int(cand.attrs[attr_k]), None
        return None, None

    def _extract_spikes_ds(
        ds: h5py.Dataset,
        grp: h5py.Group,
        root: h5py.File,
        fs: float,
    ) -> Tuple[Dict[str, np.ndarray], float]:
        arr = _read_h5_checked(ds)
        fields = arr.dtype.names or ()
        if "frameno" not in fields or "channel" not in fields:
            raise KeyError(f"Expected 'frameno' and 'channel' fields in MaxWell spikes dataset, got {fields}")
        frames_i64 = np.asarray(arr["frameno"], dtype=np.int64).ravel()
        chans = np.asarray(arr["channel"], dtype=np.int64).ravel()
        f0_meta, dur_meta = _read_start_frame_and_dur(grp, root, fs)
        if frames_i64.size == 0:
            return {}, float(dur_meta or 0.0)
        if zero_origin:
            origin = f0_meta if f0_meta is not None else int(np.min(frames_i64))
            frames_rel = (frames_i64 - origin).astype(np.float64)
        else:
            frames_rel = frames_i64.astype(np.float64)
        times = frames_rel / fs
        t_max_local = float(np.max(times))
        if dur_meta is not None:
            t_max_local = max(t_max_local, dur_meta)
        out_ch: Dict[str, np.ndarray] = {}
        for ch_val in np.unique(chans):
            out_ch[str(int(ch_val))] = np.sort(times[chans == ch_val])
        return out_ch, t_max_local

    with h5py.File(p, "r") as f:
        if "wells" in f:
            wells_grp = f["wells"]
            target_wells = [well_id] if well_id is not None else sorted(wells_grp.keys())
            out_multi: Dict[str, Dict[str, np.ndarray]] = {}
            t_max = 0.0
            for wkey in target_wells:
                if wkey not in wells_grp:
                    raise KeyError(f"Well {wkey!r} not found under 'wells' in {p}; available: {list(wells_grp.keys())}")
                wgrp = wells_grp[wkey]
                if rec_name in wgrp and "spikes" in wgrp[rec_name]:
                    rgrp = wgrp[rec_name]
                    ds = rgrp["spikes"]
                elif "spikes" in wgrp:
                    rgrp = wgrp
                    ds = wgrp["spikes"]
                else:
                    raise KeyError(f"No 'spikes' dataset found under wells/{wkey} (or wells/{wkey}/{rec_name}) in {p}.")
                fs = _read_fs(rgrp, f)
                ch_map, tm = _extract_spikes_ds(ds, rgrp, f, fs)
                t_max = max(t_max, tm)
                out_multi[wkey] = ch_map
            dur = float(duration_sec) if duration_sec is not None else t_max
            if well_id is not None:
                return out_multi[well_id], dur
            return out_multi, dur

        if "data_store" in f:
            ds_root = f["data_store"]
            stream_keys = [
                k for k in sorted(ds_root.keys())
                if isinstance(ds_root[k], h5py.Group) and "spikes" in ds_root[k]
            ]
            if stream_keys:
                if len(stream_keys) == 1 and well_id is None:
                    rgrp = ds_root[stream_keys[0]]
                    fs = _read_fs(rgrp, f)
                    ch_map, tm = _extract_spikes_ds(rgrp["spikes"], rgrp, f, fs)
                    dur = float(duration_sec) if duration_sec is not None else tm
                    return ch_map, dur
                out_ds: Dict[str, Dict[str, np.ndarray]] = {}
                t_max = 0.0
                for skey in stream_keys:
                    rgrp = ds_root[skey]
                    if "well_id" in rgrp.attrs:
                        w_lbl = _decode_h5_str(rgrp.attrs["well_id"])
                    elif "well_id" in rgrp:
                        raw_wid = np.asarray(rgrp["well_id"][:]).ravel()
                        w_lbl = _decode_h5_str(raw_wid[0]) if raw_wid.size > 0 else skey
                    else:
                        w_lbl = skey
                    if well_id is not None and w_lbl != well_id and skey != well_id:
                        continue
                    fs = _read_fs(rgrp, f)
                    ch_map, tm = _extract_spikes_ds(rgrp["spikes"], rgrp, f, fs)
                    t_max = max(t_max, tm)
                    out_ds[w_lbl] = ch_map
                if well_id is not None:
                    if not out_ds:
                        raise KeyError(f"Well {well_id!r} not found under 'data_store' in {p}; streams: {stream_keys}")
                    only_key = next(iter(out_ds.keys()))
                    return out_ds[only_key], float(duration_sec) if duration_sec is not None else t_max
                return out_ds, float(duration_sec) if duration_sec is not None else t_max

        for path_cand in ("proc0/spikeTimes", "spikes"):
            if path_cand in f:
                ds = f[path_cand]
                fs = _read_fs(ds.parent, f)
                ch_map, tm = _extract_spikes_ds(ds, ds.parent, f, fs)
                dur = float(duration_sec) if duration_sec is not None else tm
                return ch_map, dur

        raise KeyError(
            f"Could not locate MaxWell spike dataset in {p}; expected 'wells/.../spikes', "
            "'data_store/data*/spikes', or 'proc0/spikeTimes'."
        )


_DISALLOWED_PICKLE_OPCODES = frozenset({
    "GLOBAL",
    "STACK_GLOBAL",
    "REDUCE",
    "BUILD",
    "INST",
    "OBJ",
    "NEWOBJ",
    "NEWOBJ_EX",
    "EXT1",
    "EXT2",
    "EXT4",
    "PERSID",
    "BINPERSID",
})


class _PrimitiveOnlyUnpickler(pickle.Unpickler):
    """Restricted unpickler allowing zero class/global imports (pure Python primitives only)."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"Disallowed pickle global {module}.{name}")


def _safe_unpickle_primitives(raw: bytes) -> Optional[Any]:
    """Decode PyTables protocol 0-5 pickled dicts/lists/scalars with zero code execution risk."""
    try:
        for opcode, _arg, _pos in pickletools.genops(raw):
            if opcode.name in _DISALLOWED_PICKLE_OPCODES:
                return None
        return _PrimitiveOnlyUnpickler(io.BytesIO(raw)).load()
    except Exception:
        return None


def _decode_cl_attr_value(val: Any) -> Any:
    """Safely decode HDF5 / PyTables metadata values (incl. pickled dicts) without RCE risk."""
    if isinstance(val, np.generic):
        val = val.item()
    if isinstance(val, (bytes, np.bytes_)):
        raw = bytes(val)
        # PyTables serializes Python dicts (e.g. file_format, application) as pickle protocol-0/2+ bytes.
        if raw.startswith((b"(dp", b"\x80", b"}q", b"]q", b"(lp", b"ccopy_reg")):
            unpickled = _safe_unpickle_primitives(raw)
            if unpickled is not None:
                return unpickled
            return raw
        text = raw.decode("utf-8", errors="replace").strip()
        if text.startswith("{") and text.endswith("}"):
            try:
                return json.loads(text)
            except (ValueError, TypeError):
                try:
                    return ast.literal_eval(text)
                except (ValueError, SyntaxError):
                    return text
        return text
    if isinstance(val, str):
        text = val.strip()
        if text.startswith("{") and text.endswith("}"):
            try:
                return json.loads(text)
            except (ValueError, TypeError):
                try:
                    return ast.literal_eval(text)
                except (ValueError, SyntaxError):
                    return text
        return text
    return val


def _extract_cl_spikes_array(
    raw_spikes: Any,
    *,
    fs: float,
    zero_origin: bool,
    relative_to_start: bool,
    explicit_start_timestamp: Optional[int],
    attr_start_timestamp: Optional[int],
    exclude_channels: Optional[Sequence[int | str]],
    duration_sec: Optional[float],
    inferred_dur_sec: Optional[float],
) -> Tuple[Dict[str, np.ndarray], float]:
    """Normalize a CL1 structured spike array, PyTables ``Table``, or ``Spike`` iterable into seconds."""
    excluded = {str(c).strip() for c in exclude_channels} if exclude_channels is not None else set()

    if isinstance(raw_spikes, tuple) and len(raw_spikes) == 2:
        # Fast pre-sliced (timestamps, channels) pair — avoids reading 75-float waveform snippets
        ts_arr = np.asarray(raw_spikes[0], dtype=np.int64).ravel()
        ch_arr = np.asarray(raw_spikes[1], dtype=np.int64).ravel()
    elif hasattr(raw_spikes, "col") and hasattr(raw_spikes, "colnames"):
        # PyTables tables.table.Table (from live cl.RecordingView.spikes)
        cols = tuple(raw_spikes.colnames)
        if "timestamp" not in cols or "channel" not in cols:
            raise KeyError(
                f"Expected 'timestamp' and 'channel' columns in Cortical Labs spikes table, got {cols}"
            )
        ts_arr = np.asarray(raw_spikes.col("timestamp"), dtype=np.int64).ravel()
        ch_arr = np.asarray(raw_spikes.col("channel"), dtype=np.int64).ravel()
    elif isinstance(raw_spikes, np.ndarray) and (raw_spikes.dtype.names or ()):
        fields = raw_spikes.dtype.names or ()
        if "timestamp" not in fields or "channel" not in fields:
            raise KeyError(
                f"Expected 'timestamp' and 'channel' fields in Cortical Labs spikes dataset, got {fields}"
            )
        ts_arr = np.asarray(raw_spikes["timestamp"], dtype=np.int64).ravel()
        ch_arr = np.asarray(raw_spikes["channel"], dtype=np.int64).ravel()
    elif hasattr(raw_spikes, "dtype") and getattr(raw_spikes.dtype, "names", None):
        fields = raw_spikes.dtype.names or ()
        if "timestamp" not in fields or "channel" not in fields:
            raise KeyError(
                f"Expected 'timestamp' and 'channel' fields in Cortical Labs spikes table, got {fields}"
            )
        ts_arr = np.asarray(raw_spikes["timestamp"], dtype=np.int64).ravel()
        ch_arr = np.asarray(raw_spikes["channel"], dtype=np.int64).ravel()
    else:
        # Duck-typed sequence/iterable of cl.Spike(timestamp=..., channel=...) or dicts
        ts_list: List[int] = []
        ch_list: List[int] = []
        for sp in raw_spikes:
            if isinstance(sp, dict):
                ts_list.append(int(sp["timestamp"]))
                ch_list.append(int(sp["channel"]))
            else:
                ts_list.append(int(sp.timestamp))
                ch_list.append(int(sp.channel))
        ts_arr = np.asarray(ts_list, dtype=np.int64)
        ch_arr = np.asarray(ch_list, dtype=np.int64)

    if ts_arr.size == 0:
        dur_empty = float(duration_sec) if duration_sec is not None else float(inferred_dur_sec or 0.0)
        return {}, dur_empty

    if zero_origin:
        if explicit_start_timestamp is not None:
            origin = int(explicit_start_timestamp)
        elif relative_to_start:
            # CL1 v2 / cl-sdk writes timestamps already relative to frame 0 even when
            # root attr 'start_timestamp' holds the absolute hardware clock offset.
            origin = 0
        elif attr_start_timestamp is not None:
            origin = int(attr_start_timestamp)
        else:
            origin = int(np.min(ts_arr))
        # Exact int64 subtraction before float conversion preserves precision on large uint64 clocks.
        times = (ts_arr - origin).astype(np.float64) / fs
    else:
        times = ts_arr.astype(np.float64) / fs

    t_max = float(np.max(times)) if times.size > 0 else 0.0
    if inferred_dur_sec is not None:
        t_max = max(t_max, float(inferred_dur_sec))
    dur = float(duration_sec) if duration_sec is not None else t_max

    spikes_by_ch: Dict[str, np.ndarray] = {}
    for ch_val in np.unique(ch_arr):
        ch_key = str(int(ch_val))
        if ch_key in excluded:
            continue
        spikes_by_ch[ch_key] = np.sort(times[ch_arr == ch_val])
    return spikes_by_ch, dur


def _resolve_cl_timing(
    attrs: Dict[str, Any],
    *,
    sampling_rate_hz: Optional[float],
    n_sample_frames: Optional[int],
) -> Tuple[float, bool, Optional[int], Optional[float]]:
    """Extract sampling rate, relative-timestamp flag, attr start timestamp, and duration from CL1 metadata."""
    fs: Optional[float] = None
    if sampling_rate_hz is not None:
        fs = float(sampling_rate_hz)
        if fs <= 0:
            raise ValueError(f"sampling_rate_hz must be > 0, got {fs}")
    else:
        for key in ("frames_per_second", "sampling_rate", "sampling_frequency"):
            if key in attrs and attrs[key] is not None:
                try:
                    cand = float(attrs[key])
                    if cand > 0:
                        fs = cand
                        break
                except (ValueError, TypeError):
                    pass
    if fs is None:
        fs = 25000.0  # Documented CL1 / cl-sdk default frame rate (40 us/frame).

    relative_to_start = False
    ff = attrs.get("file_format")
    if isinstance(ff, dict) and "stim_and_spike_timestamps_relative_to_start" in ff:
        relative_to_start = bool(ff["stim_and_spike_timestamps_relative_to_start"])
    elif "stim_and_spike_timestamps_relative_to_start" in attrs:
        relative_to_start = bool(attrs["stim_and_spike_timestamps_relative_to_start"])

    attr_start: Optional[int] = None
    for key in ("start_timestamp", "first_timestamp", "start_frame"):
        if key in attrs and attrs[key] is not None:
            try:
                attr_start = int(attrs[key])
                break
            except (ValueError, TypeError):
                pass

    inferred_dur: Optional[float] = None
    if "duration_seconds" in attrs and attrs["duration_seconds"] is not None:
        try:
            inferred_dur = float(attrs["duration_seconds"])
        except (ValueError, TypeError):
            pass
    if inferred_dur is None and "duration_frames" in attrs and attrs["duration_frames"] is not None:
        try:
            inferred_dur = float(attrs["duration_frames"]) / fs
        except (ValueError, TypeError):
            pass
    if inferred_dur is None and n_sample_frames is not None and n_sample_frames > 0:
        inferred_dur = float(n_sample_frames) / fs

    return fs, relative_to_start, attr_start, inferred_dur


def load_cortical_labs_metadata(path: str | pathlib.Path) -> Dict[str, Any]:
    """Read root-level recording metadata from a Cortical Labs CL1 / ``cl-sdk`` HDF5 (``.h5``) file.

    Returns a plain Python dict containing decoded HDF5 attributes (e.g. ``chip_id``,
    ``cell_batch_id``, ``frames_per_second``, ``channel_count``, ``duration_frames``,
    ``duration_seconds``, ``start_timestamp``, ``file_format``, ``project_id``, ``hostname``)
    suitable for tracking experimental hierarchy columns in ``fit_reml_variance_components()``
    and ``GroupedMEACV``. Uses ``h5py`` directly without requiring ``cl-sdk`` or PyTables.
    """
    p = pathlib.Path(path)
    meta: Dict[str, Any] = {}
    with h5py.File(p, "r") as f:
        for k, v in f.attrs.items():
            # Skip PyTables internal metadata keys unless useful
            if str(k).startswith("PYTABLES_") or str(k) in ("CLASS", "VERSION", "TITLE", "FILTERS"):
                continue
            meta[str(k)] = _decode_cl_attr_value(v)
        # Also pull JSON/key-value attributes stored in an optional 'attributes' group
        if "attributes" in f and isinstance(f["attributes"], h5py.Group):
            for k, v in f["attributes"].attrs.items():
                meta.setdefault(str(k), _decode_cl_attr_value(v))
    return meta


def spikes_from_cortical_labs_recording(
    recording: Any,
    *,
    sampling_rate_hz: Optional[float] = None,
    duration_sec: Optional[float] = None,
    zero_origin: bool = True,
    start_timestamp: Optional[int] = None,
    exclude_channels: Optional[Sequence[int | str]] = None,
) -> Tuple[Dict[str, np.ndarray], float]:
    """Extract sorted per-channel spike times (seconds) from a duck-typed ``cl.RecordingView`` object.

    Zero hard dependency on ``cl-sdk``: accepts any object exposing ``.spikes`` (structured array
    with ``timestamp`` and ``channel`` fields, or iterable of ``Spike(timestamp, channel)`` items)
    and optional ``.attributes``, ``.samples``, ``.duration_frames``, ``.duration_seconds``, or
    ``.start_timestamp`` properties.

    Returns ``({channel_id: sorted_spike_times_sec}, duration_sec)``, ready to pass directly into
    ``extract_window_features_from_unit()``.
    """
    if not hasattr(recording, "spikes"):
        raise TypeError(
            "Expected a Cortical Labs RecordingView-compatible object exposing a '.spikes' attribute."
        )
    attrs_raw = getattr(recording, "attributes", None)
    # Note: cl.recording_view.AttributesView implements collections.abc.Mapping, NOT dict!
    attrs: Dict[str, Any] = dict(attrs_raw) if isinstance(attrs_raw, collections.abc.Mapping) else {}
    for prop in ("frames_per_second", "channel_count", "duration_frames", "duration_seconds", "start_timestamp"):
        if prop not in attrs and hasattr(recording, prop):
            val = getattr(recording, prop)
            if val is not None:
                attrs[prop] = val

    n_sample_frames: Optional[int] = None
    samples_obj = getattr(recording, "samples", None)
    if samples_obj is not None and hasattr(samples_obj, "shape") and len(samples_obj.shape) >= 1:
        n_sample_frames = int(samples_obj.shape[0])

    fs, relative_to_start, attr_start, inferred_dur = _resolve_cl_timing(
        attrs,
        sampling_rate_hz=sampling_rate_hz,
        n_sample_frames=n_sample_frames,
    )
    return _extract_cl_spikes_array(
        recording.spikes,
        fs=fs,
        zero_origin=zero_origin,
        relative_to_start=relative_to_start,
        explicit_start_timestamp=start_timestamp,
        attr_start_timestamp=attr_start,
        exclude_channels=exclude_channels,
        duration_sec=duration_sec,
        inferred_dur_sec=inferred_dur,
    )


def spikes_from_cortical_labs_h5(
    path: str | pathlib.Path,
    *,
    spikes_path: Optional[str] = None,
    sampling_rate_hz: Optional[float] = None,
    duration_sec: Optional[float] = None,
    zero_origin: bool = True,
    start_timestamp: Optional[int] = None,
    exclude_channels: Optional[Sequence[int | str]] = None,
) -> Tuple[Dict[str, np.ndarray], float]:
    """Read spike timestamps from a Cortical Labs CL1 / ``cl-sdk`` HDF5 (``.h5``) recording via ``h5py``.

    Reads standard PyTables-backed CL1 ``.h5`` recordings directly without requiring ``cl-sdk`` or
    PyTables to be installed. Locates the structured ``spikes`` table (fields ``timestamp``,
    ``channel``) at ``spikes_path`` if supplied, or auto-checks ``spikes``, ``data/spikes``, and
    ``recorded_spikes``.

    Origin & leading-silence preservation:
      - Respects ``file_format['stim_and_spike_timestamps_relative_to_start']`` so recordings whose
        timestamps are already relative to frame 0 keep their true leading silence.
      - For absolute ``uint64`` timestamps, subtracts ``start_timestamp`` (explicit argument or
        HDF5 ``start_timestamp`` / ``first_timestamp`` attr) in exact ``int64`` arithmetic before
        converting frames to seconds via ``frames_per_second`` (defaults to CL1's 25,000 Hz).

    Returns ``({channel_id: sorted_spike_times_sec}, duration_sec)``, ready to pass directly into
    ``extract_window_features_from_unit()``.
    """
    p = pathlib.Path(path)
    candidates = (spikes_path,) if spikes_path is not None else ("spikes", "data/spikes", "recorded_spikes")

    with h5py.File(p, "r") as f:
        ds = None
        for cand in candidates:
            if cand in f and isinstance(f[cand], h5py.Dataset):
                ds = f[cand]
                break
        if ds is None:
            raise KeyError(
                f"Could not locate Cortical Labs spikes dataset in {p}; checked {list(candidates)}. "
                f"Top-level keys: {list(f.keys())}. Pass spikes_path=... or pass a live "
                "cl.RecordingView object to spikes_from_cortical_labs_recording()."
            )
        # Read only 'timestamp' and 'channel' columns (skips 75-float waveform snippets per spike!)
        ds_fields = ds.dtype.names or ()
        if "timestamp" not in ds_fields or "channel" not in ds_fields:
            raise KeyError(
                f"Expected 'timestamp' and 'channel' fields in Cortical Labs spikes dataset, got {ds_fields}"
            )
        if ds.shape[0] == 0:
            raw_spikes: Any = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
        else:
            raw_spikes = (ds["timestamp"], ds["channel"])

        attrs: Dict[str, Any] = {}
        for k, v in f.attrs.items():
            attrs[str(k)] = _decode_cl_attr_value(v)
        if "attributes" in f and isinstance(f["attributes"], h5py.Group):
            for k, v in f["attributes"].attrs.items():
                attrs.setdefault(str(k), _decode_cl_attr_value(v))
        # Also pick up group-level timing attrs if spikes lives under a subgroup (e.g. data/spikes)
        if ds.parent != f:
            for k, v in ds.parent.attrs.items():
                attrs.setdefault(str(k), _decode_cl_attr_value(v))

        n_sample_frames: Optional[int] = None
        for s_cand in ("samples", "data/samples"):
            if s_cand in f and isinstance(f[s_cand], h5py.Dataset) and f[s_cand].ndim >= 1:
                n_sample_frames = int(f[s_cand].shape[0])
                break

    fs, relative_to_start, attr_start, inferred_dur = _resolve_cl_timing(
        attrs,
        sampling_rate_hz=sampling_rate_hz,
        n_sample_frames=n_sample_frames,
    )
    return _extract_cl_spikes_array(
        raw_spikes,
        fs=fs,
        zero_origin=zero_origin,
        relative_to_start=relative_to_start,
        explicit_start_timestamp=start_timestamp,
        attr_start_timestamp=attr_start,
        exclude_channels=exclude_channels,
        duration_sec=duration_sec,
        inferred_dur_sec=inferred_dur,
    )
