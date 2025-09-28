# streamlit run app.py

import io
import os
import re
import zipfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==============================
# SciPy (optional) with fallbacks
# ==============================
try:
    from scipy.stats import zscore, gaussian_kde
except Exception:
    def zscore(x, ddof=0):
        import pandas as pd
        if isinstance(x, (pd.Series, pd.DataFrame)):
            return (x - x.mean()) / x.std(ddof=ddof)
        x = np.asarray(x, dtype=float)
        return (x - np.nanmean(x, axis=0)) / np.nanstd(x, axis=0, ddof=ddof)

    class gaussian_kde:
        def __init__(self, data):
            d = np.asarray(data, dtype=float)
            d = d[np.isfinite(d)]
            if d.size < 2:
                d = np.array([0.0, 1.0])
            self.data = d
            self.n = d.size
            self.factor = self.n ** (-1.0 / 5.0)
            sd = np.nanstd(d)
            self._bw = (sd * self.factor) if sd > 0 else 1.0
        def set_bandwidth(self, bw):
            try:
                bw = float(bw)
                if np.isfinite(bw) and bw > 0:
                    self._bw = bw
            except Exception:
                pass
        def __call__(self, x):
            x = np.asarray(x, dtype=float)
            bw = self._bw
            denom = bw * np.sqrt(2 * np.pi)
            diffs = (x[:, None] - self.data[None, :]) / bw
            return np.nanmean(np.exp(-0.5 * diffs**2) / denom, axis=1)

# ==============================
# Styling + colors
# ==============================
PLOT_FONT = dict(family="Helvetica, Arial, sans-serif", size=12)
GRID_COLOR = "rgba(0,0,0,0.12)"
AXIS_COLOR = "rgba(0,0,0,0.7)"
DEFAULT_LINE = "rgba(108,117,125,1.0)"
DEFAULT_FILL = "rgba(108,117,125,0.18)"

GROUP_COLORS = {
    "cn":        ("rgba(0,123,255,1.0)", "rgba(0,123,255,0.18)"),
    "control":   ("rgba(0,123,255,1.0)", "rgba(0,123,255,0.18)"),
    "ad":        ("rgba(220,53,69,1.0)",  "rgba(220,53,69,0.18)"),
    "depression":("rgba(220,53,69,1.0)",  "rgba(220,53,69,0.18)"),
    "mdd":       ("rgba(220,53,69,1.0)",  "rgba(220,53,69,0.18)"),
    "mci":       ("rgba(255,193,7,1.0)",  "rgba(255,193,7,0.18)"),
}

def _normalize_group_key(g: object) -> str:
    key = str(g).strip().lower()
    parts = [p for p in key.split("_") if p]
    for token in ("control","cn","depression","ad","mdd","mci"):
        if token in parts:
            return token
    return key

def color_for_group(g):
    key = _normalize_group_key(g)
    return GROUP_COLORS.get(key, (DEFAULT_LINE, DEFAULT_FILL))

def percentile_rank(arr, v):
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    return 100.0 * (np.sum(arr <= v) / arr.size)

PCTL_REF_CTRL_CANDIDATES = ["cn", "control"]
PCTL_REF_CASE_CANDIDATES = ["ad", "depression", "mdd"]

def _pick_available_key(d: dict, candidates: list[str]) -> str | None:
    for k in candidates:
        if k in d and isinstance(d[k], np.ndarray) and d[k].size:
            return k
    return None

# ==============================
# Composite utilities
# ==============================
def _available_l1_denom(Z_sub: pd.DataFrame, weights_abs: np.ndarray) -> pd.Series:
    avail = Z_sub.notna().astype(float)
    den = avail.dot(np.abs(weights_abs))
    return den.replace(0.0, np.nan)

def _mask_for_selection(df_sorted: pd.DataFrame, category: str, subcategory: str | None) -> pd.Series:
    if category in ("__ALL__", "ALL", None):
        m = pd.Series(True, index=df_sorted.index)
    else:
        m = df_sorted["category"].eq(category)
        if "subcategory" in df_sorted.columns and subcategory and subcategory != "__ALL__":
            m = m & df_sorted["subcategory"].eq(subcategory)
    return m

def build_meta_topk_for_selection(
    df_sorted: pd.DataFrame, feature_df: pd.DataFrame,
    category: str, subcategory: str | None,
    k: int, split_by_sign: bool, label_override: str | None = None,
) -> pd.DataFrame:
    assert "Feature" in df_sorted.columns and "Mean SHAP value" in df_sorted.columns
    m = _mask_for_selection(df_sorted, category, subcategory)
    valid = df_sorted.loc[m & df_sorted["Feature"].isin(feature_df.columns)].copy()
    if valid.empty:
        return valid
    if "Mean |SHAP value|" not in valid.columns and "Mean SHAP value" in valid.columns:
        valid["Mean |SHAP value|"] = valid["Mean SHAP value"].abs()
    valid["abs_shap"] = valid["Mean |SHAP value|"]
    valid = valid.dropna(subset=["Mean SHAP value", "abs_shap"])

    if split_by_sign:
        meta_pos = valid[valid["Mean SHAP value"] > 0].sort_values("abs_shap", ascending=False).head(int(k))
        meta_neg = valid[valid["Mean SHAP value"] < 0].sort_values("abs_shap", ascending=False).head(int(k))
        meta = pd.concat([meta_pos, meta_neg], ignore_index=True)
    else:
        meta = valid.sort_values("abs_shap", ascending=False).head(int(k))

    label = label_override or (category if category != "__ALL__" else "ALL")
    meta = meta.copy()
    meta["category"] = label
    return meta

def compute_all_composites(
    df_sorted: pd.DataFrame, feature_df: pd.DataFrame,
    id_col: str = "TID", top_k: int = 5, normalize_l1: bool = True,
    meta_override: pd.DataFrame | None = None,
):
    if meta_override is not None:
        meta = meta_override.copy()
        if meta.empty:
            raise ValueError("No overlapping features after selection.")
        if "Mean |SHAP value|" not in meta.columns and "Mean SHAP value" in meta.columns:
            meta["Mean |SHAP value|"] = meta["Mean SHAP value"].abs()
        meta["abs_shap"] = meta["Mean |SHAP value|"]
    else:
        raise ValueError("This app path expects meta_override.")

    feats = meta["Feature"].tolist()
    Z = feature_df[feats].apply(zscore, ddof=0)

    s = meta.set_index("Feature")["Mean SHAP value"]
    cats = sorted(meta["category"].dropna().unique())

    mag, dir_AD, dir_CN = {}, {}, {}
    for c in cats:
        feats_c = meta.loc[meta["category"] == c, "Feature"].tolist()
        if not feats_c:
            mag[c] = pd.Series(index=feature_df.index, dtype=float)
            dir_AD[c] = pd.Series(index=feature_df.index, dtype=float)
            dir_CN[c] = pd.Series(index=feature_df.index, dtype=float)
            continue

        Zc = Z[feats_c]
        s_c = s.reindex(feats_c).values
        s_abs_c = np.abs(s_c)

        num_mag = (Zc * s_abs_c).sum(axis=1)
        den_mag = _available_l1_denom(Zc, s_abs_c) if normalize_l1 else 1.0
        mag[c] = num_mag / den_mag

        pos_mask = s_c > 0
        neg_mask = s_c < 0

        if pos_mask.any():
            Z_pos = Zc.loc[:, np.array(feats_c)[pos_mask]]
            w_pos = s_c[pos_mask]
            num_ad = (Z_pos * w_pos).sum(axis=1)
            den_ad = _available_l1_denom(Z_pos, np.abs(w_pos)) if normalize_l1 else 1.0
            dir_AD[c] = num_ad / den_ad
        else:
            dir_AD[c] = pd.Series(index=feature_df.index, dtype=float)

        if neg_mask.any():
            Z_neg = Zc.loc[:, np.array(feats_c)[neg_mask]]
            w_neg = s_c[neg_mask]
            num_cn = - (Z_neg * w_neg).sum(axis=1)
            den_cn = _available_l1_denom(Z_neg, np.abs(w_neg)) if normalize_l1 else 1.0
            dir_CN[c] = num_cn / den_cn
        else:
            dir_CN[c] = pd.Series(index=feature_df.index, dtype=float)

    def _to_df(dct):
        df = pd.DataFrame({c: dct[c] for c in cats})
        df[id_col] = feature_df[id_col].astype(str).values
        df["group"] = feature_df["group"].values
        return df

    return {
        "magnitude": _to_df(mag),
        "dir_ADlike": _to_df(dir_AD),
        "dir_CNlike": _to_df(dir_CN),
        "meta_topk": meta,
        "Z_all": Z
    }

# ==============================
# Cohen's d (compute if needed)
# ==============================
def compute_effect_sizes_for_features(merged_df: pd.DataFrame,
                                      features: list[str],
                                      control_key: str,
                                      case_key: str) -> pd.DataFrame:
    gnorm = merged_df["group"].astype(str).map(_normalize_group_key)
    m_ctrl = gnorm.eq(control_key)
    m_case = gnorm.eq(case_key)
    rows = []
    for f in features:
        x1 = pd.to_numeric(merged_df.loc[m_ctrl, f], errors="coerce").dropna().values
        x2 = pd.to_numeric(merged_df.loc[m_case, f], errors="coerce").dropna().values
        if x1.size >= 2 and x2.size >= 2:
            n1, n2 = x1.size, x2.size
            m1, m2 = float(x1.mean()), float(x2.mean())
            s1, s2 = float(x1.std(ddof=1)), float(x2.std(ddof=1))
            denom2 = ( (n1-1)*s1*s1 + (n2-1)*s2*s2 )
            if (n1 + n2 - 2) > 0 and denom2 > 0:
                sp = np.sqrt(denom2 / (n1 + n2 - 2))
                d = (m2 - m1) / sp     # case − control
            else:
                d = np.nan
        else:
            d = np.nan
        rows.append((f, d, abs(d) if np.isfinite(d) else np.nan))
    return pd.DataFrame(rows, columns=["Feature", "Effect size (d)", "|d|"])

# ==============================
# Helpers: ZIP loader
# ==============================
def _infer_condition_from_path(path: str) -> str:
    if "/" in path:
        head = path.split("/")[0]
        if head and not head.startswith(".") and not head.startswith("__MACOSX"):
            return head
    base = os.path.basename(path)
    name = re.sub(r"\.csv$", "", base, flags=re.IGNORECASE)
    tokens = re.split(r"[_\-\s]+", name)
    bad = {"df","sorted","dfsorted","dfsortednew","df_sorted","merged","mergeddf","merged_df",
           "text","transcript","train","test","cymoinput","new"}
    kept = [t for t in tokens if t.lower() not in bad and t.strip()]
    return kept[-1] if kept else "default"

def _classify_csv(df: pd.DataFrame) -> str | None:
    cols = set(c.lower() for c in df.columns)
    if {"feature","category"}.issubset(cols) and (("mean shap value" in cols) or ("mean |shap value|" in cols)):
        return "df_sorted"
    if {"tid","group"}.issubset(cols):
        return "merged_df"
    if any(k in cols for k in ["tid","userid","user_id","id","participant","subject"]) and \
       any(k in cols for k in ["text","transcript","content","post","message"]):
        return "text"
    return None

def _read_textlike_df(df_raw: pd.DataFrame) -> pd.DataFrame:
    lower = {c.lower(): c for c in df_raw.columns}
    id_cand = next((lower[k] for k in ["tid","userid","user_id","id","participant","subject"] if k in lower), None)
    txt_cand = next((lower[k] for k in ["text","transcript","content","post","message"] if k in lower), None)
    ts_cand  = next((lower[k] for k in ["timestamp","time","date","datetime","created_at"] if k in lower), None)
    out = df_raw.copy()
    if id_cand: out.rename(columns={id_cand: "TID"}, inplace=True)
    if txt_cand: out.rename(columns={txt_cand: "text"}, inplace=True)
    out["TID"] = out["TID"].astype(str).str.strip()
    out["text"] = out["text"].astype(str)
    if ts_cand:
        out["timestamp"] = pd.to_datetime(out[ts_cand], errors="coerce")
        return out[["TID","text","timestamp"]]
    return out[["TID","text"]]

# ==============================
# Streamlit layout
# ==============================
st.set_page_config(layout="wide", page_title="Digital Biomarker Viewer", page_icon="🧠")
st.title("Digital Biomarker Viewer")

st.sidebar.header("Upload ZIP package")

# --- ZIP loader for condition-named files at the root ---
zip_file = st.sidebar.file_uploader("Upload data package (.zip)", type=["zip"])
if zip_file is None:
    st.info("Upload a ZIP that contains your per-condition CSVs.")
    st.stop()

def _read_csv_from_zip(zf: zipfile.ZipFile, name: str) -> pd.DataFrame:
    with zf.open(name) as f:
        return pd.read_csv(f)

pat_sorted = re.compile(r"(?:^|/)(?:df[_-]?sorted)[_-]([a-z0-9]+)[^/]*\.csv$", re.I)
pat_merged = re.compile(r"(?:^|/)(?:merged[_-]?df)[_-]([a-z0-9]+)[^/]*\.csv$", re.I)

with zipfile.ZipFile(zip_file) as z:
    names = [n for n in z.namelist()
             if n.lower().endswith(".csv") and "__macosx" not in n.lower()]
    buckets: dict[str, dict] = {}

    for n in names:
        m_s = pat_sorted.search(n)
        m_m = pat_merged.search(n)
        if m_s:
            cond = m_s.group(1).lower()
            buckets.setdefault(cond, {})["df_sorted"] = _read_csv_from_zip(z, n)
            buckets[cond].setdefault("_text_files", [])
            buckets[cond].setdefault("_sources", []).append(n)
        elif m_m:
            cond = m_m.group(1).lower()
            buckets.setdefault(cond, {})["merged_df"] = _read_csv_from_zip(z, n)
            buckets[cond].setdefault("_text_files", [])
            buckets[cond].setdefault("_sources", []).append(n)

    known_conditions = set(buckets.keys())

    id_candidates = {"tid","userid","user_id","id","participant","subject"}
    text_candidates = {"text","transcript","content","post","message"}

    def _looks_like_text_df(df: pd.DataFrame) -> bool:
        cols = {c.lower() for c in df.columns}
        return any(c in cols for c in id_candidates) and any(c in cols for c in text_candidates)

    for n in names:
        if pat_sorted.search(n) or pat_merged.search(n):
            continue
        try:
            df_txt = _read_csv_from_zip(z, n)
        except Exception:
            continue
        if not _looks_like_text_df(df_txt):
            continue
        n_low = n.lower()
        for cond in known_conditions:
            if cond in n_low:
                buckets[cond].setdefault("_text_files", []).append(df_txt)
                buckets[cond].setdefault("_sources", []).append(n)

available = [(cond, data) for cond, data in buckets.items()
             if "df_sorted" in data and "merged_df" in data]
if not available:
    st.error("No valid condition found. Expected pairs like "
             "`df_sorted_<cond>*.csv` and `merged_df_<cond>*.csv` in the ZIP.")
    st.stop()

cond_labels = sorted([c for c, _ in available])
cond_selected = st.selectbox("Condition", cond_labels, index=cond_labels.index("depression") if "depression" in cond_labels else 0)

# Expose selected condition’s data
df_sorted = buckets[cond_selected]["df_sorted"].copy()
merged_df = buckets[cond_selected]["merged_df"].copy()
text_frames = buckets[cond_selected].get("_text_files", [])

# Clean/normalize
df_sorted.columns = [c.strip() for c in df_sorted.columns]
if "Mean |SHAP value|" not in df_sorted.columns and "Mean SHAP value" in df_sorted.columns:
    df_sorted["Mean |SHAP value|"] = df_sorted["Mean SHAP value"].abs()

# --- Canonicalize/ensure `class` column so the Class selector always appears ---
_class_aliases = ["class", "Class", "feature_class", "Feature class", "featureClass", "feature Class"]
for cand in _class_aliases:
    if cand in df_sorted.columns and cand != "class":
        df_sorted.rename(columns={cand: "class"}, inplace=True)
        break
if "class" not in df_sorted.columns:
    # Fallback heuristic (kept lightweight): if category contains 'lex' -> Lexicon-based else Core
    cat_ser = df_sorted.get("category", pd.Series(index=df_sorted.index, dtype=object)).astype(str)
    df_sorted["class"] = np.where(cat_ser.str.contains(r"\blex", case=False, na=False),
                                  "Lexicon-based", "Core")
df_sorted["class"] = df_sorted["class"].astype(str).str.strip()

def _normalize_text_df(df_raw: pd.DataFrame) -> pd.DataFrame:
    lower = {c.lower(): c for c in df_raw.columns}
    id_cand = next((lower[k] for k in ["tid","userid","user_id","id","participant","subject"] if k in lower), None)
    text_cand = next((lower[k] for k in ["text","transcript","content","post","message"] if k in lower), None)
    ts_cand = next((lower[k] for k in ["timestamp","time","date","datetime","created_at"] if k in lower), None)
    out = df_raw.rename(columns={id_cand: "TID", text_cand: "text"}).copy()
    out["TID"] = out["TID"].astype(str).str.strip()
    out["text"] = out["text"].astype(str)
    if ts_cand:
        out["timestamp"] = pd.to_datetime(out[ts_cand], errors="coerce")
        cols = ["TID", "text", "timestamp"]
    else:
        cols = ["TID", "text"]
    return out[cols]

text_df = (pd.concat([_normalize_text_df(t) for t in text_frames], ignore_index=True)
           if text_frames else pd.DataFrame(columns=["TID","text","timestamp"]))
if "timestamp" in text_df.columns:
    text_df = text_df.sort_values("timestamp", ascending=False)

# ==============================
# Weight source
# ==============================
st.subheader("Weight source")
weight_source = st.radio(
    "Choose which per-feature weights define the composites:",
    ["SHAP", "Effect size (Cohen d)"],
    horizontal=True,
    help=(
        "• **SHAP**: model-conditional contributions (multivariate; accounts for interactions). "
        "Best for model-grounded MGCI.\n"
        "• **Cohen’s d**: univariate mean difference (case − control) / pooled SD. "
        "Best for group-descriptive composites."
    ),
)

norm_groups_present = sorted(set(_normalize_group_key(g) for g in merged_df["group"].dropna()))
control_default = "control" if "control" in norm_groups_present else ("cn" if "cn" in norm_groups_present else norm_groups_present[0])
case_default    = "depression" if "depression" in norm_groups_present else ("ad" if "ad" in norm_groups_present else (norm_groups_present[1] if len(norm_groups_present)>1 else norm_groups_present[0]))

if weight_source == "Effect size (Cohen d)":
    has_precomputed = set(["Effect size (d)","|d|"]).issubset(df_sorted.columns)
    if has_precomputed:
        df_sorted_weights = df_sorted.copy()
        df_sorted_weights["Mean SHAP value"] = df_sorted_weights["Effect size (d)"]
        df_sorted_weights["Mean |SHAP value|"] = df_sorted_weights["|d|"]
        st.caption("Using **precomputed effect sizes** from your df_sorted file.")
    else:
        st.caption("No effect sizes in df_sorted — computing **on the fly** from merged_df.")
        c1, c2 = st.columns(2)
        with c1:
            es_control = st.selectbox("Control group (baseline)", norm_groups_present, index=norm_groups_present.index(control_default))
        with c2:
            es_case = st.selectbox("Case group (comparison)", norm_groups_present, index=norm_groups_present.index(case_default))
        if es_control == es_case:
            st.warning("Control and case groups are the same. Choose different groups for a valid effect size.")
        feature_cols = [c for c in merged_df.columns if c not in ("TID","group")]
        feats_overlap = sorted(set(feature_cols).intersection(set(df_sorted["Feature"].dropna())))
        es_df = compute_effect_sizes_for_features(merged_df, feats_overlap, es_control, es_case)
        df_sorted_weights = df_sorted.merge(es_df, on="Feature", how="left")
        df_sorted_weights["Mean SHAP value"] = df_sorted_weights["Effect size (d)"]
        df_sorted_weights["Mean |SHAP value|"] = df_sorted_weights["|d|"]
else:
    df_sorted_weights = df_sorted.copy()

# Ensure `class` survives into df_sorted_weights
if "class" not in df_sorted_weights.columns and "class" in df_sorted.columns:
    df_sorted_weights["class"] = df_sorted["class"].values

# ---- Display labels for weight columns (only affects shown tables)
weight_label   = "Mean SHAP value" if weight_source == "SHAP" else "Effect size (d)"
abs_src_label  = "Mean |SHAP value|" if weight_source == "SHAP" else "|d|"

def _rename_for_display(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={
        "Mean SHAP value": weight_label,
        "Mean |SHAP value|": abs_src_label,
        "abs_shap": "Mean |weight|",
    })

# ============ A) Top-k Distinctive Features by Class / Category / Subcategory ===========

st.subheader("Top-k Distinctive Features by Class / Category / Subcategory")

# -- Helper: clean & canonicalize the "class" column without turning NaN into "nan"
def _clean_class_series(s: pd.Series) -> pd.Series:
    s = s.copy()
    # keep true NaNs as NaN (do NOT cast to str globally)
    s = s.where(pd.notna(s), np.nan)
    # strip whitespace on strings
    s = s.map(lambda x: x.strip() if isinstance(x, str) else x)
    # canonicalize common variants
    canon = {
        "core": "Core Metrics",
        "core metrics": "Core Metrics",
        "lexicon": "Lexicon-Based Metrics",
        "lexicon based metrics": "Lexicon-Based Metrics",
        "lexicon-based metrics": "Lexicon-Based Metrics",
    }
    s = s.map(lambda x: canon.get(x.lower(), x) if isinstance(x, str) else x)
    return s

# -- Ensure we have a usable "class" series for df_sorted_weights
if "class" in df_sorted_weights.columns:
    _class_ser = _clean_class_series(df_sorted_weights["class"])
else:
    # If no class is provided, synthesize from category heuristics (non-destructive)
    cat_ser = df_sorted_weights.get("category", pd.Series(index=df_sorted_weights.index, dtype=object))
    cat_txt = cat_ser.map(lambda x: str(x) if pd.notna(x) else "")
    _class_ser = np.where(cat_txt.str.contains(r"\blex", case=False, na=False),
                          "Lexicon-Based Metrics", "Core Metrics")
    _class_ser = pd.Series(_class_ser, index=df_sorted_weights.index)

# -- Class select
all_classes = sorted(pd.Series(_class_ser).dropna().unique().tolist())
class_options = ["__ALL__"] + all_classes
class_selected = st.selectbox(
    "0) Class",
    class_options,
    index=0,
    format_func=lambda x: "All classes" if x == "__ALL__" else x,
    help="High-level feature class (e.g., Core Metrics vs Lexicon-Based Metrics)."
)

# Filter the working frame by class (without ever showing a 'nan' option)
if class_selected == "__ALL__":
    df_for_selection = df_sorted_weights.copy()
else:
    df_for_selection = df_sorted_weights.loc[_class_ser.eq(class_selected)].copy()

# -- CATEGORY / SUBCATEGORY / K / L1
all_cats = sorted(df_for_selection["category"].dropna().unique())
cat_options = ["__ALL__"] + all_cats
col1, col2, col3, col4 = st.columns([1.3, 1.3, 1.0, 1.3])

with col1:
    cat_selected = st.selectbox(
        "1) Category",
        cat_options,
        format_func=lambda x: "All features (ignore categories)" if x == "__ALL__" else x,
    )

if cat_selected != "__ALL__" and "subcategory" in df_for_selection.columns:
    subcats = (
        df_for_selection.loc[df_for_selection["category"] == cat_selected, "subcategory"]
        .dropna().astype(str).unique()
    )
    subcats = sorted(subcats)
    subcat_options = ["__ALL__"] + subcats
    with col2:
        subcat_selected = st.selectbox("2) Subcategory (optional)", subcat_options, index=0)
else:
    subcat_selected = "__ALL__"
    with col2:
        st.markdown("*(Using all subcategories.)*")

with col3:
    mask_scope = _mask_for_selection(
        df_for_selection,
        cat_selected,
        None if subcat_selected == "__ALL__" else subcat_selected
    )
    k_max = int(mask_scope.sum())
    if k_max <= 1:
        k_selected = 1
        st.selectbox("3) Top-k", options=[1], index=0,
                     help="Only one feature available; top-k fixed to 1.", disabled=True)
    else:
        k_selected = st.slider("3) Top-k", min_value=1, max_value=k_max,
                               value=min(5, k_max), step=1,
                               help="For split-by-sign mode: k applies separately to (+) and (−).")

with col4:
    norm_l1 = st.checkbox("Normalize by total |weight| (L1)", value=True,
                           help="Divide each composite by sum of |weights| of present features.")

split_rank_sign = st.checkbox("Rank top-k separately by sign (+/−)", value=True)

# -- Build a label that includes the class (when selected)
def _compose_sel_label(_class, _cat, _sub):
    base = "ALL" if _cat == "__ALL__" else (_cat if _sub == "__ALL__" else f"{_cat} / {_sub}")
    if _class != "__ALL__":
        return f"{_class} · {base}"
    return base

sel_label = _compose_sel_label(class_selected, cat_selected, subcat_selected)

# -- Build meta from the (class-filtered) frame
meta_sel = build_meta_topk_for_selection(
    df_sorted=df_for_selection,     # use class-filtered df
    feature_df=merged_df,
    category=cat_selected,
    subcategory=subcat_selected,
    k=k_selected,
    split_by_sign=split_rank_sign,
    label_override=sel_label
)

# -- Render top-k tables
if meta_sel.empty:
    st.info("No overlapping features for this (class / category / subcategory) selection.")
    st.stop()
else:
    if split_rank_sign:
        meta_pos = (meta_sel[meta_sel["Mean SHAP value"] > 0]
                    .sort_values("abs_shap", ascending=False)[["Feature","Mean SHAP value","abs_shap"]])
        meta_neg = (meta_sel[meta_sel["Mean SHAP value"] < 0]
                    .sort_values("abs_shap", ascending=False)[["Feature","Mean SHAP value","abs_shap"]])
        cpos, cneg = st.columns(2)
        with cpos:
            st.markdown("**Top-k (+) within selection**")
            st.dataframe(_rename_for_display(meta_pos), use_container_width=True)
        with cneg:
            st.markdown("**Top-k (−) within selection**")
            st.dataframe(_rename_for_display(meta_neg), use_container_width=True)
    else:
        topk_table = meta_sel.sort_values("abs_shap", ascending=False)[["Feature","Mean SHAP value","abs_shap"]]
        st.dataframe(_rename_for_display(topk_table), use_container_width=True)

# ============ B) end of Top-k section ===========

# ==============================
# Compute composites (also gives Z-scores for plots)
# ==============================
all_scores = compute_all_composites(
    df_sorted=df_sorted_weights, feature_df=merged_df,
    top_k=k_selected, normalize_l1=norm_l1, meta_override=meta_sel
)
df_mag = all_scores["magnitude"]
df_pos = all_scores["dir_ADlike"]
df_neg = all_scores["dir_CNlike"]
meta_topk = all_scores["meta_topk"]
Z_all     = all_scores["Z_all"]

# ==============================
# Sidebar selections used for plots
# ==============================
st.sidebar.header("Analysis Selection")
groups = sorted(df_mag["group"].dropna().unique())
selected_group = st.sidebar.selectbox("A) Base group for picking individual", groups)
tids = (df_mag.loc[df_mag["group"] == selected_group, "TID"]
        .dropna().astype(str).sort_values(kind="stable").unique())
tid_selected = st.sidebar.selectbox("B) Pick the individual (TID) to highlight", tids)
selected_groups = st.sidebar.multiselect("C) Groups to show", groups, default=groups)

# ==============================
# Feature summaries (RADAR)
# ==============================
st.subheader("Feature summaries (radar)")

feat_rank_df = meta_sel.sort_values("abs_shap", ascending=False).drop_duplicates(subset=["Feature"])
feat_all = feat_rank_df["Feature"].tolist()

if len(feat_all) < 3:
    st.info("Radar needs at least 3 features. Not enough features in this selection.")
else:
    if len(feat_all) == 3:
        k_radar = 3
        st.caption("Exactly 3 features available — radar uses all three spokes.")
    else:
        k_radar = st.slider(
            "How many spokes on the radar?",
            min_value=3,
            max_value=len(feat_all),
            value=min(8, len(feat_all)),
            step=1,
            help="Top-k features by current ranking; plotted as mean z-scores per group."
        )

    radar_feats = feat_all[:k_radar]

    group_means = {}
    for g in selected_groups:
        vals = Z_all[radar_feats].loc[merged_df["group"] == g]
        group_means[g] = vals.mean(axis=0, skipna=True).values.astype(float)

    fig_radar = go.Figure()
    theta = radar_feats + [radar_feats[0]]
    for g, rvals in group_means.items():
        if len(rvals) == 0:
            continue
        rv = list(rvals) + [rvals[0]]
        line_col, fill_col = color_for_group(g)
        fig_radar.add_trace(go.Scatterpolar(
            r=rv, theta=theta, mode="lines+markers",
            name=str(g), line=dict(color=line_col, width=2),
            fill="toself", fillcolor=fill_col
        ))

    fig_radar.update_layout(
        template="plotly_white",
        polar=dict(radialaxis=dict(showline=True, gridcolor=GRID_COLOR, linewidth=1)),
        font=PLOT_FONT,
        margin=dict(l=20, r=20, t=30, b=20),
        legend_title="Group"
    )
    st.plotly_chart(fig_radar, use_container_width=True)

# ==============================
# Composite distributions (selected selection)
# ==============================
st.subheader(f"Composite Score Distributions — **{sel_label}**")
mode_single_or_split = st.radio(
    "Display mode",
    ["Single composite", "Split into two by sign (+/−)"],
    horizontal=True,
)

if "pos_label_map" not in st.session_state: st.session_state.pos_label_map = {}
if "neg_label_map" not in st.session_state: st.session_state.neg_label_map = {}
st.session_state.pos_label_map.setdefault(sel_label, "AD-like (+)")
st.session_state.neg_label_map.setdefault(sel_label, "CN-like (−)")

with st.expander("Relabel (+/−) & export CSV", expanded=False):
    c1, c2 = st.columns(2)
    with c1:
        st.session_state.pos_label_map[sel_label] = st.text_input(f"{sel_label} (+) label", value=st.session_state.pos_label_map[sel_label])
    with c2:
        st.session_state.neg_label_map[sel_label] = st.text_input(f"{sel_label} (−) label", value=st.session_state.neg_label_map[sel_label])

    tag = "ES" if weight_source.startswith("Effect") else "SHAP"
    if mode_single_or_split == "Single composite":
        export_df = df_mag[["TID","group",sel_label]].rename(columns={sel_label: f"{sel_label} — Deviation"})
        file_name = f"{sel_label.replace(' / ', '_')}_single_k{k_selected}_l1{int(norm_l1)}_{tag}.csv"
    else:
        export_df = df_pos[["TID","group"]].copy()
        export_df[f"{sel_label} — {st.session_state.pos_label_map[sel_label]}"] = df_pos[sel_label]
        export_df[f"{sel_label} — {st.session_state.neg_label_map[sel_label]}"] = df_neg[sel_label]
        file_name = f"{sel_label.replace(' / ', '_')}_split_k{k_selected}_l1{int(norm_l1)}_{tag}.csv"

    st.download_button("Download CSV", data=export_df.to_csv(index=False).encode("utf-8"),
                       file_name=file_name, mime="text/csv")

def render_kde_panel(values_by_group, title, vline_value=None, height=300):
    fig = go.Figure()
    values_by_group_norm = {}
    all_vals = []
    for g, vals in values_by_group.items():
        vals = np.asarray(vals, dtype=float); vals = vals[np.isfinite(vals)]
        if vals.size: all_vals.append(vals)
        nk = _normalize_group_key(g)
        values_by_group_norm[nk] = np.concatenate([values_by_group_norm.get(nk, np.array([])), vals]) if vals.size else values_by_group_norm.get(nk, np.array([]))
    all_vals = np.concatenate(all_vals) if len(all_vals) else np.array([])
    if all_vals.size >= 2:
        lo, hi = np.percentile(all_vals, [1,99]); pad = 0.1 * (hi - lo if hi > lo else 1.0)
        xs = np.linspace(lo - pad, hi + pad, 256)
    else:
        xs = np.array([])
    y_max = 0.0
    for g, vals in values_by_group.items():
        vals = np.asarray(vals, dtype=float); vals = vals[np.isfinite(vals)]
        if vals.size >= 2 and xs.size:
            kde = gaussian_kde(vals); ys = kde(xs); y_max = max(y_max, float(np.nanmax(ys)))
            line_col, fill_col = color_for_group(g)
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=f"{g}",
                                     line=dict(color=line_col, width=2), fill="tozeroy", fillcolor=fill_col))
        elif vals.size == 1:
            line_col, _ = color_for_group(g)
            fig.add_trace(go.Scatter(x=vals, y=[0], mode="markers", name=f"{g} (single)",
                                     marker=dict(color=line_col, size=8)))
    if (vline_value is not None) and np.isfinite(vline_value):
        fig.add_vline(x=vline_value, line_width=2, line_dash="dash", line_color="black")
        ctrl_key = _pick_available_key(values_by_group_norm, PCTL_REF_CTRL_CANDIDATES)
        case_key = _pick_available_key(values_by_group_norm, PCTL_REF_CASE_CANDIDATES)
        parts = []
        if ctrl_key:
            p_ctrl = percentile_rank(values_by_group_norm.get(ctrl_key, np.array([])), vline_value)
            if np.isfinite(p_ctrl): parts.append(f"{ctrl_key.upper()}: {p_ctrl:.1f}th perc.")
        if case_key:
            p_case = percentile_rank(values_by_group_norm.get(case_key, np.array([])), vline_value)
            if np.isfinite(p_case): parts.append(f"{case_key.upper()}: {p_case:.1f}th perc.")
        if parts:
            fig.add_annotation(x=vline_value, y=(y_max * 0.95 if y_max > 0 else 0.0),
                               text=" | ".join(parts), showarrow=False,
                               bgcolor="rgba(255,255,255,0.85)", bordercolor="rgba(0,0,0,0.2)",
                               font=PLOT_FONT)
    fig.update_layout(height=300, margin=dict(l=20,r=20,t=40,b=20), template="plotly_white",
                      legend_title="Group (click to toggle)", hovermode="x unified", font=PLOT_FONT,
                      xaxis=dict(showgrid=True, gridcolor=GRID_COLOR, zeroline=False, linecolor=AXIS_COLOR),
                      yaxis=dict(showgrid=True, gridcolor=GRID_COLOR, zeroline=False, linecolor=AXIS_COLOR))
    st.plotly_chart(fig, use_container_width=True)

# Render distributions for selected selection
if mode_single_or_split == "Single composite":
    values_by_group = {g: df_mag.loc[df_mag["group"] == g, sel_label].dropna().values for g in selected_groups}
    indiv_val = df_mag.loc[df_mag["TID"] == tid_selected, sel_label]; vline = float(indiv_val.iloc[0]) if not indiv_val.empty else None
    render_kde_panel(values_by_group, title=f"{sel_label} — Deviation (|weights|, L1={norm_l1})", vline_value=vline)

    with st.expander(f"Details: {sel_label} (features & formula)"):
        meta_cat = meta_topk.sort_values("abs_shap", ascending=False).copy()
        meta_cat["Sign"] = np.where(meta_cat["Mean SHAP value"] >= 0, "+", "−")
        st.dataframe(_rename_for_display(meta_cat[["Feature","Mean SHAP value","abs_shap","Sign"]]),
                     use_container_width=True)
        feats = meta_cat["Feature"].tolist()
        shap_vals = meta_cat.set_index("Feature")["Mean SHAP value"]
        if feats:
            z_series = Z_all.loc[merged_df["TID"] == tid_selected, feats]
            z_row = (z_series.iloc[0].to_dict() if not z_series.empty else {f: np.nan for f in feats})
        else:
            z_row = {}
        terms, num, den = [], 0.0, 0.0
        for f in feats:
            w_abs = abs(float(shap_vals[f])); z = float(z_row.get(f, np.nan))
            if np.isfinite(z):
                terms.append(f"{w_abs:.4f}·z({f})"); num += w_abs * z; den += w_abs
        if norm_l1 and den:
            st.markdown(f"`Expanded:` ({' + '.join(terms) if terms else '0'}) / {den:.4f} = **{num/den:.4f}**")
        else:
            st.markdown(f"`Expanded:` {' + '.join(terms) if terms else '0'} = **{num:.4f}**")
else:
    pos_title = f"{sel_label} — {st.session_state.pos_label_map[sel_label]}"
    neg_title = f"{sel_label} — {st.session_state.neg_label_map[sel_label]}"

    vals_pos = {g: df_pos.loc[df_pos["group"] == g, sel_label].dropna().values for g in selected_groups}
    indiv_pos = df_pos.loc[df_pos["TID"] == tid_selected, sel_label]; vline_pos = float(indiv_pos.iloc[0]) if not indiv_pos.empty else None
    render_kde_panel(vals_pos, title=pos_title, vline_value=vline_pos)

    vals_neg = {g: df_neg.loc[df_neg["group"] == g, sel_label].dropna().values for g in selected_groups}
    indiv_neg = df_neg.loc[df_neg["TID"] == tid_selected, sel_label]; vline_neg = float(indiv_neg.iloc[0]) if not indiv_neg.empty else None
    render_kde_panel(vals_neg, title=neg_title, vline_value=vline_neg)

# ==============================
# Cross-condition differences
# ==============================
st.markdown("---")
st.header("Between-condition differences (which biomarkers stand out?)")

def _build_weights_all_conditions(buckets: dict, weight_source: str) -> dict[str, pd.DataFrame]:
    """
    Return {condition: DataFrame with columns
            [Feature, category, subcategory, w, |w|]}.
    'w' is SHAP (signed) or Cohen's d (signed), '|w|' is its magnitude.
    """
    out = {}
    for cond, pack in buckets.items():
        dfs = pack["df_sorted"].copy()
        dfs.columns = [c.strip() for c in dfs.columns]
        if "Mean |SHAP value|" not in dfs.columns and "Mean SHAP value" in dfs.columns:
            dfs["Mean |SHAP value|"] = dfs["Mean SHAP value"].abs()

        if weight_source == "Effect size (Cohen d)":
            if {"Effect size (d)", "|d|"}.issubset(dfs.columns):
                w = dfs["Effect size (d)"]; w_abs = dfs["|d|"]
            else:
                mdf = pack["merged_df"]
                gnorm = mdf["group"].astype(str).map(_normalize_group_key)
                groups_here = set(gnorm)
                ctrl = "control" if "control" in groups_here else ("cn" if "cn" in groups_here else list(groups_here)[0])
                case = next((g for g in groups_here if g not in {"control","cn"}), list(groups_here)[0])
                feat_cols = [c for c in mdf.columns if c not in ("TID", "group")]
                feats_overlap = sorted(set(feat_cols).intersection(set(dfs["Feature"])))
                es_df = compute_effect_sizes_for_features(mdf, feats_overlap, ctrl, case)
                dfs = dfs.merge(es_df, on="Feature", how="left")
                w = dfs["Effect size (d)"]; w_abs = dfs["|d|"]
        else:
            w = dfs["Mean SHAP value"]; w_abs = dfs["Mean |SHAP value|"]

        out[cond] = pd.DataFrame({
            "Feature": dfs["Feature"],
            "category": dfs.get("category", pd.Series(index=dfs.index, dtype=object)),
            "subcategory": dfs.get("subcategory", pd.Series(index=dfs.index, dtype=object)),
            "w": w,
            "|w|": w_abs
        })
    return out

# --- Row ordering control & helpers (for the heatmap) ---
row_order_mode = st.selectbox(
    "Row ordering for heatmap",
    ["Hierarchical (distance)", "PCA order", "Group by sign pattern"],
    help="Arrange features (rows) to reveal structure."
)

def order_rows(X: pd.DataFrame, mode: str, cond_order: list[str]) -> list[str]:
    """
    X: DataFrame with rows=features, columns=conditions, values = signed weights (w).
    Returns row order according to the selected mode.
    """
    mode = (mode or "").lower()

    # scale per column so no condition dominates distances
    Xs = X.copy()
    for c in cond_order:
        v = Xs[c].values
        sd = np.nanstd(v)
        if np.isfinite(sd) and sd > 0:
            Xs[c] = (v - np.nanmean(v)) / sd
        else:
            Xs[c] = v - np.nanmean(v)

    if "hierarchical" in mode:
        try:
            from scipy.spatial.distance import pdist
            from scipy.cluster.hierarchy import linkage, leaves_list
            D = pdist(Xs.fillna(0.0).values, metric="euclidean")
            Z = linkage(D, method="average")
            order_idx = leaves_list(Z)
            return list(Xs.index[order_idx])
        except Exception:
            pass

    if "pca" in mode:
        M = Xs.fillna(0.0).values
        M = M - M.mean(axis=0, keepdims=True)
        try:
            U, S, Vt = np.linalg.svd(M, full_matrices=False)
            pc1 = U[:, 0]
        except Exception:
            pc1 = M[:, 0]
        return list(Xs.index[np.argsort(pc1)])

    if "sign" in mode:
        def patt(row):
            s = []
            for c in cond_order:
                x = row[c]
                if not np.isfinite(x) or abs(x) < 1e-12:
                    s.append("0")
                else:
                    s.append("+" if x > 0 else "−")
            return "".join(s)

        dfp = X.copy()
        dfp["__pat__"] = X.apply(patt, axis=1)
        pat_stats = (
            dfp.groupby("__pat__")[cond_order]
            .agg(lambda v: np.nanmean(np.abs(v)))
            .sum(axis=1)
            .sort_values(ascending=False)
            .index.tolist()
        )
        ordered = []
        for p in pat_stats:
            block = dfp[dfp["__pat__"] == p]
            var = np.nanstd(block[cond_order].values, axis=1)
            block = block.assign(__var__=var).sort_values("__var__", ascending=False)
            ordered += block.index.tolist()
        return ordered

    var = np.nanstd(Xs.fillna(0.0).values, axis=1)
    return list(Xs.index[np.argsort(-var)])

# --- Build per-condition weights (signed 'w' and magnitude '|w|') ---
cond2weights = _build_weights_all_conditions(buckets, weight_source)
all_conditions_list = sorted(cond2weights.keys())

# --- Controls for this section ---
c1, c2, c3 = st.columns([1.2, 1.2, 1.0])
with c1:
    scope = st.radio("Feature scope", ["Common to all conditions", "Union of all features"], horizontal=True)
with c2:
    use_abs = st.radio("Use magnitudes or signed weights for ranking",
                       ["Magnitude (|w|)", "Signed (w)"], horizontal=True)
with c3:
    topN = st.slider("How many features to show", min_value=10, max_value=150, value=40, step=5)

# Long table of all conditions
stack = pd.concat([df.assign(condition=cond) for cond, df in cond2weights.items()], ignore_index=True)

if scope == "Common to all conditions":
    counts = stack.groupby("Feature")["condition"].nunique()
    common = counts[counts == len(all_conditions_list)].index
    stack = stack[stack["Feature"].isin(common)]

# Optional category filter
cats_all = sorted(stack["category"].dropna().unique())
cat_choice = st.multiselect("Filter by category (optional)", options=cats_all, default=[])
if cat_choice:
    stack = stack[stack["category"].isin(cat_choice)]

if stack.empty:
    st.info("No features left after current scope/category filters.")
    st.stop()

# Wide tables (signed & magnitude). Missing values -> 0 so a condition with no weight still participates.
wide_signed = stack.pivot_table(index="Feature",   columns="condition", values="w",   aggfunc="mean").fillna(0.0)
wide_abs    = stack.pivot_table(index="Feature",   columns="condition", values="|w|", aggfunc="mean").fillna(0.0)

# Difference metrics (computed on magnitudes)
sign_flips = None
if not use_abs.startswith("Magnitude"):
    sign_flips = np.sign(wide_signed).nunique(axis=1) - 1

disp_std   = wide_abs.std(axis=1, ddof=0)
disp_range = (wide_abs.max(axis=1) - wide_abs.min(axis=1))

summary = pd.DataFrame({"Feature": wide_abs.index, "std_|w|": disp_std, "range_|w|": disp_range})
if sign_flips is not None:
    summary["sign_disagreement"] = sign_flips.values

sort_cols = (["sign_disagreement", "std_|w|", "range_|w|"] if sign_flips is not None
             else ["std_|w|", "range_|w|"])
summary = summary.sort_values(by=sort_cols, ascending=[False]*len(sort_cols), na_position="last").set_index("Feature")

top_feats = summary.head(topN).index.tolist()
if not top_feats:
    st.info("No features to display after ranking.")
    st.stop()

# -----------------
# Clustered heatmap
# -----------------
hm = wide_signed.loc[top_feats]
cond_order = list(hm.columns)
row_order = order_rows(hm, row_order_mode, cond_order)
hm = hm.loc[row_order, cond_order]

fig_hm = go.Figure(data=go.Heatmap(
    z=hm.values,
    x=cond_order,
    y=hm.index.tolist(),
    colorscale=[
        [0.0,  "#313695"], [0.1, "#4575b4"], [0.2, "#74add1"], [0.3, "#abd9e9"],
        [0.4, "#e0f3f8"], [0.5, "#ffffbf"], [0.6, "#fee090"], [0.7, "#fdae61"],
        [0.8, "#f46d43"], [0.9, "#d73027"], [1.0, "#a50026"]
    ],
    zmid=0.0,
    colorbar=dict(title="w (signed)")
))
fig_hm.update_layout(
    title="Differences heatmap (rows ordered for structure; red = higher, blue = lower)",
    xaxis_title="Condition",
    yaxis_title="Feature",
    template="plotly_white",
    font=PLOT_FONT,
    margin=dict(l=10, r=10, t=50, b=10),
)
if "sign pattern" in row_order_mode.lower():
    pats = hm.apply(lambda r: "".join("+" if x>0 else ("−" if x<0 else "0") for x in r), axis=1)
    edges = np.where(pats.values[:-1] != pats.values[1:])[0]
    for e in edges:
        fig_hm.add_hline(y=e+1.5, line_width=1, line_dash="dot", line_color="rgba(0,0,0,0.25)")

st.plotly_chart(fig_hm, use_container_width=True)

# -------------------------
# Ternary (exactly 3 inputs)
# -------------------------
if len(all_conditions_list) == 3:
    a, b, c = all_conditions_list
    tern = wide_abs.loc[top_feats, [a, b, c]].copy()
    denom = tern.sum(axis=1).replace(0.0, np.nan)
    tern = tern.div(denom, axis=0).fillna(0.0)

    fig_tern = go.Figure()
    fig_tern.add_trace(go.Scatterternary(
        a=tern[a], b=tern[b], c=tern[c],
        text=tern.index, mode="markers+text",
        textposition="top center",
        textfont=dict(size=10),
        marker=dict(size=9, line=dict(width=1, color="rgba(0,0,0,0.35)")),
        name="features"
    ))
    fig_tern.update_layout(
        title="Ternary view of |w| share per feature",
        ternary=dict(
            sum=1,
            aaxis=dict(title=dict(text=a), min=0, tickformat=".0%"),
            baxis=dict(title=dict(text=b), min=0, tickformat=".0%"),
            caxis=dict(title=dict(text=c), min=0, tickformat=".0%"),
        ),
        template="plotly_white",
        font=PLOT_FONT,
        margin=dict(l=60, r=60, t=60, b=40),
    )
    fig_tern.add_trace(go.Scatterternary(
        a=[0.98], b=[0.01], c=[0.01], text=[a], mode="text",
        textposition="top center", cliponaxis=False, showlegend=False))
    fig_tern.add_trace(go.Scatterternary(
        a=[0.01], b=[0.98], c=[0.01], text=[b], mode="text",
        textposition="middle right", cliponaxis=False, showlegend=False))
    fig_tern.add_trace(go.Scatterternary(
        a=[0.01], b=[0.01], c=[0.98], text=[c], mode="text",
        textposition="middle left", cliponaxis=False, showlegend=False))

    st.plotly_chart(fig_tern, use_container_width=True)
else:
    st.caption("Ternary view is available when exactly three conditions are loaded.")

# --------------------
# Downloadable summary
# --------------------
dl = (wide_signed.loc[top_feats].add_prefix("w_")
      .join(wide_abs.loc[top_feats].add_prefix("abs_"))
      .join(summary.loc[top_feats]))
st.download_button(
    "Download between-condition summary (CSV)",
    data=dl.reset_index().rename(columns={"index": "Feature"}).to_csv(index=False).encode("utf-8"),
    file_name=f"between_conditions_{'abs' if use_abs.startswith('Magnitude') else 'signed'}_top{len(top_feats)}.csv",
    mime="text/csv",
)

with st.expander("How to read this (clinician-friendly)"):
    st.markdown(
        """
**What is shown here?**

- Each **biomarker (feature)** has a **weight** in each diagnostic condition.
  - If you selected **SHAP**, *w* reflects how strongly the feature pushes the model’s prediction for that condition (signed).
  - If you selected **Cohen’s d**, *w* reflects the standardized difference between cases and controls for that condition
    (positive = higher in cases than controls; negative = lower).
- We use **|w|** (the magnitude) to judge how *important* a feature is for a condition, regardless of direction.

**How are features ranked?**

- We look for features whose **importance varies across conditions**:
  - We compute the **standard deviation** and **range** of |w| across conditions.
  - In “Signed (w)” mode we also count **sign disagreements** (e.g., higher in one condition, lower in another).
- Missing weights in a condition are treated as **0** so that features appearing in only one condition can still stand out.

**How to read the heatmap**

- Rows = features; columns = conditions; colors reflect **signed w** (red = higher, blue = lower).
- Rows are **ordered** (by hierarchical clustering / PCA / sign-pattern blocks) to reveal groups of features
  that behave similarly across conditions.
- Look for **vertical bands** (condition-specific effects) and **row clusters** (features that act together).

**How to read the triangle plot (when exactly 3 conditions loaded)**

- Each feature is a point. Corners correspond to a feature’s **|w| being concentrated** in that condition.
- A point near the **center** means the feature’s importance is **similar** across all three conditions.
- Points near an edge indicate the feature is shared by the two adjacent conditions but **less** important in the third.

**Typical questions this helps answer**

- Which biomarkers are **condition-specific** vs **transdiagnostic**?
- Are any biomarkers **opposite in direction** between conditions (e.g., high in one, low in another)?
- Within a clinical domain (use the category filter), which features are most **diagnosis-distinctive**?
        """
    )
