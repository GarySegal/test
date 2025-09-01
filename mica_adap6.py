# Pareto Drilldown — File Picker or Upload (No Demo) + ABC Filter
# ---------------------------------------------------------------
# How to run:
#   1) pip install -r requirements.txt
#   2) streamlit run pareto_dashboard_drilldown_picker_abc.py
#
# Features:
#   - Choose data source: Upload file OR pick from a local folder (no demo fallback)
#   - If picking from folder: enter folder path, list .csv/.xlsx/.xls, pick file, pick sheet (for Excel)
#   - Drilldown: Department → Category → Sub Cat 1 → Sub Cat 2 → Item Code
#   - Metric: total_sales or stock_on_hand
#   - ABC classification (A=≤80%, B=80–95%, C=>95% by cumulative contribution) at ALL levels
#   - Pareto charts with cumulative % + 80% line in every tab
#   - Top N selector, global filter, CSV download
#
# Required columns in your file (case-insensitive):
#   item_code, department, category, sub_cat1, sub_cat2, total_sales, stock_on_hand

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="Pareto Drilldown — ABC", layout="wide")

st.title("Pareto Drilldown — ABC Filter (No Demo)")
st.caption("Pick a file or choose one from a folder. Drill down: Department → Category → Sub Cat 1 → Sub Cat 2 → Item Code. ABC: A≤80%, B=80–95%, C>95%.")

REQUIRED_FIELDS = [
    "item_code", "department", "category", "sub_cat1", "sub_cat2",
    "total_sales", "stock_on_hand"
]

# ------------------------------
# Data Source Controls
# ------------------------------
st.sidebar.header("Data Source")
source = st.sidebar.radio("Choose source", ["Upload", "Pick from folder"], index=0)

df = None

if source == "Upload":
    uploaded = st.sidebar.file_uploader("Upload CSV or Excel", type=["csv","xlsx","xls"])
    if uploaded is not None:
        if uploaded.name.lower().endswith((".xlsx",".xls")):
            try:
                xls = pd.ExcelFile(uploaded)
                sheet = st.sidebar.selectbox("Sheet", xls.sheet_names, index=0)
                df = pd.read_excel(xls, sheet_name=sheet)
            except Exception as e:
                st.error(f"Failed to read Excel: {e}")
                st.stop()
        else:
            try:
                df = pd.read_csv(uploaded)
            except Exception as e:
                st.error(f"Failed to read CSV: {e}")
                st.stop()
    else:
        st.info("Upload a CSV/XLSX/XLS in the sidebar to proceed.")
        st.stop()

elif source == "Pick from folder":
    default_folder = str(Path.home() / "inventory_app")
    folder = st.sidebar.text_input("Folder path", value=default_folder)
    folder_path = Path(folder)

    if not folder_path.exists() or not folder_path.is_dir():
        st.warning("Enter a valid folder path (e.g., C:\\inventory_app) and ensure it contains .csv/.xlsx/.xls files.")
        st.stop()

    files = sorted(list(folder_path.glob("*.csv")) + list(folder_path.glob("*.xlsx")) + list(folder_path.glob("*.xls")))
    if not files:
        st.warning("No .csv/.xlsx/.xls files found in that folder.")
        st.stop()

    file_map = {f.name: f for f in files}
    choice = st.sidebar.selectbox("Choose file", list(file_map.keys()), index=0)
    chosen = file_map[choice]

    if chosen.suffix.lower() in [".xlsx", ".xls"]:
        try:
            xls = pd.ExcelFile(chosen)
            sheet = st.sidebar.selectbox("Sheet", xls.sheet_names, index=0)
            df = pd.read_excel(chosen, sheet_name=sheet)
        except Exception as e:
            st.error(f"Failed to read Excel: {e}")
            st.stop()
    else:
        try:
            df = pd.read_csv(chosen)
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")
            st.stop()

    st.sidebar.success(f"Loaded: {chosen}")

# ------------------------------
# Validate & Clean
# ------------------------------
df.columns = [c.strip().lower() for c in df.columns]
missing = [c for c in REQUIRED_FIELDS if c not in df.columns]
if missing:
    st.error(f"Missing required columns: {missing}")
    st.stop()

for col in ["total_sales", "stock_on_hand"]:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

# ------------------------------
# Helpers
# ------------------------------
def compute_group_abc(data: pd.DataFrame, group_col: str, metric: str) -> pd.DataFrame:
    """
    Aggregate by group_col, compute overall cumulative %, and assign ABC class:
      A = cum_pct ≤ 80
      B = 80 < cum_pct ≤ 95
      C = cum_pct  > 95
    Returns a DataFrame with: [group_col, value, cum_value_overall, cum_pct_overall, abc]
    """
    agg = (data.groupby(group_col, dropna=False)[metric]
               .sum()
               .sort_values(ascending=False)
               .reset_index()
               .rename(columns={metric: "value"}))
    if agg.empty:
        return agg.assign(cum_value_overall=np.nan, cum_pct_overall=np.nan, abc=np.nan)

    total = agg["value"].sum()
    agg["cum_value_overall"] = agg["value"].cumsum()
    agg["cum_pct_overall"] = np.where(total > 0, agg["cum_value_overall"] / total * 100.0, 0.0)

    def classify(p):
        if p <= 80:
            return "A"
        elif p <= 95:
            return "B"
        else:
            return "C"

    agg["abc"] = agg["cum_pct_overall"].apply(classify)
    return agg

def prepare_display(agg_full: pd.DataFrame, group_col: str, abc_sel: str, top_n: int) -> pd.DataFrame:
    """
    Filter by ABC (if selected), then recompute display cumulative % relative to the subset total
    so the plotted line is intuitive for the filtered view.
    """
    if agg_full.empty:
        return agg_full

    view = agg_full.copy()
    if abc_sel in {"A","B","C"}:
        view = view[view["abc"] == abc_sel]

    view = view.sort_values("value", ascending=False).reset_index(drop=True)
    total_view = view["value"].sum()
    view["cum_value"] = view["value"].cumsum()
    view["cum_pct"] = np.where(total_view > 0, view["cum_value"] / total_view * 100.0, 0.0)

    # Keep the overall classification columns for reference
    cols = [group_col, "value", "cum_value", "cum_pct", "cum_value_overall", "cum_pct_overall", "abc"]
    view = view[cols].head(top_n)
    return view

def plot_pareto(agg_top: pd.DataFrame, label_col: str, metric: str, total_value: float, title_suffix: str = "") -> None:
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.bar(agg_top[label_col].astype(str), agg_top["value"])
    ax1.set_ylabel(metric.replace("_", " ").title())
    ax1.tick_params(axis="x", rotation=70)

    ax2 = ax1.twinx()
    ax2.plot(agg_top[label_col].astype(str), agg_top["cum_pct"], marker="o")
    ax2.set_ylabel("Cumulative % (view)")
    ax2.set_ylim(0, 110)
    ax2.axhline(80, linestyle="--")
    ax1.set_title(f"Pareto — {label_col}{title_suffix} | Metric: {metric} | Total = {total_value:,.2f}")
    st.pyplot(fig, clear_figure=True)

def show_block(work: pd.DataFrame, level_name: str, group_col: str, metric: str, top_n: int, abc_sel: str) -> None:
    if work.empty:
        st.info(f"No rows for current selection at level {level_name}.")
        return

    agg_full = compute_group_abc(work, group_col, metric)
    total_overall = agg_full["value"].sum()

    # Prepare subset for display
    agg_top = prepare_display(agg_full, group_col, abc_sel, top_n)

    c1, c2 = st.columns([1.1, 1.0])
    with c1:
        st.subheader(f"{level_name} — Pareto")
        if agg_top.empty:
            st.warning("No data to plot.")
        else:
            suffix = "" if abc_sel == "All" else f" | ABC: {abc_sel}"
            plot_pareto(agg_top, group_col, metric, total_overall, title_suffix=suffix)
            cutoff_idx = (agg_top["cum_pct"] <= 80).sum()
            st.markdown(f"**Items in view up to 80% (view):** {cutoff_idx} out of {len(agg_top)} shown")

    with c2:
        st.subheader(f"{level_name} — Top N Table")
        st.metric("Total (overall)", f"{total_overall:,.2f}")
        # Show both overall and view cum% for clarity
        display = agg_top.rename(columns={
            group_col: "group",
            "cum_pct": "cum_pct_view",
            "cum_value": "cum_value_view"
        })
        st.dataframe(display)
        csv = display.to_csv(index=False).encode("utf-8")
        st.download_button(f"Download CSV ({level_name})", data=csv, file_name=f"pareto_{level_name.lower()}_{group_col}_{metric}_abc_{abc_sel}.csv", mime="text/csv")

# ------------------------------
# Sidebar controls
# ------------------------------
st.sidebar.header("Controls")
metric = st.sidebar.radio("Metric", ["total_sales", "stock_on_hand"], index=0)
abc_sel = st.sidebar.selectbox("ABC Class", ["All","A","B","C"], index=0)
top_n = st.sidebar.slider("Top N (sorted by metric)", 5, 200, 40, 5)

# Global text filter
global_filter = st.sidebar.text_input("Global Filter (contains, optional)")
base = df.copy()
if global_filter.strip():
    mask = False
    for col in ["item_code", "department", "category", "sub_cat1", "sub_cat2"]:
        mask = mask | base[col].astype(str).str.contains(global_filter, case=False, na=False)
    base = base[mask]

# Cascading options with "All"
def with_all(options):
    opts = ["All"] + sorted([str(x) for x in pd.Series(options).dropna().unique()])
    return opts

dep_opts = with_all(base["department"])
dep_sel = st.sidebar.selectbox("Department", dep_opts)

filtered = base.copy()
if dep_sel != "All":
    filtered = filtered[filtered["department"].astype(str) == dep_sel]

cat_opts = with_all(filtered["category"])
cat_sel = st.sidebar.selectbox("Category", cat_opts)
if cat_sel != "All":
    filtered = filtered[filtered["category"].astype(str) == cat_sel]

sub1_opts = with_all(filtered["sub_cat1"])
sub1_sel = st.sidebar.selectbox("Sub Cat 1", sub1_opts)
if sub1_sel != "All":
    filtered = filtered[filtered["sub_cat1"].astype(str) == sub1_sel]

sub2_opts = with_all(filtered["sub_cat2"])
sub2_sel = st.sidebar.selectbox("Sub Cat 2", sub2_opts)
if sub2_sel != "All":
    filtered = filtered[filtered["sub_cat2"].astype(str) == sub2_sel]

st.markdown("---")
st.subheader("Drilldown Results (ABC applied to each level)")

# Tabs for each level (includes Item Code)
tabs = st.tabs(["Department", "Category", "Sub Cat 1", "Sub Cat 2", "Item Code"])

with tabs[0]:
    show_block(base, "Department", "department", metric, top_n, abc_sel)

with tabs[1]:
    work_cat = base if dep_sel == "All" else base[base["department"].astype(str) == dep_sel]
    show_block(work_cat, "Category", "category", metric, top_n, abc_sel)

with tabs[2]:
    work_sub1 = base.copy()
    if dep_sel != "All":
        work_sub1 = work_sub1[work_sub1["department"].astype(str) == dep_sel]
    if cat_sel != "All":
        work_sub1 = work_sub1[work_sub1["category"].astype(str) == cat_sel]
    show_block(work_sub1, "Sub Cat 1", "sub_cat1", metric, top_n, abc_sel)

with tabs[3]:
    work_sub2 = base.copy()
    if dep_sel != "All":
        work_sub2 = work_sub2[work_sub2["department"].astype(str) == dep_sel]
    if cat_sel != "All":
        work_sub2 = work_sub2[work_sub2["category"].astype(str) == cat_sel]
    if sub1_sel != "All":
        work_sub2 = work_sub2[work_sub2["sub_cat1"].astype(str) == sub1_sel]
    show_block(work_sub2, "Sub Cat 2", "sub_cat2", metric, top_n, abc_sel)

with tabs[4]:
    work_item = base.copy()
    if dep_sel != "All":
        work_item = work_item[work_item["department"].astype(str) == dep_sel]
    if cat_sel != "All":
        work_item = work_item[work_item["category"].astype(str) == cat_sel]
    if sub1_sel != "All":
        work_item = work_item[work_item["sub_cat1"].astype(str) == sub1_sel]
    if sub2_sel != "All":
        work_item = work_item[work_item["sub_cat2"].astype(str) == sub2_sel]
    show_block(work_item, "Item Code", "item_code", metric, top_n, abc_sel)

st.caption("ABC classes are computed against the overall (unfiltered) total at each level; the plotted cumulative line reflects only the filtered view.")
