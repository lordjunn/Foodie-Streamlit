import streamlit as st
import pandas as pd

from config import (
    TAHUN,
    BULAN,
    DEFAULT_IMG,
    DEFAULT_YEARS,
    DEFAULT_MONTHS,
)
from db import init_db
from services.data_service import (
    convert_df,
    load_or_bootstrap_data,
    run_incremental_scrape,
    handle_scrape,
)
from ui.filters import render_filters
from ui.styles import inject_custom_css
from tabs.dashboard import render_dashboard
from tabs.data_stats import render_data_stats
from tabs.visualizations import render_visualizations
from tabs.forecasting_tab import render_forecasting
from tabs.food_gallery import render_food_gallery
from tabs.compare import render_compare
from tabs.recommendations import render_recommendations
from tabs.sentiment_tab import render_sentiment_tab
from tabs.about import render_about


st.set_page_config(page_title="🍜 Junn Food Log Scraper & Data Explorer", layout="wide")
inject_custom_css()

init_db()

st.title("🍜 Junn Food Log Scraper & Data Science Explorer")

# Sidebar Data Sync & Controls
st.sidebar.header("Data Source & Sync")
if st.sidebar.button("🔄 Sync from GitHub"):
    st.cache_data.clear()
    refreshed_df = load_or_bootstrap_data(DEFAULT_YEARS, DEFAULT_MONTHS, DEFAULT_IMG)
    if not refreshed_df.empty:
        st.session_state["data"] = refreshed_df
        st.toast("✅ Synced latest data from GitHub!")
    else:
        st.toast("⚠️ Could not load remote data.")
    st.rerun()

clear_cache = st.sidebar.button("🗑️ Clear Cache")
if clear_cache:
    st.cache_data.clear()
    st.toast("In-memory cache cleared (CSV cache is kept).")

with st.sidebar.expander("🛠️ Manual Scraper & Backup", expanded=False):
    st.caption("Scrape directly from HTML logs if CSV is unavailable or out of date.")
    years = st.multiselect("Years", TAHUN, default=DEFAULT_YEARS)
    months = st.multiselect("Months", BULAN, default=DEFAULT_MONTHS)
    scrape_button = st.button("🔍 Start Scraping")
    st.markdown("---")
    scrape_all_button = st.button("🌎 Scrape All (Ignore Filters)")

    if scrape_button:
        handle_scrape(run_incremental_scrape(years, months, DEFAULT_IMG))

    if scrape_all_button:
        handle_scrape(run_incremental_scrape(TAHUN, BULAN, DEFAULT_IMG))

# Initial Data Load
if "data" not in st.session_state:
    auto_df = load_or_bootstrap_data(DEFAULT_YEARS, DEFAULT_MONTHS, DEFAULT_IMG)
    if not auto_df.empty:
        if not pd.api.types.is_datetime64_any_dtype(auto_df["date"]):
            auto_df["date"] = pd.to_datetime(auto_df["date"], errors="coerce")
        st.session_state["data"] = auto_df

st.header("📋 Data Explorer")
if "data" in st.session_state:
    df = st.session_state["data"]

    filtered_df = render_filters(df)

    tab_dash, tab_data, tab_viz, tab_forecast, tab_gallery, tab_compare, tab_recs, tab_sentiment, tab_about = st.tabs(
        [
            "🏠 Dashboard",
            "📋 Data & Stats",
            "📈 Visualizations",
            "🔮 Forecasting",
            "🍽️ Food Images",
            "🔄 Compare",
            "🤖 What Should I Eat?",
            "🎭 Rant Sentiment",
            "ℹ️ About",
        ]
    )

    with tab_dash:
        render_dashboard(filtered_df)

    with tab_data:
        render_data_stats(filtered_df, convert_df)

    with tab_viz:
        render_visualizations(filtered_df)

    with tab_forecast:
        render_forecasting(filtered_df)

    with tab_gallery:
        render_food_gallery(filtered_df, DEFAULT_IMG)

    with tab_compare:
        render_compare(filtered_df)

    with tab_recs:
        render_recommendations(df)

    with tab_sentiment:
        render_sentiment_tab(filtered_df)

    with tab_about:
        render_about()
else:
    st.info("👈 Start by syncing or scraping some data first!")
