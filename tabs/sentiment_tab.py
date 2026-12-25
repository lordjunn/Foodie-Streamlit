import os
import streamlit as st
import pandas as pd
import plotly.express as px

from services.sentiment_service import (
    enrich_df_with_sentiment,
    get_sentiment_aggregates,
    call_gemini_palate_roast,
)


def _get_api_key() -> str | None:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ.get("GEMINI_API_KEY")
    if "temp_gemini_key" in st.session_state and st.session_state["temp_gemini_key"]:
        return st.session_state["temp_gemini_key"]
    return None


def render_sentiment_tab(filtered_df: pd.DataFrame):
    st.header("🎭 The Regret Index & Rant Radar")
    st.caption("Social Media Computing & Diary NLP: Mining emotional satisfaction, grievances, and comfort food across 5,000+ meals.")

    if filtered_df is None or filtered_df.empty:
        st.info("No meal logs available for sentiment analysis.")
        return

    # Enrich dataset with sentiment and rant intensity
    with st.spinner("Analyzing diary sentiment & rant intensity..."):
        df_sent = enrich_df_with_sentiment(filtered_df)
        stats = get_sentiment_aggregates(df_sent)

    if not stats or stats.get("total_notes", 0) == 0:
        st.warning("No diary notes or descriptions found in current filter selection.")
        return

    # ---------------------------------------------------------
    # 1. Hero KPI Row
    # ---------------------------------------------------------
    k1, k2, k3, k4 = st.columns(4)
    total_notes = stats["total_notes"]
    rant_count = stats["rant_count"]
    comfort_count = stats["comfort_count"]
    rant_pct = (rant_count / total_notes * 100) if total_notes > 0 else 0
    comfort_pct = (comfort_count / total_notes * 100) if total_notes > 0 else 0

    k1.metric("📝 Notes Analyzed", f"{total_notes:,}")
    k2.metric("🤬 Rants & Regrets", f"{rant_count:,}", f"{rant_pct:.1f}% of notes")
    k3.metric("🥰 Comfort Meals", f"{comfort_count:,}", f"{comfort_pct:.1f}% of notes")

    shame = stats.get("hall_of_shame", [])
    top_complaint = shame[0]["restaurant_name"] if shame else "None"
    k4.metric("🚨 Peak Rant Spot", top_complaint[:18])

    st.markdown("---")

    # ---------------------------------------------------------
    # 2. Sentiment Charts (Distribution & Price vs Rant)
    # ---------------------------------------------------------
    c_left, c_right = st.columns(2)

    with c_left:
        st.subheader("📊 Sentiment Breakdown")
        dist_df = pd.DataFrame({
            "Mood": ["🥰 Comfort", "😐 Neutral", "🤬 Rant / Regret"],
            "Count": [stats["comfort_count"], stats["neutral_count"], stats["rant_count"]],
        })
        fig_donut = px.pie(
            dist_df,
            values="Count",
            names="Mood",
            hole=0.45,
            color="Mood",
            color_discrete_map={
                "🥰 Comfort": "#2ca02c",
                "😐 Neutral": "#7f7f7f",
                "🤬 Rant / Regret": "#d62728",
            },
        )
        fig_donut.update_layout(height=340, margin=dict(t=20, b=20, l=10, r=10))
        st.plotly_chart(fig_donut, use_container_width=True)

    with c_right:
        st.subheader("💸 Price vs. Rant Intensity")
        scatter_df = df_sent.dropna(subset=["numeric_price"]).copy()
        if not scatter_df.empty:
            fig_scatter = px.scatter(
                scatter_df,
                x="numeric_price",
                y="rant_intensity",
                color="sentiment_label",
                hover_data=["dish_name", "restaurant_name", "price"],
                color_discrete_map={
                    "Satisfied / Comfort": "#2ca02c",
                    "Neutral / Okay": "#7f7f7f",
                    "Rant / Regret": "#d62728",
                },
                labels={"numeric_price": "Price (RM)", "rant_intensity": "Rant Intensity (%)"},
            )
            fig_scatter.update_layout(height=340, margin=dict(t=20, b=20, l=10, r=10))
            st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("---")

    # ---------------------------------------------------------
    # 3. Hall of Shame vs Hall of Fame
    # ---------------------------------------------------------
    st.subheader("🏆 The Hall of Shame vs. 🌟 The Hall of Fame")
    col_shame, col_fame = st.columns(2)

    with col_shame:
        st.error("### 🤬 Hall of Shame (Highest Regret Rate)")
        st.caption("Spots with at least 3 visits that triggered the most disappointed rants.")
        if shame:
            for s in shame:
                st.markdown(f"**📍 {s['restaurant_name']}** — Avg Rant: `{s['avg_rant']:.0f}%` ({s['meal_count']} meals)")
                if s.get("worst_quote"):
                    clean_q = str(s["worst_quote"]).replace("\n", " ")[:120]
                    st.caption(f"*“{clean_q}...”*")
                st.divider()
        else:
            st.info("No significant repeat grievance spots detected.")

    with col_fame:
        st.success("### 🥰 Hall of Fame (Pure Comfort Havens)")
        st.caption("Reliable spots with the highest praise and satisfaction scores.")
        fame = stats.get("hall_of_fame", [])
        if fame:
            for f in fame:
                st.markdown(f"**📍 {f['restaurant_name']}** — Avg Satisfaction: `+{f['avg_sentiment']:.2f}` ({f['meal_count']} meals)")
                if f.get("worst_quote"):
                    clean_q = str(f["worst_quote"]).replace("\n", " ")[:120]
                    st.caption(f"*“{clean_q}...”*")
                st.divider()
        else:
            st.info("No significant repeat comfort spots detected.")

    st.markdown("---")

    # ---------------------------------------------------------
    # 4. AI Palate Roast & Persona Generator (Gemini)
    # ---------------------------------------------------------
    st.subheader("🤖 Roast My Tastebuds (Gemini AI Palate Persona)")
    st.caption("Let Gemini 2.0 Flash analyze your actual diary rants and synthesize your dining psychology.")

    api_key = _get_api_key()
    if not api_key:
        st.info("💡 Add a `GEMINI_API_KEY` in `.streamlit/secrets.toml` or the setup box in 'What Should I Eat?' to unlock your AI Palate Roast.")
    else:
        if "palate_roast" not in st.session_state:
            st.session_state["palate_roast"] = None

        if st.button("🔥 Generate AI Eating Persona & Grievances Roast", use_container_width=True):
            with st.spinner("🍳 Synthesizing your 4-year rant archive..."):
                roast = call_gemini_palate_roast(api_key, df_sent)
                st.session_state["palate_roast"] = roast

        if st.session_state.get("palate_roast"):
            st.markdown(st.session_state["palate_roast"])

    st.markdown("---")

    # ---------------------------------------------------------
    # 5. Interactive Raw Rant Inspector
    # ---------------------------------------------------------
    st.subheader("🔍 Raw Rant Inspector")
    min_rant = st.slider("Filter by minimum Rant Intensity (%)", 0, 100, 40, step=10)
    rant_matches = df_sent[df_sent["rant_intensity"] >= min_rant].sort_values("rant_intensity", ascending=False)

    st.caption(f"Showing {len(rant_matches)} log entries with Rant Intensity >= {min_rant}%")

    if not rant_matches.empty:
        for _, row in rant_matches.head(12).iterrows():
            with st.container():
                rc1, rc2 = st.columns([1, 4])
                with rc1:
                    img = row.get("image_url")
                    if img and str(img).startswith("http"):
                        st.image(img, use_container_width=True)
                    else:
                        st.markdown("🍽️")
                with rc2:
                    p_label = f"RM {row['numeric_price']:.2f}" if pd.notna(row.get("numeric_price")) else str(row.get("price", "N/A"))
                    st.markdown(f"**{row['dish_name']}** · `📍 {row['restaurant_name']}` · **{p_label}**")
                    st.markdown(f"**Rant Intensity:** `{row['rant_intensity']}%` | Keywords: *{row.get('sentiment_keywords', '')}*")
                    st.info(f"“{row.get('description', '')}”")
                st.divider()
    else:
        st.info(f"No logs found with Rant Intensity >= {min_rant}%. Your palate was calm!")
