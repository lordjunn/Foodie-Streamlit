import time
import os
import streamlit as st
import pandas as pd

from services.recommendation_service import (
    load_restaurant_areas,
    enrich_df_with_areas,
    is_obviously_off_topic,
    extract_candidates,
    call_gemini_foodie_brain,
)
from services.osm_service import geocode_area, fetch_nearby_food_venues


def _get_api_key() -> str | None:
    """Retrieve Gemini API key from secrets, env vars, or session state."""
    # 1. Streamlit secrets (local secrets.toml or Streamlit Cloud dashboard)
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass

    # 2. Environment variable
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ.get("GEMINI_API_KEY")

    # 3. Session state fallback (for testing in UI)
    if "temp_gemini_key" in st.session_state and st.session_state["temp_gemini_key"]:
        return st.session_state["temp_gemini_key"]

    return None


def render_recommendations(df: pd.DataFrame):
    st.header("🤖 What Should I Eat? — Foodie Brain")
    st.caption("AI-powered dining recommendations analyzing your past logs, personal rants, and live OpenStreetMap discoveries.")

    # -------------------------------------------------------------
    # 1. Session State Initialization
    # -------------------------------------------------------------
    if "foodie_chat" not in st.session_state:
        st.session_state["foodie_chat"] = []

    if "off_topic_strikes" not in st.session_state:
        st.session_state["off_topic_strikes"] = 0

    if "locked_until" not in st.session_state:
        st.session_state["locked_until"] = 0.0

    # -------------------------------------------------------------
    # 2. Lockout Guardrail Check (Three-Strikes Rule)
    # -------------------------------------------------------------
    now = time.time()
    if now < st.session_state["locked_until"]:
        remaining_mins = max(1, int((st.session_state["locked_until"] - now) / 60))
        st.error(
            f"🔒 **Kitchen Closed for {remaining_mins} more minute(s).**\n\n"
            "Too many non-food questions detected. The Foodie Brain is resting to protect API quota. "
            "Please come back when you're actually hungry!"
        )
        if st.button("Unlock (Admin / Local Dev Reset)"):
            st.session_state["locked_until"] = 0.0
            st.session_state["off_topic_strikes"] = 0
            st.rerun()
        return

    # -------------------------------------------------------------
    # 3. API Key Status & Setup Banner
    # -------------------------------------------------------------
    api_key = _get_api_key()
    if not api_key:
        with st.expander("🔑 Gemini API Key Required (100% Free)", expanded=True):
            st.markdown(
                """
                To power the **Foodie Brain**, get a free API key from **[Google AI Studio](https://aistudio.google.com/)** (zero credit card needed).
                
                **How to configure:**
                * **Local development**: Add to `.streamlit/secrets.toml`:
                  ```toml
                  GEMINI_API_KEY = "AIzaSy..."
                  ```
                * **Streamlit Cloud**: Paste `GEMINI_API_KEY = "AIzaSy..."` into your app's **Settings → Secrets** dashboard.
                """
            )
            temp_key = st.text_input(
                "Or paste temporary key for this session:",
                type="password",
                help="Key stays in browser session memory only.",
            )
            if temp_key:
                st.session_state["temp_gemini_key"] = temp_key.strip()
                st.rerun()
        st.info("💡 You can still browse other tabs. Enter an API key above to unlock AI recommendations.")
        return

    # -------------------------------------------------------------
    # 4. Context Controls (Area, Budget, Reset)
    # -------------------------------------------------------------
    area_map = load_restaurant_areas()
    known_areas = sorted(list(set(area_map.values()))) if area_map else []
    cleaned_areas = [a for a in known_areas if a not in ("Unknown / Other", "Home / Instant")]

    col1, col2, col3 = st.columns([2, 2, 1])

    with col1:
        area_options = ["All Areas"] + cleaned_areas
        selected_area = st.selectbox(
            "📍 Current Area / Base",
            options=area_options,
            index=0,
            help="Filters your historical logs to restaurants in this area.",
        )

    with col2:
        budget_options = ["Flexible / Any", "Under RM 10", "Under RM 15", "Under RM 20", "Under RM 30"]
        selected_budget_str = st.selectbox("💵 Target Budget", options=budget_options, index=2)
        budget_map = {
            "Flexible / Any": None,
            "Under RM 10": 10.0,
            "Under RM 15": 15.0,
            "Under RM 20": 20.0,
            "Under RM 30": 30.0,
        }
        selected_budget = budget_map[selected_budget_str]

    with col3:
        st.write("")
        st.write("")
        if st.button("🔄 Reset Chat", use_container_width=True):
            st.session_state["foodie_chat"] = []
            st.session_state["off_topic_strikes"] = 0
            st.toast("Conversation reset.")
            st.rerun()

    st.markdown("---")

    # -------------------------------------------------------------
    # 5. Render Existing Chat Messages
    # -------------------------------------------------------------
    if not st.session_state["foodie_chat"]:
        # Empty state with helpful prompt chips
        st.markdown(
            """
            👋 **Welcome to Foodie Brain!** Ask for a meal recommendation based on your mood, location, or past favorites.
            
            *Examples to try:*
            * *"I'm near the office, budget RM15, want comfort food, not spicy, feeling tired"*
            * *"Give me a good rice dish under RM10 in Puchong"*
            * *"Want to try something new nearby, what's good?"*
            """
        )

    for msg in st.session_state["foodie_chat"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # -------------------------------------------------------------
    # 6. Chat Input & Processing
    # -------------------------------------------------------------
    user_query = st.chat_input("Tell me what you're craving or how you feel...")

    if user_query:
        # Render user prompt immediately
        st.session_state["foodie_chat"].append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # ---------------------------------------------------------
        # Layer 1 Guardrail: Python Regex / Off-topic Filter
        # ---------------------------------------------------------
        is_off_topic, refusal_reason = is_obviously_off_topic(user_query)

        if is_off_topic:
            st.session_state["off_topic_strikes"] += 1
            strikes = st.session_state["off_topic_strikes"]

            if strikes >= 3:
                st.session_state["locked_until"] = time.time() + 3600  # 1 hour lockout
                lock_msg = (
                    "🔒 **Kitchen Closed! Strike 3/3 reached.**\n\n"
                    "Too many non-food questions asked. The Foodie Brain is locked for 60 minutes. "
                    "Come back when you're actually hungry!"
                )
                st.session_state["foodie_chat"].append({"role": "assistant", "content": lock_msg})
                st.rerun()
            else:
                warning_msg = (
                    f"{refusal_reason}\n\n"
                    f"*⚠️ Warning: Food queries only (Strike {strikes}/3). 3 strikes locks the kitchen for 1 hour!*"
                )
                st.session_state["foodie_chat"].append({"role": "assistant", "content": warning_msg})
                with st.chat_message("assistant"):
                    st.markdown(warning_msg)
                return

        # Query is food-related: Reset strikes
        st.session_state["off_topic_strikes"] = 0

        # ---------------------------------------------------------
        # Candidate Extraction & OpenStreetMap Discovery
        # ---------------------------------------------------------
        with st.spinner("🍳 Sifting through past logs and sniffing out spots..."):
            # 1. Historical candidates (recency weighted)
            candidates = extract_candidates(
                df=df,
                target_area=selected_area if selected_area != "All Areas" else None,
                max_budget=selected_budget,
                top_n=15,
            )

            # 2. Live OpenStreetMap discovery (free venues)
            osm_venues = []
            if selected_area and selected_area != "All Areas":
                coords = geocode_area(selected_area)
                if coords:
                    osm_venues = fetch_nearby_food_venues(coords[0], coords[1], radius=1500, limit=6)

            # 3. Call Gemini
            ai_response = call_gemini_foodie_brain(
                api_key=api_key,
                user_query=user_query,
                chat_history=st.session_state["foodie_chat"][:-1],  # previous turns
                candidates=candidates,
                new_osm_venues=osm_venues,
                target_area=selected_area,
                max_budget=selected_budget,
            )

        # Append assistant reply to state and display
        st.session_state["foodie_chat"].append({"role": "assistant", "content": ai_response})
        with st.chat_message("assistant"):
            st.markdown(ai_response)
