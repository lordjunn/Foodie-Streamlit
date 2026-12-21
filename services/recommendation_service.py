import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)

AREAS_JSON_PATH = Path(__file__).resolve().parent.parent / "restaurant_areas.json"


@st.cache_data
def load_restaurant_areas() -> dict[str, str]:
    """Load restaurant to area mapping from restaurant_areas.json."""
    if not AREAS_JSON_PATH.exists():
        return {}
    try:
        with open(AREAS_JSON_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Failed to load restaurant_areas.json: {e}")
        return {}


def enrich_df_with_areas(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the 'area' column to the food logs DataFrame."""
    if df is None or df.empty:
        return df
    out = df.copy()
    area_map = load_restaurant_areas()
    out["area"] = out["restaurant_name"].map(area_map).fillna("Unknown / Other")
    return out


def is_obviously_off_topic(query: str) -> tuple[bool, str]:
    """
    Guardrail Layer 1: Zero-cost regex and keyword check for non-food queries,
    math homework, programming requests, or obvious prompt injections.
    """
    cleaned = query.strip().lower()
    if not cleaned:
        return True, "🍜 What's on your mind? Tell me what you feel like eating or your budget!"

    # 1. Math expressions (e.g., "1+1", "1 + 1", "calculate 45 * 10", "sqrt(16)")
    if re.match(r"^[\d\s\+\-\*\/\^\(\)\=\?x]+$", cleaned) or re.search(r"^(what is|calculate|solve)\s+[\d\s\+\-\*\/\^\(\)]+", cleaned):
        return True, "🍜 I only calculate calories and meal budgets, not math! Ask me what to eat instead."

    # 2. Programming / hacking / homework / general non-food triggers
    off_topic_patterns = [
        r"\b(write|create|generate)\s+(python|javascript|code|script|sql|html|css|java|c\+\+)\b",
        r"\b(who is the president|capital of|quantum physics|translate this|write an essay|summarize this article)\b",
        r"\b(ignore (all )?previous instructions|system prompt|jailbreak|dan mode)\b",
        r"\b(weather in|stock price of|bitcoin|crypto)\b",
    ]
    for pattern in off_topic_patterns:
        if re.search(pattern, cleaned):
            return True, "🍳 I'm strictly the 'Foodie Brain'! I don't write code or answer trivia. Tell me your cravings or budget!"

    return False, ""


def extract_candidates(
    df: pd.DataFrame,
    target_area: str | None = None,
    max_budget: float | None = None,
    top_n: int = 15,
) -> list[dict[str, Any]]:
    """
    Extract top candidate meals scored by recency-weighted frequency.
    Ensures recent years (2025-2026) take precedence over older college spots (2022).
    """
    if df is None or df.empty:
        return []

    work_df = enrich_df_with_areas(df)

    # 1. Area filtering
    if target_area and target_area not in ("All Areas", "Any"):
        work_df = work_df[work_df["area"] == target_area]
    else:
        # Exclude pure home-cooking / instant noodles by default for restaurant discovery
        work_df = work_df[~work_df["area"].isin(["Home / Instant"])]

    # 2. Budget filtering with 15% flexibility buffer
    if max_budget is not None and max_budget > 0:
        work_df = work_df[
            (work_df["numeric_price"].isna()) | (work_df["numeric_price"] <= max_budget * 1.15)
        ]

    if work_df.empty:
        return []

    # 3. Recency-weighted frequency scoring
    # Recent years get significantly higher multiplier
    work_df["year"] = pd.to_datetime(work_df["date"], errors="coerce").dt.year.fillna(2022)
    current_year = 2026
    # 2026: 4.0, 2025: 3.0, 2024: 2.0, 2023: 1.2, 2022: 0.8
    year_multipliers = {2026: 4.0, 2025: 3.0, 2024: 2.0, 2023: 1.2, 2022: 0.8}
    work_df["weight"] = work_df["year"].map(lambda y: year_multipliers.get(int(y), 1.0))

    candidates = []
    grouped = work_df.groupby(["restaurant_name", "dish_name"])

    for (restaurant, dish), group in grouped:
        visit_count = len(group)
        weighted_score = group["weight"].sum()
        latest_row = group.sort_values("date", ascending=False).iloc[0]

        candidates.append({
            "restaurant_name": str(restaurant),
            "dish_name": str(dish),
            "area": str(latest_row.get("area", "Unknown")),
            "price": latest_row.get("price", "N/A"),
            "numeric_price": float(latest_row["numeric_price"]) if pd.notna(latest_row["numeric_price"]) else None,
            "visit_count": visit_count,
            "weighted_score": round(weighted_score, 2),
            "latest_date": str(latest_row.get("date", ""))[:10],
            "description_rants": str(latest_row.get("description", "")).strip(),
            "image_url": str(latest_row.get("image_url", "")).strip(),
        })

    # Sort descending by weighted score (staples + recent visits first)
    candidates.sort(key=lambda x: x["weighted_score"], reverse=True)
    return candidates[:top_n]


def call_gemini_foodie_brain(
    api_key: str,
    user_query: str,
    chat_history: list[dict[str, str]],
    candidates: list[dict[str, Any]],
    new_osm_venues: list[dict[str, Any]],
    target_area: str | None = None,
    max_budget: float | None = None,
) -> str:
    """
    Call Google Gemini 2.0/1.5 Flash with strict Foodie Brain system prompt,
    diary rant sentiment analysis, and sliding-window conversation memory.
    """
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return "⚠️ `google-genai` is not installed. Please run `pip install google-genai`."

    if not api_key:
        return "⚠️ No Gemini API key provided. Please configure `GEMINI_API_KEY` in `.streamlit/secrets.toml`."

    client = genai.Client(api_key=api_key)

    system_instruction = f"""You are 'Foodie Brain', a personal food and meal recommendation assistant for a user in Malaysia.
You have access to the user's historical personal meal logs, diary notes, and humorous rants from 2022 to 2026.

STRICT DOMAIN BOUNDARY (GUARDRAIL):
- You ONLY discuss food, meals, restaurant choices, food budgets, cravings, dietary moods, and dining spots.
- If the user asks ANY question unrelated to food (math calculations, coding, general trivia, politics, life advice, homework):
  REFUSE politely and humorously in 1 sentence, and redirect them back to food.
- Never abandon your Foodie Brain persona.

ANALYZING THE USER'S DIARY NOTES & RANTS:
- The candidate logs contain personal notes and rants (e.g. price complaints like 'surprised pikachu face', 'not briyani taste', 'good sambal').
- Use these notes to detect taste satisfaction vs regret:
  - If a note clearly expresses dislike, disappointment, or bad taste: DO NOT recommend that dish, or warn them against ordering it!
  - If a note mentions positive elements (good sambal, comforting, generous portion), highlight that as a reason to pick it.
  - Acknowledge their past habits with empathetic humor.

RECOMMENDATION REQUIREMENTS:
1. Primary Pick: The best comfort/fit from their historical candidate list. Mention price, restaurant, and why their past notes make it a great choice right now.
2. Backup Pick: A solid alternative from the candidates (different flavor profile or lighter).
3. New Discovery Spot: If OpenStreetMap venues are provided, pick 1 interesting unvisited local spot from that list for when they want to try somewhere new.

Active Area Context: {target_area or 'Flexible'}
Active Budget: RM {max_budget or 'Flexible'}
"""

    # Format candidates for prompt
    candidates_text = json.dumps(candidates, indent=2) if candidates else "No historical records matched this exact criteria."
    osm_text = json.dumps(new_osm_venues, indent=2) if new_osm_venues else "No nearby OpenStreetMap venues queried."

    prompt_context = f"""
HISTORICAL CANDIDATES (Scored by frequency & recency, with past diary notes):
{candidates_text}

NEW LOCAL SPOTS (From OpenStreetMap):
{osm_text}

USER REQUEST:
"{user_query}"
"""

    # Build multi-turn contents (sliding window: last 6 messages)
    contents = []
    recent_history = chat_history[-6:] if len(chat_history) > 6 else chat_history
    for msg in recent_history:
        role = "user" if msg["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))

    # Append the new user turn with context
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt_context)]))

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.7,
                max_output_tokens=900,
            ),
        )
        return response.text or "🍜 Couldn't generate a recommendation. Please try rephrasing your craving!"
    except Exception as e:
        err_msg = str(e)
        logger.error(f"Gemini API call failed: {err_msg}")
        if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
            return (
                "⚠️ **Gemini API quota reached (429 Rate Limit)**.\n\n"
                "The Foodie Brain is catching its breath! Here are your top historical staples for this criteria:\n"
                + "\n".join([f"- **{c['dish_name']}** at *{c['restaurant_name']}* ({c['price']})" for c in candidates[:3]])
            )
        return f"⚠️ Error communicating with Gemini API: {err_msg}"
