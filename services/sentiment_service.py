import logging
import re
from typing import Any
import numpy as np
import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)

# Lexicons tuned for Malaysian English / campus food reviews / informal diary rants
POSITIVE_WORDS = {
    "delicious", "fresh", "crispy", "tender", "generous", "comforting",
    "fire", "nice", "worth", "solid", "good", "mantap", "sedap", "huge",
    "shiok", "flavourful", "flavorful", "tasty", "love", "favorite",
    "favourite", "superb", "satisfying", "juicy", "heaven", "banger",
    "cheap", "affordable", "steal", "plenty", "fragrant", "unreal"
}

NEGATIVE_WORDS = {
    "fuck", "edging", "pikachu", "scam", "rip-off", "ripoff", "robbery",
    "disappoint", "disappointing", "disappointed", "cold", "stale", "bland",
    "oily", "dry", "waste", "expensive", "terrible", "regret", "overpriced",
    "horrible", "rubbish", "worst", "greasy", "rubbery", "hard", "tough",
    "salty", "msg", "sour", "inedible", "raw", "tiny", "little", "scant",
    "bad", "scrammed", "edgy", "gross", "yuck"
}

PHRASE_MODIFIERS = {
    "not good": -1.5,
    "not taste": -1.5,
    "no taste": -1.2,
    "not worth": -2.0,
    "waste of": -2.0,
    "too expensive": -1.8,
    "surprised pikachu": -1.5,
    "fuck htc": -2.5,
    "bad taste": -1.8,
    "less rice": -0.5,
    "so good": 1.5,
    "very good": 1.5,
    "super fresh": 1.8,
    "really nice": 1.4,
    "worth it": 1.8,
}


def analyze_text_sentiment(text: str) -> dict[str, Any]:
    """
    Fast rule-based sentiment and rant intensity scoring on food diary descriptions.
    Returns:
        score: float between -1.0 (pure rage) and +1.0 (pure satisfaction)
        rant_intensity: int from 0 to 100%
        label: 'Rant / Regret', 'Neutral / Okay', or 'Satisfied / Comfort'
        highlighted_words: list of detected emotion keywords
    """
    if not text or not isinstance(text, str):
        return {
            "score": 0.0,
            "rant_intensity": 0,
            "label": "Neutral / Okay",
            "highlighted_words": [],
        }

    cleaned = text.lower()
    pos_score = 0.0
    neg_score = 0.0
    found_words = []

    # Check key multi-word phrases first
    for phrase, weight in PHRASE_MODIFIERS.items():
        if phrase in cleaned:
            if weight < 0:
                neg_score += abs(weight)
                found_words.append(phrase)
            else:
                pos_score += weight
                found_words.append(phrase)

    # Tokenize words
    tokens = re.findall(r"\b[a-z]{3,}\b", cleaned)
    for word in tokens:
        if word in POSITIVE_WORDS:
            pos_score += 1.0
            found_words.append(word)
        elif word in NEGATIVE_WORDS:
            neg_score += 1.2  # Negative words carry slightly more weight in rants
            found_words.append(word)

    total = pos_score + neg_score
    if total == 0:
        return {
            "score": 0.0,
            "rant_intensity": 0,
            "label": "Neutral / Okay",
            "highlighted_words": [],
        }

    raw_score = (pos_score - neg_score) / (total + 0.5)
    normalized_score = float(np.clip(raw_score, -1.0, 1.0))

    rant_intensity = int(min(100, (neg_score / (total + 0.5)) * 100))

    if normalized_score <= -0.15:
        label = "Rant / Regret"
    elif normalized_score >= 0.20:
        label = "Satisfied / Comfort"
    else:
        label = "Neutral / Okay"

    return {
        "score": round(normalized_score, 2),
        "rant_intensity": rant_intensity,
        "label": label,
        "highlighted_words": list(set(found_words)),
    }


@st.cache_data(show_spinner=False)
def enrich_df_with_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Enrich food DataFrame with sentiment scores, rant intensity, and labels."""
    if df is None or df.empty:
        return df

    out = df.copy()
    if "description" not in out.columns:
        out["description"] = ""

    scores = []
    intensities = []
    labels = []
    keywords = []

    for desc in out["description"].fillna("").astype(str):
        res = analyze_text_sentiment(desc)
        scores.append(res["score"])
        intensities.append(res["rant_intensity"])
        labels.append(res["label"])
        keywords.append(", ".join(res["highlighted_words"]))

    out["sentiment_score"] = scores
    out["rant_intensity"] = intensities
    out["sentiment_label"] = labels
    out["sentiment_keywords"] = keywords
    return out


def get_sentiment_aggregates(df: pd.DataFrame) -> dict[str, Any]:
    """Calculate summary statistics, Hall of Shame, and Hall of Fame."""
    if df is None or df.empty:
        return {}

    work_df = df.copy()
    if "sentiment_score" not in work_df.columns:
        work_df = enrich_df_with_sentiment(work_df)

    has_desc = work_df[work_df["description"].str.strip().str.len() > 5]
    total_with_notes = len(has_desc)

    label_counts = work_df["sentiment_label"].value_counts().to_dict()
    rant_count = label_counts.get("Rant / Regret", 0)
    comfort_count = label_counts.get("Satisfied / Comfort", 0)
    neutral_count = label_counts.get("Neutral / Okay", 0)

    # Hall of Shame (Restaurants with highest average rant intensity, min 3 meals)
    rest_stats = (
        has_desc.groupby("restaurant_name")
        .agg(
            meal_count=("sentiment_score", "count"),
            avg_sentiment=("sentiment_score", "mean"),
            avg_rant=("rant_intensity", "mean"),
            worst_quote=("description", lambda s: s.iloc[0] if len(s) else ""),
        )
        .reset_index()
    )

    qualified_rest = rest_stats[rest_stats["meal_count"] >= 3]

    hall_of_shame = (
        qualified_rest.sort_values("avg_sentiment", ascending=True)
        .head(6)
        .to_dict(orient="records")
    )

    hall_of_fame = (
        qualified_rest.sort_values("avg_sentiment", ascending=False)
        .head(6)
        .to_dict(orient="records")
    )

    # Most ranted individual dish logs
    top_rants = (
        has_desc[has_desc["sentiment_label"] == "Rant / Regret"]
        .sort_values("rant_intensity", ascending=False)
        .head(10)
    )

    return {
        "total_notes": total_with_notes,
        "rant_count": rant_count,
        "comfort_count": comfort_count,
        "neutral_count": neutral_count,
        "hall_of_shame": hall_of_shame,
        "hall_of_fame": hall_of_fame,
        "top_rants": top_rants,
    }


def call_gemini_palate_roast(api_key: str, df: pd.DataFrame) -> str:
    """Use Gemini 2.0/1.5 Flash to generate a humorous culinary personality roast."""
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return "⚠️ `google-genai` is not installed. Please run `pip install google-genai`."

    if not api_key:
        return "⚠️ Please provide a Gemini API key in `.streamlit/secrets.toml` or the setup box."

    work_df = enrich_df_with_sentiment(df)
    rants = work_df[work_df["sentiment_label"] == "Rant / Regret"].sort_values(
        "rant_intensity", ascending=False
    ).head(12)

    praises = work_df[work_df["sentiment_label"] == "Satisfied / Comfort"].sort_values(
        "sentiment_score", ascending=False
    ).head(12)

    rant_samples = []
    for _, r in rants.iterrows():
        desc = str(r["description"]).replace("\n", " ")[:140]
        rant_samples.append(f"- {r['dish_name']} at {r['restaurant_name']} (RM {r['numeric_price']}): \"{desc}\"")

    praise_samples = []
    for _, r in praises.iterrows():
        desc = str(r["description"]).replace("\n", " ")[:140]
        praise_samples.append(f"- {r['dish_name']} at {r['restaurant_name']} (RM {r['numeric_price']}): \"{desc}\"")

    prompt = f"""
You are an expert Social Media & Culinary Sentiment Analyst specializing in Malaysian campus and street food culture.
You are analyzing a user's authentic personal food diary containing honest notes, humorous complaints, and rants from 2022 to 2026.

ACTUAL SAMPLE OF ANGRY RANTS & REGRETS:
{chr(10).join(rant_samples) if rant_samples else "No intense rants detected."}

ACTUAL SAMPLE OF PRAISE & COMFORT MEALS:
{chr(10).join(praise_samples) if praise_samples else "No intense praises detected."}

GENERATE A HILARIOUS, WITTY, AND INSIGHTFUL REPORT WITH THESE EXACT HEADINGS:

### 🎭 Culinary Persona Title & Bio
(Give them a funny, accurate title like 'The Pragmatic Campus Gravy-Enthusiast with Severe Cafeteria Trust Issues' and a 2-3 sentence roast of their dining psychology.)

### 📉 The Top 3 Dietary Vendettas
(Identify the 3 recurring things that make them furious: e.g., shrinking portions, unexpected cafeteria price hikes, lackluster curries, false advertising.)

### 🌟 The Unquestioned Comfort Havens
(What flavor profiles or spots are their true emotional safety nets where they never complain?)

### ⚖️ The Golden Rules of Junn's Stomach
(3 tongue-in-cheek commandments for anyone taking them out to eat, based on their notes.)

Keep the tone sharp, witty, Malaysian-context aware, and empathetic. Do not be generic!
"""

    client = genai.Client(api_key=api_key)
    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.8,
                max_output_tokens=1000,
            ),
        )
        return response.text or "🍜 Couldn't generate roast."
    except Exception as e:
        logger.error(f"Gemini roast failed: {e}")
        return f"⚠️ Error generating AI roast: {e}"
