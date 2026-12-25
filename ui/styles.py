import streamlit as st

CUSTOM_CSS = """
<style>
/* Tighten main container padding */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
}

/* Hide default Streamlit deploy button & footer clutter */
[data-testid="stDeployButton"] {
    display: none;
}
footer {
    visibility: hidden;
}

/* Elevate st.metric into sleek dashboard cards */
[data-testid="stMetric"] {
    background-color: #181C26;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
[data-testid="stMetric"]:hover {
    border-color: rgba(255, 107, 74, 0.55);
    transform: translateY(-2px);
}
[data-testid="stMetricLabel"] {
    font-size: 0.8rem;
    color: #94A3B8;
    letter-spacing: 0.02em;
}
[data-testid="stMetricValue"] {
    font-size: 1.55rem;
    font-weight: 700;
    color: #F8FAFC;
}

/* Pill-style tab bar */
[data-baseweb="tab-list"] {
    gap: 0.45rem;
    background-color: #181C26;
    padding: 0.35rem;
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.06);
    flex-wrap: wrap;
}
[data-baseweb="tab"] {
    border-radius: 8px;
    padding: 0.4rem 0.85rem;
    font-size: 0.88rem;
    font-weight: 500;
    border: none !important;
    background-color: transparent;
}
[data-baseweb="tab"][aria-selected="true"] {
    background-color: #FF6B4A !important;
    color: #FFFFFF !important;
}
[data-baseweb="tab-highlight"] {
    display: none;
}

/* Cleaner bordered containers (gallery cards, expanders) */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 12px;
    border-color: rgba(255, 255, 255, 0.08);
    background-color: #141821;
}

/* Crisp rounded images with uniform cropping */
[data-testid="stImage"] img {
    border-radius: 10px;
    object-fit: cover;
}
</style>
"""


def inject_custom_css():
    """Apply custom dark foodie theme styling across the app."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
