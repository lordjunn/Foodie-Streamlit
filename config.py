import os
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent
LOCAL_CSV_PATH = BASE_DIR / "food.csv"

# Remote GitHub raw CSV sources
FOOD_MMU_CSV_URL = os.getenv(
    "FOOD_MMU_DATA_URL",
    "https://raw.githubusercontent.com/lordjunn/Food-MMU/main/Logs/menu_items2.csv",
)
DINE_WITH_JUNN_CSV_URL = os.getenv(
    "DINE_WITH_JUNN_DATA_URL",
    "https://raw.githubusercontent.com/lordjunn/Dine-With-Junn/main/data/menu_items2.csv",
)

REMOTE_CSV_SOURCES = [
    ("Food-MMU (Aug 22 - Aug 26)", FOOD_MMU_CSV_URL),
    ("Dine-With-Junn (Apr 26 & beyond)", DINE_WITH_JUNN_CSV_URL),
]

# Legacy single-source fallback
GITHUB_RAW_CSV_URL = FOOD_MMU_CSV_URL

IMAGE_BASE_URL = "https://lordjunn.github.io/Food-MMU/Logs/"
DINE_BASE_URL = "https://raw.githubusercontent.com/lordjunn/Dine-With-Junn/main/"
DEFAULT_IMG = "https://i.ytimg.com/vi/geOCvzwdt-s/maxresdefault.jpg"

current_yy = datetime.now().year % 100
TAHUN = list(range(22, max(26, current_yy) + 1))
BULAN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DEFAULT_YEARS = [25, 26]
DEFAULT_MONTHS = ["Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
