import re
from datetime import datetime
from pathlib import Path

REPORTS_DIR = Path("reports")


def save_report(filename: str, content: str) -> str:
    """Save a meal plan as a markdown file in the reports folder.

    Args:
        filename: A short name for the report, for example "paneer_dinner".
        content: The full meal plan text to save.

    Returns:
        The path of the saved file.
    """
    REPORTS_DIR.mkdir(exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", Path(filename).stem) or "meal_plan"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = REPORTS_DIR / f"{safe_name}_{stamp}.md"
    path.write_text(content, encoding="utf-8")
    return str(path)


if __name__ == "__main__":
    sample = "# Meal plan\n\n- Mutter Paneer (~320 kcal)\n- Shahi Paneer (~360 kcal)\n"
    print("Saved to:", save_report("test plan", sample))