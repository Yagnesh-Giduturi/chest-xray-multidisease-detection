"""Root-level Streamlit entry point for the chest X-ray research dashboard."""
from pathlib import Path
import runpy


if __name__ == "__main__":
    app_path = Path(__file__).resolve().parent / "frontend" / "streamlit_app.py"
    runpy.run_path(str(app_path), run_name="__main__")
