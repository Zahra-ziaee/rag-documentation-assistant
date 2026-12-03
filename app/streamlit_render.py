"""Render-specific lightweight, guarded demo entrypoint."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["RAG_HOSTED_DEMO"] = "1"

from app.streamlit_app import main

if __name__ == "__main__":
    main(render_lite=True)
