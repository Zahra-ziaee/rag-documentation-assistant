"""Hosted demo entrypoint: always enable guarded, private demo behavior.

Streamlit Community Cloud main file: app/streamlit_cloud.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["RAG_HOSTED_DEMO"] = "1"

from app.streamlit_app import main  # noqa: E402

if __name__ == "__main__":
    main()
