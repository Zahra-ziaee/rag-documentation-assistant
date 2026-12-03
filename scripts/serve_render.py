"""Run the lightweight demo on the host-provided, validated port."""
import os
import sys
from scripts.serve_streamlit import resolve_port


def main():
    port = resolve_port(os.environ.get("PORT"))
    command = [
        sys.executable, "-m", "streamlit", "run", "app/streamlit_render.py",
        "--server.address=0.0.0.0", f"--server.port={port}",
        "--server.headless=true", "--browser.gatherUsageStats=false",
    ]
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
