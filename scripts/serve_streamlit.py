"""Start Streamlit with a validated runtime port (works locally and on Render).

No network access or credentials are required to import this module.
"""

import os
import sys


def resolve_port(raw_port: str | None) -> int:
    """Return a safe TCP port, rejecting malformed deployment configuration."""
    if raw_port is None:
        return 8501
    if not isinstance(raw_port, str) or not raw_port.isascii() or not raw_port.isdigit():
        raise ValueError("PORT must be an integer between 1 and 65535.")
    port = int(raw_port)
    if not 1 <= port <= 65535:
        raise ValueError("PORT must be an integer between 1 and 65535.")
    return port


def streamlit_command(port: int) -> list[str]:
    """Return an argument vector without a shell or interpolated input."""
    if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
        raise ValueError("Invalid Streamlit port.")
    return [
        sys.executable,
        "-m", "streamlit", "run", "app/streamlit_app.py",
        "--server.address=0.0.0.0",
        f"--server.port={port}",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
    ]


def main() -> None:
    port = resolve_port(os.environ.get("PORT"))
    cmd = streamlit_command(port)
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
