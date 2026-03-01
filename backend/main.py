"""
Backend entrypoint for the demo reconstruction server.

Keeps `python main.py` working as documented in README.md by launching
the FastAPI app defined in `main_fastapi.py`.
"""

import uvicorn


def main() -> None:
    uvicorn.run("main_fastapi:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    main()
