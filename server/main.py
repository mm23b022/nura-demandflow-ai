"""
NURA DemandFlow AI - FastAPI backend.

Run from the project root:
    uvicorn server.main:app --reload --port 8000

API docs: http://localhost:8000/docs
If the frontend has been built (web/dist), it is served at http://localhost:8000/
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import os  # noqa: E402

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from server.api.routes import router  # noqa: E402
from server.services.state import get_state  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    st = get_state()                      # loads data + models, starts the live simulation
    if os.getenv("NURA_LIVE_AUTOSTART", "true").lower() != "true":
        st.live.pause()
    yield
    st.live.shutdown()


app = FastAPI(title="NURA DemandFlow AI API", version="1.0.0", lifespan=lifespan,
              description="Predictive demand forecasting and EV-aware driver repositioning. "
                          "All data is SYNTHETIC DEMONSTRATION DATA.")
_cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()] or ["*"]
app.add_middleware(CORSMiddleware, allow_origins=_cors_origins,
                   allow_methods=["*"], allow_headers=["*"])
app.include_router(router)

DIST = ROOT / "web" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = (DIST / path).resolve()
        if path and f.is_file() and DIST.resolve() in f.parents:      # never serve files outside web/dist
            return FileResponse(f)
        return FileResponse(DIST / "index.html")
