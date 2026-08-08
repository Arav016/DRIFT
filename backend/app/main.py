from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.db.neo4j import close_driver, run_read
from app.routers import drugs, predict

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Close the shared Neo4j driver when the app shuts down."""
    yield
    close_driver()

app = FastAPI(
    title="DRIFT API",
    description="Drug Relationship and Interaction Forecasting Tool — knowledge graph API.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

app.include_router(drugs.router)
app.include_router(predict.router)

@app.get("/health", tags=["health"], summary="Liveness and database check")
def health() -> dict:
    """Report API status and whether the Neo4j graph is reachable."""
    try:
        run_read("RETURN 1 AS ok")
        return {"status": "ok", "database": "connected"}
    except Exception:
        return {"status": "degraded", "database": "unreachable"}
