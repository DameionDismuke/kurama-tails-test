from fastapi import FastAPI

from .routes.health import router as health_router


app = FastAPI(
    title="KURAMA: Shinobi Mission Control",
    description="Multi-Agent AI Engineering Platform",
    version="0.1.0"
)


app.include_router(
    health_router,
    prefix="/api/v1"
)
