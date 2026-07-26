from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.configs.settings import settings
from app.api.routes import router
from app.utils.logger import logger

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.VERSION,
    description="Multimodal Document Intelligence System for Resume Understanding and ATS Optimization",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Enable CORS for frontend integrations
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.on_event("startup")
async def startup_event():
    logger.info(f"Starting {settings.APP_NAME} v{settings.VERSION}...")


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Shutting down Document Intelligence API backend.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.api.main:app", host="0.0.0.0", port=8000, reload=True)
