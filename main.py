import uvicorn
from config import settings
from logger import logger

if __name__ == "__main__":
    is_dev = settings.ENV == "development"
    logger.info(f"Initializing Enterprise RAG System (env={settings.ENV}) on {settings.HOST}:{settings.PORT}...")
    uvicorn.run(
        "api:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=is_dev,
    )
