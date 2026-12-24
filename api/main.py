from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from logging import getLogger
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import Engine, URL
from sqlalchemy.exc import OperationalError

from database import create_database_engine, upgrade_database
from ridge import load_model
from routes import router
from schemas import ErrorResponse

logger = getLogger(__name__)
MODEL_PATH = Path(__file__).with_name("ridge_clean.json")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    engine: Engine = app.state.database_engine
    try:
        app.state.ridge_model = load_model(app.state.model_path)
        upgrade_database(engine)
        yield
    finally:
        engine.dispose()


async def invalid_request(_request: Request, error: RequestValidationError) -> JSONResponse:
    # В ошибке возвращаем только описание поля и причину.
    detail = [
        {"loc": item["loc"], "msg": item["msg"], "type": item["type"]}
        for item in error.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": detail})


async def database_unavailable(_request: Request, error: OperationalError) -> JSONResponse:
    logger.error("Ошибка доступа к базе прогнозов", exc_info=error)
    response = ErrorResponse(detail="База прогнозов временно недоступна.")
    return JSONResponse(status_code=503, content=response.model_dump())


def create_app(
    *, database_url: str | URL | None = None, model_path: Path = MODEL_PATH
) -> FastAPI:
    app = FastAPI(title="Прогноз доходности акций", lifespan=lifespan)
    app.state.database_engine = create_database_engine(database_url)
    app.state.model_path = model_path
    app.add_exception_handler(RequestValidationError, invalid_request)
    app.add_exception_handler(OperationalError, database_unavailable)
    app.include_router(router)
    return app


app = create_app()
