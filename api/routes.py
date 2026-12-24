from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response
from sqlalchemy.orm import Session

from auth import issue_token, require_admin
from database import database_is_available, list_predictions, remove_prediction, save_prediction
from ridge import predict, prepare_series
from schemas import (
    ErrorResponse,
    ForwardRequest,
    ForwardResponse,
    HealthInfo,
    HistoryItem,
    HistoryQuery,
    LoginRequest,
    RidgeCleanArtifact,
    ServiceInfo,
    TokenResponse,
)

router = APIRouter()


def get_session(request: Request) -> Iterator[Session]:
    with Session(request.app.state.database_engine) as session:
        yield session


DatabaseSession = Annotated[Session, Depends(get_session)]


@router.get("/info", summary="Описание сервиса")
def get_info(request: Request) -> ServiceInfo:
    model: RidgeCleanArtifact | None = request.app.state.ridge_model
    return ServiceInfo(
        description="API для прогнозирования доходности акций ММК (MAGN) моделью Ridge Clean.",
        model="Ridge Clean" if model is not None else None,
        target=model.target if model is not None else None,
    )


@router.get(
    "/health",
    summary="Готовность сервиса",
    description="Проверяет загрузку модели и соединение с базой прогнозов.",
    responses={503: {"model": HealthInfo, "description": "Модель или база недоступна"}},
)
def get_health(request: Request, response: Response, session: DatabaseSession) -> HealthInfo:
    model_loaded = request.app.state.ridge_model is not None
    database_connected = database_is_available(session)
    ready = model_loaded and database_connected
    response.status_code = 200 if ready else 503
    return HealthInfo(
        status="ok" if ready else "unavailable",
        model_loaded=model_loaded,
        database_connected=database_connected,
    )


@router.post(
    "/forward",
    summary="Прогноз доходности моделью Ridge Clean",
    description=(
        "Передайте `series` с минутными барами MAGN, свечами MOEX и торговым календарём "
        "или `features` с одной подготовленной строкой признаков. "
        "Из `series` сервис рассчитывает признаки для последнего закрытого бара. "
        "Успешный прогноз сохраняется в истории."
    ),
    responses={
        400: {"model": ErrorResponse, "description": "Неподходящие признаки или некорректная история"},
        503: {"model": ErrorResponse, "description": "Модель, препроцессор или база прогнозов недоступны"},
    },
)
def forward(payload: ForwardRequest, request: Request, session: DatabaseSession) -> ForwardResponse:
    model: RidgeCleanArtifact | None = request.app.state.ridge_model
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Добавьте ridge_clean.json рядом с приложением и перезапустите сервер.",
        )

    features = payload.features
    try:
        if payload.series is not None:
            if model.preprocessing is None:
                raise HTTPException(
                    status_code=503,
                    detail="Добавьте параметры препроцессора командой attach_ridge_preprocessor.py и перезапустите сервер.",
                )
            features = prepare_series(payload.series, model.preprocessing)
        assert features is not None
        prediction = predict(model, features)
    except (ValueError, OverflowError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    result = ForwardResponse(target=model.target, prediction=prediction)
    save_prediction(session, result.target, result.prediction)
    return result


@router.get(
    "/history",
    summary="История прогнозов",
    description="Применяет фильтр по цели, затем возвращает страницу от новых записей к старым.",
    responses={503: {"model": ErrorResponse, "description": "База прогнозов недоступна"}},
)
def get_history(
    session: DatabaseSession, filters: Annotated[HistoryQuery, Query()]
) -> list[HistoryItem]:
    records = list_predictions(
        session, target=filters.target, limit=filters.limit, offset=filters.offset
    )
    return [HistoryItem.model_validate(record) for record in records]


@router.post(
    "/token",
    summary="Вход администратора",
    description="Принимает логин и пароль и выдаёт токен на 30 минут.",
    responses={
        401: {"model": ErrorResponse, "description": "Неверный логин или пароль"},
        503: {"model": ErrorResponse, "description": "Авторизация ещё не настроена"},
    },
)
def login(payload: LoginRequest, response: Response) -> TokenResponse:
    token = issue_token(payload)
    response.headers["Cache-Control"] = "no-store"
    return token


@router.delete(
    "/history/{prediction_id}",
    status_code=204,
    response_class=Response,
    dependencies=[Depends(require_admin)],
    summary="Удалить прогноз",
    description="Требуется JWT администратора. При успешном удалении тело ответа пустое.",
    responses={
        401: {"model": ErrorResponse, "description": "Токен отсутствует, недействителен или истёк"},
        403: {"model": ErrorResponse, "description": "Недостаточно прав"},
        404: {"model": ErrorResponse, "description": "Прогноз не найден"},
        503: {"model": ErrorResponse, "description": "Авторизация или база прогнозов недоступна"},
    },
)
def delete_prediction(
    prediction_id: Annotated[int, Path(ge=1, le=2**63 - 1)],
    session: DatabaseSession,
) -> None:
    if not remove_prediction(session, prediction_id):
        raise HTTPException(status_code=404, detail="Прогноз не найден.")
