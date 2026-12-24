from datetime import UTC, datetime
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    SecretStr,
    field_validator,
    model_validator,
)

ReturnTarget = Literal["target_return_1m", "target_return_1d", "target_return_5d"]
FeatureValue = Annotated[float, Field(strict=True, allow_inf_nan=False)]
PositiveFeatureValue = Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0)]
NonnegativeFeatureValue = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0)]


class RidgeNumericPreprocessing(BaseModel):
    name: str
    fill: FiniteFloat
    mean: FiniteFloat
    scale: Annotated[FiniteFloat, Field(gt=0)]


class RidgeCategoricalPreprocessing(BaseModel):
    name: Literal["session", "phase", "day_type"]
    values: list[str] = Field(min_length=1)
    feature_names: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def check_categories(self) -> Self:
        if len(set(self.values)) != len(self.values) or len(self.values) != len(self.feature_names):
            raise ValueError("Каждому значению категории нужен один выходной признак")
        return self


class RidgePreprocessing(BaseModel):
    numeric: list[RidgeNumericPreprocessing] = Field(min_length=1)
    indicators: list[str]
    categorical: list[RidgeCategoricalPreprocessing]

    @model_validator(mode="after")
    def check_indicators(self) -> Self:
        if set(self.indicators) - {feature.name for feature in self.numeric}:
            raise ValueError("Индикаторы пропусков должны ссылаться на числовые признаки")
        return self

    def output_names(self) -> list[str]:
        return (
            [feature.name for feature in self.numeric]
            + [f"missing__{name}" for name in self.indicators]
            + [name for feature in self.categorical for name in feature.feature_names]
        )


class RidgeCleanArtifact(BaseModel):
    target: ReturnTarget
    fold: PositiveInt | None = None
    training_rows: PositiveInt | None = None
    regularization: Annotated[FiniteFloat, Field(gt=0)]
    feature_names: list[str] = Field(min_length=1)
    weights: list[FiniteFloat]
    intercept: FiniteFloat
    preprocessing: RidgePreprocessing | None = None

    @model_validator(mode="after")
    def check_feature_names_and_weights(self) -> Self:
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("Имена признаков должны быть уникальными")
        if len(self.weights) != len(self.feature_names):
            raise ValueError("Для каждого признака должен быть ровно один вес")
        if self.preprocessing is not None and self.preprocessing.output_names() != self.feature_names:
            raise ValueError("Порядок выходных признаков препроцессора должен совпадать с порядком весов")
        return self


class ServiceInfo(BaseModel):
    description: str
    model: str | None
    target: ReturnTarget | None


class HealthInfo(BaseModel):
    status: Literal["ok", "unavailable"]
    model_loaded: bool
    database_connected: bool


class MinuteBar(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ts_msk: AwareDatetime = Field(
        description="Начало минутного бара в ISO 8601 со смещением часового пояса.",
        examples=["2026-09-03T10:00:00+03:00"],
    )
    close: PositiveFeatureValue = Field(description="Цена закрытия бара")

    @field_validator("ts_msk")
    @classmethod
    def check_minute_boundary(cls, value: datetime) -> datetime:
        if value.second or value.microsecond:
            raise ValueError("Временная метка должна совпадать с началом минуты")
        return value


class MoexCandle(MinuteBar):
    volume: NonnegativeFeatureValue = Field(
        description="Объём. Для дневной истории используются свечи с объёмом больше нуля."
    )


class TradingPeriod(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: AwareDatetime = Field(description="Начало интервала по торговому календарю")
    end: AwareDatetime = Field(description="Конец интервала, исключая саму границу")
    session: str = Field(min_length=1, examples=["main"])
    phase: str = Field(min_length=1, examples=["continuous"])
    day_type: str = Field(min_length=1, examples=["regular"])

    @model_validator(mode="after")
    def check_period_order(self) -> Self:
        if self.end <= self.start:
            raise ValueError("Конец интервала должен быть позже начала")
        return self


class RawSeries(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bars: list[MinuteBar] = Field(
        min_length=1, description="Минутные бары MAGN. Прогноз строится для последнего закрытого бара."
    )
    moex_candles: list[MoexCandle] = Field(min_length=1, description="Минутные свечи MOEX для исторических признаков.")
    trading_periods: list[TradingPeriod] = Field(min_length=1, description="Торговые интервалы из календаря MAGN.")


class ForwardRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "oneOf": [
                {"required": ["features"], "properties": {"features": {"type": "object"}, "series": {"type": "null"}}},
                {"required": ["series"], "properties": {"series": {"type": "object"}, "features": {"type": "null"}}},
            ]
        },
    )

    features: dict[str, FeatureValue] | None = Field(
        default=None,
        min_length=1,
        description="Альтернатива series. Одна строка признаков после предобработки из ноутбука. "
        "Ключи — имена столбцов из ridge_clean_request.json.",
    )
    series: RawSeries | None = Field(default=None, description="Сырой ряд и его исторические данные.")

    @model_validator(mode="after")
    def check_input_format(self) -> Self:
        if (self.features is None) == (self.series is None):
            raise ValueError("Передайте только один формат запроса, series или features")
        return self


class ForwardResponse(BaseModel):
    target: ReturnTarget
    prediction: FiniteFloat = Field(description="Прогноз в единицах целевой переменной")


class HistoryQuery(BaseModel):
    target: ReturnTarget | None = Field(default=None, description="Фильтр по цели прогноза")
    limit: int = Field(default=20, ge=1, le=100, description="Максимальное число записей")
    offset: int = Field(default=0, ge=0, le=2**63 - 1, description="Число записей, которые нужно пропустить")


class HistoryItem(ForwardResponse):
    model_config = ConfigDict(from_attributes=True)

    id: PositiveInt
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=64)
    password: SecretStr = Field(min_length=1, max_length=256)


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: PositiveInt = Field(description="Срок действия токена в секундах")


class ErrorResponse(BaseModel):
    detail: str
