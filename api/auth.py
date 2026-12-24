from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from os import getenv
from secrets import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pwdlib import PasswordHash
from pwdlib.exceptions import HashVerificationError, UnknownHashError

from schemas import LoginRequest, TokenResponse

JWT_ALGORITHM = "HS256"
JWT_ISSUER = "gorynych"
JWT_AUDIENCE = "gorynych-api"
TOKEN_LIFETIME_SECONDS = 30 * 60

password_hasher = PasswordHash.recommended()
bearer_scheme = HTTPBearer(
    scheme_name="JWT",
    bearerFormat="JWT",
    description="Получите access_token через POST /token и вставьте его в поле Value.",
    auto_error=False,
)


@dataclass(frozen=True)
class AuthSettings:
    username: str
    password_hash: str = field(repr=False)
    signing_key: str = field(repr=False)


def get_auth_settings() -> AuthSettings:
    username = getenv("ADMIN_USERNAME")
    password_hash = getenv("ADMIN_PASSWORD_HASH")
    signing_key = getenv("JWT_SECRET")
    if not username or not password_hash or not signing_key:
        raise HTTPException(
            status_code=503,
            detail="Задайте ADMIN_USERNAME, ADMIN_PASSWORD_HASH и JWT_SECRET.",
        )
    if len(signing_key.encode("utf-8")) < 32:
        raise HTTPException(status_code=503, detail="JWT_SECRET должен содержать минимум 32 байта.")
    return AuthSettings(username=username, password_hash=password_hash, signing_key=signing_key)


def unauthorized(detail: str) -> HTTPException:
    return HTTPException(status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"})


def issue_token(payload: LoginRequest) -> TokenResponse:
    settings = get_auth_settings()
    correct_username = compare_digest(payload.username.encode(), settings.username.encode())
    try:
        correct_password = password_hasher.verify(
            payload.password.get_secret_value(), settings.password_hash
        )
    except (HashVerificationError, UnknownHashError) as error:
        raise HTTPException(status_code=503, detail="Проверьте формат ADMIN_PASSWORD_HASH.") from error
    if not (correct_username and correct_password):
        raise unauthorized("Неверный логин или пароль.")

    now = datetime.now(UTC)
    token = jwt.encode(
        {
            "sub": settings.username,
            "iat": now,
            "exp": now + timedelta(seconds=TOKEN_LIFETIME_SECONDS),
            "iss": JWT_ISSUER,
            "aud": JWT_AUDIENCE,
        },
        settings.signing_key,
        algorithm=JWT_ALGORITHM,
    )
    return TokenResponse(access_token=token, expires_in=TOKEN_LIFETIME_SECONDS)


def require_admin(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> None:
    if credentials is None:
        raise unauthorized("Укажите Bearer-токен.")

    settings = get_auth_settings()
    try:
        claims = jwt.decode(
            credentials.credentials,
            settings.signing_key,
            algorithms=[JWT_ALGORITHM],
            issuer=JWT_ISSUER,
            audience=JWT_AUDIENCE,
            options={"require": ["sub", "iat", "exp", "iss", "aud"]},
        )
    except jwt.InvalidTokenError as error:
        raise unauthorized("Токен недействителен или истёк.") from error

    if claims["sub"] != settings.username:
        raise HTTPException(status_code=403, detail="Удаление доступно администратору.")
