"""Подготовка локального файла .env для Docker Compose."""

import os
from getpass import getpass
from pathlib import Path
from secrets import token_urlsafe

from pwdlib import PasswordHash


def main() -> None:
    env_file = Path(__file__).resolve().with_name(".env")
    if env_file.exists():
        print(f"Используется существующий файл {env_file}")
        return

    password = getpass("Create an admin password: ")
    if not 1 <= len(password) <= 256:
        raise SystemExit("Введите пароль длиной от 1 до 256 символов.")

    password_hash = PasswordHash.recommended().hash(password)
    # Одинарные кавычки сохраняют символы $ в хеше Argon2 при чтении Compose.
    content = (
        "GORYNYCH_ADMIN_USERNAME=admin\n"
        f"GORYNYCH_ADMIN_PASSWORD_HASH='{password_hash}'\n"
        f"GORYNYCH_JWT_SECRET={token_urlsafe(32)}\n"
        f"GORYNYCH_POSTGRES_PASSWORD={token_urlsafe(32)}\n"
    )

    descriptor = os.open(env_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    except BaseException:
        env_file.unlink(missing_ok=True)
        raise

    print(f"Создан {env_file}. Логин администратора admin.")


if __name__ == "__main__":
    main()
