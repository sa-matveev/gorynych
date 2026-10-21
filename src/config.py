from pathlib import Path
from typing import Any, cast

import yaml


def load_companies(config_path: str | Path) -> dict[str, Any]:
    
    """
    Прочитать настройки компаний из YAML-файла.

    Args:
        config_path: путь к файлу конфигурации.

    Returns:
        companies: словарь, где ключ — код компании, а значение — словарь её настроек.
    
    """

    # Превращаем переданный путь в объект для работы с файлами.
    config_path = Path(config_path)

    # Открываем файл для чтения.
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # Проверяем, что прочитан словарь с разделом companies.
    if not isinstance(config, dict) or "companies" not in config:
        raise ValueError("В конфигурации отсутствует верхний раздел companies.")

    # Получаем раздел companies, пока не предполагая его тип.
    raw_companies = cast(object, config["companies"])

    # Проверяем, что он действительно является словарём.
    if not isinstance(raw_companies, dict):
        raise ValueError("Раздел companies должен быть словарём.")

    # Уточняем тип после проверки.
    companies = cast(dict[str, Any], raw_companies)

    return companies


def get_source(companies: dict[str, Any], company_code: str, source_name: str) -> dict[str, Any]:
    """
    Получить настройки источника для выбранной компании.

    Args:
        companies: cловарь компаний, полученный из load_companies()
        company_code: rод нужной компании, например "MMK"
        source_name: yазвание нужного источника, например "official_ifrs"
    
    Returns:
        source: cловарь настроек выбранного источника для указанной компании.
    
    """
    # находит настройки источника
    source = companies[company_code]["sources"][source_name]

    # проверяет доступность источника
    if not source.get("enabled", False):
        raise ValueError(f"Источник {source_name} для {company_code} отключён.")

    # получаем ссылку на источник
    url = source.get("url")

    # базовая проверка корректного формата url
    if not isinstance(url, str) or not url.startswith("https://"):
        raise ValueError(f"Для {company_code}/{source_name} нужна HTTPS-ссылка.")

    return source
