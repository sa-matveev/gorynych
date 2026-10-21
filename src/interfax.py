from pathlib import Path
from urllib.parse import urljoin, urlparse

from playwright.sync_api import sync_playwright

from bs4 import BeautifulSoup

from src.config import load_companies, get_source


def get_page_html(page_url: str) -> tuple[str, str]:
    """
    Открыть страницу в Brave и получить её HTML.

    Args:
        page_url: Адрес страницы источника.

    Returns:
        Кортеж: HTML страницы и её итоговый адрес.
    """
    # Путь Executable Path из brave://version.
    brave_path = Path(r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe")

    # Проверяем, что файл браузера существует.
    if not brave_path.is_file():
        raise FileNotFoundError(f"Brave не найден по указанному пути: {brave_path}")

    with sync_playwright() as playwright:
        # Запускаем установленный Brave в видимом окне.
        browser = playwright.chromium.launch(
            executable_path=str(brave_path),
            headless=False,
        )

        try:
            page = browser.new_page()

            # Открываем страницу, адрес которой пришёл из конфига.
            page.goto(
                page_url,
                wait_until="domcontentloaded",
                timeout=60000,
            )

            # При необходимости пользователь проходит CAPTCHA вручную.
            input(
                "Дождитесь таблицы отчётности в открывшемся Brave. "
                "Если нужна проверка — пройдите её вручную. "
                "Затем вернитесь сюда и нажмите Enter..."
            )

            # Ждём завершения загрузки структуры страницы.
            page.wait_for_load_state(
                "domcontentloaded",
                timeout=60000,
            )

            # Ждём появления хотя бы одной ссылки на документ.
            # Это признак, что открылась нужная страница с отчётностью.
            page.locator(
                'a[href*="FileLoad.ashx" i]'
            ).first.wait_for(
                state="attached",
                timeout=60000,
            )

            # Читаем HTML после появления ссылок на документы.
            html = page.content()
            final_url = page.url

            return html, final_url

        finally:
            # Закрываем отдельное окно браузера после чтения страницы.
            browser.close()


def get_documents(page_url: str) -> list[dict[str, str]]:
    """
    Получает страницу и возвращает найденные ссылки на документы.

    Args:
        page_url: ссылка на страницу отчётности
    
    Returns:
        Список словарей с ключами:
        description — описание документа;
        url — полная ссылка на скачивание.        
    
    """
    # Получаем страницу через Brave.
    html, final_url = get_page_html(page_url)

    print("Адрес полученной страницы:", final_url)

    # Разбираем HTML страницы.
    soup = BeautifulSoup(html, "html.parser")


    # Показываем заголовок: он поможет заметить страницу ошибки
    # или проверки доступа вместо списка отчётности.
    title = soup.title.get_text(strip=True) if soup.title else "Без заголовка"
    print("Заголовок страницы:", title)

    documents: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    # Ищем все HTML-ссылки, у которых есть атрибут href.
    for link in soup.find_all("a", href=True):
        href = link["href"]

        href = link.get("href")

        if not isinstance(href, str):
            continue

        # Превращаем относительный адрес в полный.
        download_url = urljoin(final_url, href)

        # На Интерфаксе ссылки скачивания ведут на FileLoad.ashx.
        if not urlparse(download_url).path.lower().endswith("/fileload.ashx"):
            continue

        # Одну и ту же ссылку учитываем только один раз.
        if download_url in seen_urls:
            continue

        seen_urls.add(download_url)

        # Берём текст строки таблицы, в которой находится ссылка.
        # Обычно там указаны тип отчёта, период и даты.
        row = link.find_parent("tr")

        if row is not None:
            description = row.get_text(" ", strip=True)
        else:
            description = link.get_text(" ", strip=True)

        documents.append({
            "description": description,
            "url": download_url,
        })

    # Пустой список ещё не означает отсутствие отчётов:
    # сервер мог вернуть другую страницу или изменить разметку.
    if not documents:
        raise ValueError(
            "Ссылки на документы не найдены." 
            "Нужно проверить полученную страницу и её HTML."
        )

    return documents


if __name__ == "__main__":
    # Находим конфиг относительно расположения Gorynych/src/interfax.py.
    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "config" / "companies.yaml"

    # Загружаем настройки всех компаний.
    companies = load_companies(config_path)

    # Перебираем компании:
    # company_code — код компании;
    # company_settings — словарь её настроек.
    for company_code, company_settings in companies.items():

        # Получаем источники компании.
        # Если раздел отсутствует, используем пустой словарь.
        sources = company_settings.get("sources", {})

        # Перебираем источники текущей компании.
        for source_name, source_settings in sources.items():

            # Отключённые источники пропускаем.
            if not source_settings.get("enabled", False):
                continue

            # Этот модуль работает только с источниками Интерфакса.
            if source_settings.get("downloader") != "interfax":
                continue

            # Получаем настройки источника и проверяем ссылку
            # с помощью нашей функции из config.py.
            source = get_source(companies, company_code, source_name)

            print(f"\nКомпания: {company_code}")
            print(f"Источник: {source_name}")

            # Получаем список документов для текущего источника.
            documents = get_documents(source["url"])

            print(f"Найдено документов: {len(documents)}")

            # Показываем первые пять документов.
            print(f"Первые пять документов (пример):\n")

            for number, document in enumerate(documents[:5], start=1):
                print(f"\nДокумент {number}")
                print("Описание:", document["description"])
                print("Ссылка:", document["url"])
                