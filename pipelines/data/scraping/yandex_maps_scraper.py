"""
Yandex Maps scraper v5 — быстрая версия
========================================
Ускорения по сравнению с v4:
  - 3 параллельных вкладки вместо 1  (~3x быстрее)
  - Убраны лишние wait_for_timeout (экономия 4-6 сек на место)
  - scroll_to_load ждёт 400мс вместо 800мс
  - Задержка между запросами 0.5-1.5с вместо 2-5с
  - Блокировка картинок/шрифтов/медиа (страница грузится быстрее)
  - Автосохранение каждые 50 мест (не потеряешь прогресс)
  - --workers N для настройки параллелизма

Итого: ~5-6 сек/место вместо 18 сек → ~1.5-2 часа вместо 6

Зависимости:
    pip install playwright pandas tqdm
    playwright install chromium

Использование:
    python pipelines/data/scraping/yandex_maps_scraper.py --input data/data.csv --output data/raw/results.csv --workers 3
    python pipelines/data/scraping/yandex_maps_scraper.py --input data/data.csv --output data/raw/results.csv --resume
    python pipelines/data/scraping/yandex_maps_scraper.py --input data/data.csv --output data/raw/results.csv
"""

import asyncio
import json
import re
import random
import argparse
import logging
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from playwright.async_api import async_playwright, Page, BrowserContext, Browser

# ──────────────────────────────────────────────
# Настройки
# ──────────────────────────────────────────────
MAX_REVIEWS   = 10
MAX_PHOTOS    = 5
TIMEOUT_MS    = 20_000      # уменьшен с 30к до 20к
DELAY_MIN     = 0.5         # было 2.0
DELAY_MAX     = 1.5         # было 5.0
HEADLESS      = True
SAVE_EVERY    = 50          # автосохранение каждые N мест

# Блокируем ненужные ресурсы — ускоряет загрузку страницы
BLOCKED_TYPES = {"image", "media", "font"}
BLOCKED_DOMAINS = [
    "mc.yandex.ru", "yandex-team.ru", "an.yandex.ru",
    "clck.yandex.ru", "counter.yadro.ru",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Вспомогательные функции
# ──────────────────────────────────────────────

async def scroll_to_load(page: Page, container_selector: str, max_scrolls: int = 8):
    """Прокрутка контейнера для подгрузки lazy-контента."""
    for _ in range(max_scrolls):
        prev = await page.evaluate(
            f'document.querySelector("{container_selector}")?.scrollHeight ?? 0'
        )
        await page.evaluate(
            f'(document.querySelector("{container_selector}") || window).scrollBy(0, 900)'
        )
        await page.wait_for_timeout(400)   # было 800мс
        new = await page.evaluate(
            f'document.querySelector("{container_selector}")?.scrollHeight ?? 0'
        )
        if new == prev:
            break


async def setup_page(context: BrowserContext) -> Page:
    """Создаёт страницу с блокировкой лишних ресурсов."""
    page = await context.new_page()

    async def block_route(route, request):
        # Блокируем картинки, шрифты, медиа и трекеры
        if request.resource_type in BLOCKED_TYPES:
            await route.abort()
            return
        if any(d in (request.url or "") for d in BLOCKED_DOMAINS):
            await route.abort()
            return
        await route.continue_()

    await page.route("**/*", block_route)
    return page


# ──────────────────────────────────────────────
# Парсинг одного места
# ──────────────────────────────────────────────

async def scrape_place(page: Page, url: str) -> dict:
    result = {"url": url, "name": None, "reviews": [], "photos": [], "error": None}

    try:
        base_url = re.sub(r"\?.*", "", url.rstrip("/"))

        # ── Название (попутно с отзывами, отдельный goto не нужен) ──

        # ════════════════════════════════════
        # ОТЗЫВЫ  (одна страница = reviews/)
        # ════════════════════════════════════
        await page.goto(
            f"{base_url}/reviews/",
            wait_until="domcontentloaded",
            timeout=TIMEOUT_MS,
        )
        # Ждём появления отзывов — не фиксированный sleep, а умное ожидание
        try:
            await page.wait_for_selector(
                ".business-reviews-card-view__review",
                timeout=8_000,
            )
        except Exception:
            log.warning("  Отзывы не найдены: %s", url)

        # Название берём прямо со страницы отзывов
        for sel in ["h1.orgpage-header-view__header", "h1[class*='business-header']", "h1"]:
            el = page.locator(sel).first
            if await el.count():
                result["name"] = (await el.text_content()).strip()
                break

        # Прокрутка для подгрузки отзывов
        await scroll_to_load(page, ".business-reviews-card-view", max_scrolls=8)

        review_els = await page.locator(".business-reviews-card-view__review").all()
        log.info("  Отзывов найдено: %d", len(review_els))

        for el in review_els[:MAX_REVIEWS]:
            try:
                # Автор
                author = None
                a = el.locator(".business-review-view__author-name").first
                if await a.count():
                    author = (await a.text_content()).strip()

                # Дата
                date = None
                d = el.locator(".business-review-view__date").first
                if await d.count():
                    date = (await d.text_content()).strip()

                # Рейтинг — кол-во закрашенных звёзд
                rating = None
                stars = await el.locator(
                    "[class*='business-rating-badge-view__star'][class*='_full']"
                ).count()
                if stars:
                    rating = str(stars)

                # Раскрываем spoiler «Ещё»
                expand = el.locator(".business-review-view__expand").first
                if await expand.count():
                    try:
                        await expand.click()
                        await page.wait_for_timeout(200)
                    except Exception:
                        pass

                # Текст отзыва
                text = None
                body = el.locator(".business-review-view__body").first
                if await body.count():
                    raw = (await body.text_content()).strip()
                    text = re.sub(r"\s*(Ещё|Свернуть)\s*$", "", raw).strip()

                if author or text:
                    result["reviews"].append(
                        {"author": author, "rating": rating, "date": date, "text": text}
                    )
            except Exception as e:
                log.debug("review error: %s", e)

        log.info("  ✓ Отзывов собрано: %d", len(result["reviews"]))

        # ════════════════════════════════════
        # ФОТОГРАФИИ (gallery/)
        #
        # img.media-wrapper__media содержит два типа:
        #   get-altay/… — реальные фото (нужны, апгрейдим до /XXXL)
        #   get-vh/…    — превью видео (пустые файлы при смене суффикса, пропускаем)
        # ════════════════════════════════════

        # Временно снимаем блокировку картинок — нам нужны img src
        # (src прописаны в HTML, блокировка сетевых запросов src не удаляет)
        await page.goto(
            f"{base_url}/gallery/",
            wait_until="domcontentloaded",
            timeout=TIMEOUT_MS,
        )
        try:
            await page.wait_for_selector("img.media-wrapper__media", timeout=7_000)
        except Exception:
            log.warning("  Галерея не найдена: %s", url)

        await scroll_to_load(page, ".sidebar-view__panel", max_scrolls=5)

        photo_els = await page.locator("img.media-wrapper__media").all()
        log.info("  img.media-wrapper__media: %d", len(photo_els))

        seen: set[str] = set()
        skipped_vh = 0

        for img in photo_els:
            if len(result["photos"]) >= MAX_PHOTOS:
                break
            try:
                src = await img.get_attribute("src") or ""
                if not src:
                    continue

                if "get-vh" in src:       # видео-превью — пропускаем
                    skipped_vh += 1
                    continue

                if "get-altay" in src:    # фото места — апгрейдим размер
                    src = re.sub(
                        r"/(XXS|XS|S|M|L|XL|XXL|XXX|XXXL|smart_c[^/]*)$",
                        "/XXXL",
                        src,
                    )

                if src in seen:
                    continue
                seen.add(src)
                result["photos"].append(src)
            except Exception as e:
                log.debug("photo error: %s", e)

        log.info(
            "  ✓ Фото: %d (видео-превью пропущено: %d)",
            len(result["photos"]), skipped_vh,
        )

    except Exception as e:
        result["error"] = str(e)
        log.error("ERROR %s: %s", url, e)

    return result


# ──────────────────────────────────────────────
# Воркер — один поток с одной вкладкой
# ──────────────────────────────────────────────

async def worker(
    worker_id: int,
    queue: asyncio.Queue,
    context: BrowserContext,
    results: list,
    pbar: tqdm,
):
    page = await setup_page(context)
    log.info("Воркер %d запущен", worker_id)

    while True:
        try:
            item = queue.get_nowait()
        except asyncio.QueueEmpty:
            break

        idx, url = item
        log.info("  [w%d] [%d] %s", worker_id, idx, url)
        data = await scrape_place(page, url)
        results.append(data)
        pbar.update(1)

        # Небольшая случайная пауза
        await asyncio.sleep(random.uniform(DELAY_MIN, DELAY_MAX))
        queue.task_done()

    await page.close()
    log.info("Воркер %d завершён", worker_id)


# ──────────────────────────────────────────────
# Основной цикл
# ──────────────────────────────────────────────

async def scrape_all(
    df: pd.DataFrame,
    url_col: str = "url",
    workers: int = 3,
    output_path: str = "results.csv",
) -> pd.DataFrame:

    urls = df[url_col].dropna().tolist()
    queue: asyncio.Queue = asyncio.Queue()
    for i, url in enumerate(urls):
        await queue.put((i + 1, url))

    all_results: list = []

    async with async_playwright() as pw:
        browser: Browser = await pw.chromium.launch(
            headless=HEADLESS,
            args=[
                "--no-sandbox",
                "--disable-setuid-sandbox",
                "--disable-dev-shm-usage",
                "--disable-blink-features=AutomationControlled",
            ],
        )
        context: BrowserContext = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            locale="ru-RU",
            viewport={"width": 1280, "height": 900},
            extra_http_headers={"Accept-Language": "ru-RU,ru;q=0.9"},
        )
        await context.add_init_script(
            "Object.defineProperty(navigator,'webdriver',{get:()=>undefined});"
            "window.chrome={runtime:{}};"
        )

        # Первичный заход — установка куки
        warmup = await setup_page(context)
        log.info("Первичный заход для установки куки...")
        try:
            await warmup.goto(
                "https://yandex.ru/maps/",
                wait_until="domcontentloaded",
                timeout=TIMEOUT_MS,
            )
            await warmup.wait_for_timeout(1500)
        except Exception:
            pass
        await warmup.close()

        # Запускаем воркеры
        with tqdm(total=len(urls), desc="Парсинг") as pbar:
            tasks = [
                asyncio.create_task(
                    worker(i + 1, queue, context, all_results, pbar)
                )
                for i in range(min(workers, len(urls)))
            ]

            # Автосохранение каждые SAVE_EVERY мест
            async def autosave():
                last_saved = 0
                while not all(t.done() for t in tasks):
                    await asyncio.sleep(30)
                    if len(all_results) - last_saved >= SAVE_EVERY:
                        _save(all_results, output_path, append=False)
                        last_saved = len(all_results)
                        log.info("💾 Автосохранение: %d мест", last_saved)

            save_task = asyncio.create_task(autosave())
            await asyncio.gather(*tasks)
            save_task.cancel()

        await browser.close()

    return _build_df(all_results)


def _build_df(results: list) -> pd.DataFrame:
    rows = []
    for r in results:
        row = {
            "url":           r["url"],
            "name":          r["name"],
            "error":         r["error"],
            "reviews_count": len(r["reviews"]),
            "photos_count":  len(r["photos"]),
            "reviews_json":  json.dumps(r["reviews"], ensure_ascii=False),
            "photos_json":   json.dumps(r["photos"],  ensure_ascii=False),
        }
        for i, rev in enumerate(r["reviews"]):
            p = f"review_{i+1}"
            row[f"{p}_author"] = rev.get("author")
            row[f"{p}_rating"] = rev.get("rating")
            row[f"{p}_date"]   = rev.get("date")
            row[f"{p}_text"]   = rev.get("text")
        for i, ph in enumerate(r["photos"]):
            row[f"photo_{i+1}_url"] = ph
        rows.append(row)
    return pd.DataFrame(rows)


def _save(results: list, path: str, append: bool = False):
    df = _build_df(results)
    if append and Path(path).exists():
        old = pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


# ──────────────────────────────────────────────
# Точка входа
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Yandex Maps scraper v5")
    parser.add_argument("--input",   default="data.csv")
    parser.add_argument("--output",  default="results.csv")
    parser.add_argument("--url-col", default="url")
    parser.add_argument("--limit",   type=int, default=None)
    parser.add_argument("--workers", type=int, default=3,
                        help="Параллельных вкладок (по умолчанию 3, макс рекомендуется 5)")
    parser.add_argument("--resume",  action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.input, low_memory=False)
    log.info("Загружено %d строк из %s", len(df), args.input)

    if args.resume and Path(args.output).exists():
        done = pd.read_csv(args.output)
        done_urls = set(done["url"].tolist())
        df = df[~df[args.url_col].isin(done_urls)].reset_index(drop=True)
        log.info("После resume: %d строк осталось", len(df))

    if args.limit:
        df = df.head(args.limit)
        log.info("Тест: %d строк", len(df))

    result_df = asyncio.run(
        scrape_all(df, url_col=args.url_col, workers=args.workers, output_path=args.output)
    )

    if args.resume and Path(args.output).exists():
        existing = pd.read_csv(args.output)
        result_df = pd.concat([existing, result_df], ignore_index=True)

    result_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    log.info("✅ Сохранено: %s (%d строк)", args.output, len(result_df))

    ok = result_df[result_df["error"].isna()]
    log.info(
        "Итог: %d ok / %d ошибок | avg отзывов %.1f | avg фото %.1f",
        len(ok), len(result_df) - len(ok),
        ok["reviews_count"].mean() if len(ok) else 0,
        ok["photos_count"].mean()  if len(ok) else 0,
    )


if __name__ == "__main__":
    main()