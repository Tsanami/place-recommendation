"""
Диагностика v2 — отзывы + галерея с перехватом новых вкладок.
Запуск:
    python src/scraping/debug_selectors.py "https://yandex.ru/maps/org/130288837356/"
"""
import asyncio, sys, re
from pathlib import Path
from playwright.async_api import async_playwright

URL  = sys.argv[1] if len(sys.argv) > 1 else "https://yandex.ru/maps/org/130288837356/"
BASE = re.sub(r"\?.*", "", URL.rstrip("/"))

async def run():
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            headless=False,
            args=["--no-sandbox","--disable-blink-features=AutomationControlled"]
        )
        ctx = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            locale="ru-RU", viewport={"width":1400,"height":900},
        )
        await ctx.add_init_script(
            "Object.defineProperty(navigator,'webdriver',{get:()=>undefined});"
        )

        # ════════════════════════════════════
        # 1. ОТЗЫВЫ
        # ════════════════════════════════════
        page = await ctx.new_page()
        print(f"\n[ОТЗЫВЫ] {BASE}/reviews/")
        await page.goto(f"{BASE}/reviews/", wait_until="networkidle", timeout=40_000)
        await page.wait_for_timeout(3000)
        for _ in range(8):
            await page.evaluate("window.scrollBy(0,700)")
            await page.wait_for_timeout(600)
        await page.wait_for_timeout(2000)

        Path("debug_reviews.html").write_text(await page.content(), encoding="utf-8")
        await page.screenshot(path="debug_reviews.png", full_page=True)
        print("  Сохранено: debug_reviews.html / debug_reviews.png")

        # Структура отзывов
        reviews = await page.locator(".business-reviews-card-view__review").all()
        print(f"\n  Найдено .business-reviews-card-view__review: {len(reviews)}")
        for i, r in enumerate(reviews[:3]):
            html = await r.inner_html()
            # Выведем все классы внутри блока отзыва
            els = await r.locator("*").all()
            classes = []
            for el in els:
                c = await el.get_attribute("class")
                if c: classes.append(c.strip())
            uniq = list(dict.fromkeys(classes))  # сохраняем порядок, убираем дубли
            print(f"\n  --- Отзыв #{i+1} — внутренние классы:")
            for c in uniq[:30]:
                # Текст элемента
                try:
                    el = r.locator(f"[class='{c}']").first
                    txt = (await el.text_content() or "").strip()[:80]
                except:
                    txt = ""
                print(f"    .{c[:70]}  → «{txt}»")

        # ════════════════════════════════════
        # 2. ГАЛЕРЕЯ — перехватываем новые вкладки
        # ════════════════════════════════════
        print(f"\n[ГАЛЕРЕЯ] {BASE}/gallery/")
        captured_imgs = []

        # Вешаем перехват на КОНТЕКСТ (ловит все страницы, включая новые вкладки)
        async def on_response(response):
            ct = response.headers.get("content-type","")
            if "image" in ct:
                captured_imgs.append(response.url)

        ctx.on("response", on_response)

        # Отслеживаем новые вкладки
        new_pages = []
        ctx.on("page", lambda p: new_pages.append(p))

        gal_page = await ctx.new_page()
        try:
            await gal_page.goto(f"{BASE}/gallery/", wait_until="networkidle", timeout=40_000)
        except Exception as e:
            print(f"  networkidle timeout: {e}, продолжаю...")
            try:
                await gal_page.goto(f"{BASE}/gallery/", wait_until="domcontentloaded", timeout=20_000)
            except:
                pass

        await gal_page.wait_for_timeout(4000)

        # Если открылась новая вкладка — работаем с ней
        active = new_pages[-1] if new_pages else gal_page
        print(f"  Активная страница: {active.url}")

        for _ in range(8):
            try:
                await active.evaluate("window.scrollBy(0,700)")
                await active.wait_for_timeout(600)
            except: break

        await active.wait_for_timeout(2000)

        Path("debug_gallery.html").write_text(await active.content(), encoding="utf-8")
        await active.screenshot(path="debug_gallery.png", full_page=True)
        print("  Сохранено: debug_gallery.html / debug_gallery.png")

        # Все img в DOM
        imgs = await active.locator("img").all()
        print(f"\n  img-тегов в DOM: {len(imgs)}")
        for img in imgs[:25]:
            try:
                s   = (await img.get_attribute("src") or
                       await img.get_attribute("data-src") or "(пусто)")
                cls = await img.get_attribute("class") or ""
                print(f"    [{cls[:35]}]  {s[:90]}")
            except: pass

        print(f"\n  Перехвачено image-запросов: {len(captured_imgs)}")
        print("  Первые 25 URL:")
        for u in captured_imgs[:25]:
            print(f"    {u}")

        # Структура DOM галереи — уникальные классы
        all_els = await active.locator("*").all()
        gal_classes = []
        for el in all_els:
            c = await el.get_attribute("class")
            if c and c not in gal_classes:
                gal_classes.append(c)
        print(f"\n  Уникальных классов на странице галереи: {len(gal_classes)}")
        print("  Первые 40:")
        for c in gal_classes[:40]:
            print(f"    .{c[:80]}")

        await browser.close()

asyncio.run(run())