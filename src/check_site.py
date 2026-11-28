import asyncio, sys
from playwright.async_api import async_playwright
import http.server, threading, functools
H = functools.partial(http.server.SimpleHTTPRequestHandler, directory="/home/claude/cnl/site")
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8765), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        errs = []
        for w, h, tag in [(1366, 900, "desk"), (720, 900, "mid"), (390, 844, "phone")]:
            pg = await b.new_page(viewport={"width": w, "height": h})
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
            for view in ["rep", "head", "how"]:
                await pg.goto(f"http://127.0.0.1:8765/index.html#{view}")
                await pg.wait_for_timeout(900)
                sw = await pg.evaluate("document.documentElement.scrollWidth")
                await pg.screenshot(path=f"/home/claude/cnl/out/shot_{tag}_{view}.png", full_page=(view != "rep"))
                print(tag, view, "scrollWidth", sw, "viewport", w)
            if tag == "desk":
                await pg.goto("http://127.0.0.1:8765/index.html#rep"); await pg.wait_for_timeout(600)
                print("queue items:", await pg.locator(".q").count())
                print("sheet title:", await pg.locator(".sheet h2").first.inner_text())
                # click through actions on the first New item
                await pg.evaluate("localStorage.clear()")
                for _ in range(5): await pg.click("#adv")
                print("today after 5 advances:", await pg.inner_text("#today"))
        print("ERRORS:", errs)
        await b.close()
asyncio.run(main())
srv.shutdown()
