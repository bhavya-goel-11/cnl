import asyncio, http.server, threading, functools
from playwright.async_api import async_playwright
H = functools.partial(http.server.SimpleHTTPRequestHandler, directory="/home/claude/cnl/site")
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8767), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
B = "http://127.0.0.1:8767/index.html"
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg = await b.new_page(viewport={"width": 1600, "height": 940}, device_scale_factor=1.5)
        await pg.goto(B + "#rep"); await pg.wait_for_timeout(1200)
        await pg.select_option("#rep", "R17"); await pg.wait_for_timeout(400)
        await pg.click(".q:has-text('Creator Studio Kit') >> nth=0"); await pg.wait_for_timeout(500)
        await pg.screenshot(path="out/deck_rep.png")
        await pg.evaluate("window.scrollBy(0, 330)"); await pg.wait_for_timeout(300)
        await pg.screenshot(path="out/deck_proposal.png")
        await pg.goto(B + "#head"); await pg.wait_for_timeout(1200)
        await pg.screenshot(path="out/deck_head.png")
        await pg.goto(B + "#rep"); await pg.wait_for_timeout(1200)
        await pg.click("#sigbtn"); await pg.wait_for_timeout(500)
        for _ in range(3):
            if await pg.locator("#signext").is_visible():
                await pg.click("#signext"); await pg.wait_for_timeout(500)
        el = pg.locator("#sigpanel"); await el.scroll_into_view_if_needed()
        bb = await el.bounding_box()
        await pg.screenshot(path="out/deck_signal.png", clip=dict(x=0, y=max(0, bb["y"] - 10), width=1600, height=bb["height"] + 34))
        await b.close()
asyncio.run(main()); srv.shutdown()
