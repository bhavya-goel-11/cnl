import asyncio, http.server, threading, functools
from playwright.async_api import async_playwright
H = functools.partial(http.server.SimpleHTTPRequestHandler, directory="/home/claude/cnl/site")
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8766), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg = await b.new_page(viewport={"width": 1600, "height": 940}, device_scale_factor=1.5)
        await pg.goto("http://127.0.0.1:8766/index.html#rep"); await pg.wait_for_timeout(900)
        await pg.select_option("#rep", "R17"); await pg.wait_for_timeout(300)
        await pg.click(".q >> nth=0"); await pg.wait_for_timeout(300)
        await pg.screenshot(path="out/deck_rep.png")
        await pg.goto("http://127.0.0.1:8766/index.html#head"); await pg.wait_for_timeout(900)
        await pg.screenshot(path="out/deck_head.png")
        await b.close()
asyncio.run(main()); srv.shutdown()
