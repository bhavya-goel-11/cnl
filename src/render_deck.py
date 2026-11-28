import asyncio, json, re, shutil, os
from playwright.async_api import async_playwright
D="/home/claude/cnl/deck/project"; OUT="/home/claude/cnl/out/slides"; os.makedirs(OUT, exist_ok=True)
deck=json.load(open(f"{D}/deck.json")); css=open(f"{D}/deck.css").read()
shutil.copy("/home/claude/cnl/out/deck_rep.png", OUT+"/rep.png"); shutil.copy("/home/claude/cnl/out/deck_head.png", OUT+"/head.png")
links="".join(f'<link rel="stylesheet" href="{f["href"]}">' for f in deck["faces"].values())
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg=await b.new_page(viewport={"width":1920,"height":1080})
        for i,sid in enumerate(deck["order"],1):

            s=open(f"{D}/slides/{sid}.html").read()
            for bid, fn in {"ada249ff04a9030a4e41cea0d1789d3f": "/home/claude/cnl/out/deck_rep.png", "9fb8e993a612047a5b731397b8227e51": "/home/claude/cnl/out/deck_head.png",
                            "f2e596077d9eea6e38d5b0215d9ccdfd": "/home/claude/cnl/out/deck_signal.png", "cd5dd18355121e7a0f9f75e072edea22": "/home/claude/cnl/out/deck_proposal.png"}.items():
                s = s.replace("/_blob/" + bid, "file://" + fn)
            s=re.sub(r"<aside>.*?</aside>","",s,flags=re.S)
            s=re.sub(r"<x-shape[^>]*style=\"([^\"]*)\"[^>]*></x-shape>",r'<div style="\1;clip-path:polygon(0 30%,60% 30%,60% 0,100% 50%,60% 100%,60% 70%,0 70%)"></div>',s)
            html=f"""<!DOCTYPE html><html><head><meta charset="utf-8">{links}<style>html,body{{margin:0}}{css}
section{{width:1920px;height:1080px;box-sizing:border-box;overflow:hidden;counter-reset:none}}*{{animation:none!important}}</style></head><body>{s}</body></html>"""
            open(f"{OUT}/s.html","w").write(html)
            await pg.goto(f"file://{OUT}/s.html"); await pg.wait_for_timeout(700)
            # overflow check: any element bottom > 952 (except foot) or right > 1792
            bad=await pg.evaluate("""()=>{const r=[];document.querySelectorAll('section *').forEach(e=>{if(e.closest('.foot'))return;const b=e.getBoundingClientRect();if(b.width&&(b.bottom>952.5||b.right>1792.5))r.push(e.tagName+'.'+e.className+' '+Math.round(b.bottom)+'/'+Math.round(b.right)+' '+(e.textContent||'').slice(0,40))});
              const sec=document.querySelector('section');return {bad:r.slice(0,6),scrollH:sec.scrollHeight}}""")
            await pg.screenshot(path=f"{OUT}/{i:02d}_{sid}.png")
            print(i,sid,bad)
        await b.close()
asyncio.run(main())
