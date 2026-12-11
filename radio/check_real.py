"""Drives the real EEG band in headless Firefox and at phone width. Run: .venv/bin/python radio/check_real.py"""
import glob, os, sys, threading, time
sys.path.insert(0, os.path.dirname(__file__))
import server
from playwright.sync_api import sync_playwright

PORT = 4913
srv = server.serve(PORT); threading.Thread(target=srv.serve_forever, daemon=True).start()
URL, OUT, errors = f"http://127.0.0.1:{PORT}/", os.path.join(os.path.dirname(__file__), "shots"), []
idle = lambda pg: pg.wait_for_function("document.getElementById('send').textContent === 'Send'", timeout=180_000)
settle = lambda pg: (time.sleep(0.25), pg.wait_for_function("document.getElementById('sub').textContent.includes('reads')"))

with sync_playwright() as p:
    b = p.firefox.launch(); pg = b.new_page(viewport={"width": 1280, "height": 900})
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None); pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(URL); pg.wait_for_selector(".preset"); settle(pg)
    pg.click("#band-real"); settle(pg)
    print("presets:", [e.inner_text().split("\n")[0] for e in pg.query_selector_all(".preset .full")])
    # every person x every recording: what does the model read on the first window?
    for kind in ("rest", "arithmetic", "shuffled"):
        pg.click(f"[data-kind={kind}]"); row = []
        for i in range(10):
            pg.click(f".preset >> nth={i}"); settle(pg); row.append(pg.evaluate("reads + ' ' + info.same + '/' + info.of"))
        print(kind, row)
    pg.click(".preset >> nth=4"); pg.click("[data-kind=arithmetic]"); settle(pg)
    print("title:", pg.inner_text("#title")); print("sub:", pg.inner_text("#sub"))
    pg.click("#next"); settle(pg); print("after next:", pg.inner_text("#sub")[:14])
    pg.focus("#band"); pg.keyboard.press("ArrowRight"); settle(pg); print("after ArrowRight:", pg.inner_text("#title")); pg.keyboard.press("ArrowLeft"); settle(pg)
    pg.click(".starters .btn >> nth=1"); idle(pg)
    for kind in ("rest", "shuffled"):
        pg.click(f"[data-kind={kind}]"); settle(pg); pg.click(".again"); idle(pg)
    for r in pg.query_selector_all(".reply"):
        print("\n---", r.query_selector(".caption").inner_text(), "|", r.query_selector("summary").inner_text()); print(r.query_selector(".answer").inner_text()[:330])
    pg.screenshot(path=f"{OUT}/8-real-desktop.png", full_page=True)
    pg.click("#band-named"); settle(pg); print("\nback on named band:", pg.inner_text("#title"), "| presets", len(pg.query_selector_all(".preset")), "| real row hidden:", pg.is_hidden("#real-row"))
    b.close()
    exe = sorted(glob.glob(os.path.expanduser("~/Library/Caches/ms-playwright/chromium_headless_shell-*/*/*shell*")))[-1]
    b = p.chromium.launch(executable_path=exe)
    pg = b.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, has_touch=True, is_mobile=True).new_page()
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(URL); pg.wait_for_selector(".preset"); settle(pg); pg.tap("#band-real"); settle(pg); pg.tap("[data-kind=shuffled]"); settle(pg)
    pg.screenshot(path=f"{OUT}/9-real-phone.png")
    print("phone: page wider than screen:", pg.evaluate("document.documentElement.scrollWidth > innerWidth"))
    b.close()
print("console errors:", errors); srv.shutdown()
