"""Drives the radio in headless Firefox (Gecko, same engine as Zen) and Chromium at phone
width, with the server started in-process. Run: .venv/bin/python radio/check.py"""
import glob, os, sys, threading, time
sys.path.insert(0, os.path.dirname(__file__))
import server
from playwright.sync_api import sync_playwright

PORT = 4913
srv = server.serve(PORT); threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{PORT}/"
OUT = os.path.join(os.path.dirname(__file__), "shots")
errors = []

def wait_idle(page, timeout=180_000):
    page.wait_for_function("document.getElementById('send').textContent === 'Send'", timeout=timeout)

with sync_playwright() as p:
    b = p.firefox.launch()
    pg = b.new_page(viewport={"width": 1280, "height": 860})
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(URL); pg.wait_for_selector(".preset"); pg.wait_for_function("document.getElementById('sub').textContent.includes('reads')")
    pg.screenshot(path=f"{OUT}/1-desktop-empty.png")
    print("start:", pg.inner_text("#title"), "|", pg.inner_text("#sub"))

    # sweep the whole dial: what does the model read at every step?
    seen = []
    for k in range(0, 801, 10):
        v = k / 100
        pg.evaluate("v => setPos(v)", v); 
        pg.wait_for_function("v => Math.abs(pos - v) < 1e-9 && readSeq > 0", arg=v)
        time.sleep(0.03)
        r = pg.evaluate("fetch('/api/read',{method:'POST',body:JSON.stringify({position:pos})}).then(r=>r.json()).then(j=>j.reads)")
        if not seen or seen[-1][1] != r: seen.append((v, r))
    print("dial sweep, where the reading changes:", seen)

    # keyboard and drag
    pg.evaluate("setPos(0)"); pg.focus("#band"); pg.keyboard.press("PageUp"); pg.keyboard.press("ArrowRight")
    print("after PageUp + ArrowRight pos =", pg.evaluate("pos"))
    box = pg.locator("#band").bounding_box()
    pg.mouse.move(box["x"] + 30, box["y"] + 30); pg.mouse.down(); pg.mouse.move(box["x"] + box["width"] * 0.82, box["y"] + 30, steps=8); pg.mouse.up()
    time.sleep(0.3)
    print("after drag:", pg.evaluate("pos"), "|", pg.inner_text("#title"), "|", pg.inner_text("#sub"))
    pg.screenshot(path=f"{OUT}/2-desktop-between.png")

    # chat: same question at two states and with state off
    pg.click(".preset >> nth=7"); time.sleep(0.3)
    pg.click(".starters .btn >> nth=1"); time.sleep(1.0)
    pg.screenshot(path=f"{OUT}/3-desktop-thinking.png")
    wait_idle(pg)
    pg.click(".preset >> nth=0"); time.sleep(0.3); pg.click(".again"); wait_idle(pg)
    pg.uncheck("#signal"); print("instructions disabled when state off:", pg.is_disabled("#instructions"), "|", pg.inner_text("#instr-help"))
    pg.click(".again"); wait_idle(pg); pg.check("#signal")
    for i, r in enumerate(pg.query_selector_all(".reply")):
        print(f"\n--- reply {i}: {r.query_selector('.caption').inner_text()} | {r.query_selector('summary').inner_text()}")
        print(r.query_selector(".answer").inner_text()[:420])
    pg.screenshot(path=f"{OUT}/4-desktop-three-replies.png", full_page=True)
    pg.evaluate("window.scrollTo(0,0)"); pg.click("details.think summary >> nth=0"); pg.screenshot(path=f"{OUT}/5-desktop-reasoning-open.png")

    # follow-up turn, then stop mid-reply
    pg.fill("#input", "Thanks. Can you say that in one sentence?"); pg.keyboard.press("Enter"); wait_idle(pg)
    print("\nfollow-up:", pg.query_selector_all(".reply")[-1].query_selector(".answer").inner_text()[:300])
    pg.fill("#input", "Write a long story about a lighthouse."); pg.keyboard.press("Enter"); time.sleep(2.5); pg.click("#send"); wait_idle(pg, 20_000)
    print("after stop:", pg.query_selector_all(".reply")[-1].query_selector(".note").inner_text())
    pg.fill("#input", "Hello again."); pg.keyboard.press("Enter"); wait_idle(pg)
    print("works after stop:", bool(pg.query_selector_all(".reply")[-1].query_selector(".answer").inner_text()))
    b.close()

    exe = sorted(glob.glob(os.path.expanduser("~/Library/Caches/ms-playwright/chromium_headless_shell-*/*/*shell*")))[-1]
    b = p.chromium.launch(executable_path=exe)
    ctx = b.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, has_touch=True, is_mobile=True)
    pg = ctx.new_page(); pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(URL); pg.wait_for_selector(".preset"); pg.wait_for_function("document.getElementById('sub').textContent.includes('reads')")
    pg.evaluate("setPos(6.4)"); time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/6-phone-empty.png", full_page=True)
    print("\nphone: page wider than screen:", pg.evaluate("document.documentElement.scrollWidth > innerWidth"),
          "| smallest preset height:", pg.evaluate("Math.min(...[...document.querySelectorAll('.preset')].map(e=>e.getBoundingClientRect().height))"))
    pg.tap(".starters .btn >> nth=2"); wait_idle(pg)
    pg.screenshot(path=f"{OUT}/7-phone-reply.png", full_page=True)
    b.close()
print("\nconsole errors:", errors)
srv.shutdown()
