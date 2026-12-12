"""End-to-end test of the assistant in a real (headless) Chromium.

Serves the built app plus the repo's model files, then:
  1. drops a wrong file type          -> expects a notice
  2. drops the search model alone     -> expects "not a chat model" notice
  3. drops all three files at once    -> expects ready, Qwen as chat model,
                                         search check >= 0.98
  4. asks questions                   -> expects answers with sources, and
                                         "couldn't find" for an unrelated one
  5. reloads the page                 -> expects ready from browser storage

Setup (once):
  pip install playwright && python -m playwright install chromium
Run (from the repo root, after `npm run build` in assistant-ui/):
  python tests/e2e/run_e2e.py                    # localhost (secure origin)
  python tests/e2e/run_e2e.py --host 192.168.1.20  # your LAN IP: plain-HTTP, like a projector
  python tests/e2e/run_e2e.py --question "How do I add a time server?"   # also ask your own
Exit code 0 = all checks passed. Answers are printed so you can compare them
with the manual; the script checks that an answer has sources, not that it is
correct.
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import http.server
import sys
import threading
import time
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[2]
TEST_FILES = {
    "Qwen3-0.6B-Q4_0.gguf": ROOT / "models" / "Qwen3-0.6B-Q4_0.gguf",
    "bge-small-en-v1.5-q8_0.gguf": ROOT / "models" / "bge-small-en-v1.5-q8_0.gguf",
    "knowledge.chpack": ROOT / "dist" / "knowledge.chpack",
}
NOT_FOUND = "I couldn't find that in the documentation."
QUESTIONS = [
    ("How do I change the projector hostname?", True),
    ("What does a flashing yellow LED mean?", True),
    ("What is the capital of France?", False),
]

DROP_JS = """
async (urls) => {
  const dt = new DataTransfer();
  for (const u of urls) {
    const blob = await (await fetch(u)).blob();
    dt.items.add(new File([blob], u.split('/').pop()));
  }
  const panel = document.querySelector('section.panel');
  for (const type of ['dragenter', 'dragover', 'drop']) {
    panel.dispatchEvent(new DragEvent(type, { dataTransfer: dt, bubbles: true, cancelable: true }));
  }
}
"""


class Handler(http.server.SimpleHTTPRequestHandler):
    isolate = False

    def translate_path(self, path):
        name = path.split("?")[0]
        if name.startswith("/testfiles/"):
            return str(TEST_FILES.get(name.rsplit("/", 1)[-1], "/nonexistent"))
        return super().translate_path(path)

    def end_headers(self):
        if self.isolate:  # same headers as `ng serve` (enables multi-threading)
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

    def log_message(self, *args):
        pass


class Failure(Exception):
    pass


def check(ok: bool, what: str) -> None:
    print(("  PASS  " if ok else "  FAIL  ") + what)
    if not ok:
        raise Failure(what)


async def run(url: str, chrome: str | None, questions: list[tuple[str, bool]]) -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=chrome, args=["--no-sandbox"])
        page = await browser.new_page(viewport={"width": 1200, "height": 800})
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        await page.goto(url)
        print(f"{url}  secure context: {await page.evaluate('isSecureContext')}")

        notice = page.locator(".notice span")
        sub = page.locator(".head .sub")

        await page.click("button.launcher")
        await page.wait_for_selector(".dropzone", timeout=60_000)

        await page.evaluate("""() => {
          const dt = new DataTransfer(); dt.items.add(new File(['x'], 'notes.txt'));
          document.querySelector('section.panel').dispatchEvent(
            new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true }));
        }""")
        await notice.wait_for(timeout=10_000)
        check("Not recognised: notes.txt" in await notice.inner_text(), "wrong file type gives a notice")
        await page.click(".notice button")

        await page.evaluate(DROP_JS, ["/testfiles/bge-small-en-v1.5-q8_0.gguf"])
        await notice.wait_for(timeout=60_000)
        check("not a chat model" in await notice.inner_text(), "search model alone is refused as chat model")
        await page.click(".notice button")

        t0 = time.time()
        await page.evaluate(DROP_JS, ["/testfiles/" + n for n in TEST_FILES])
        await page.wait_for_function(
            "() => document.querySelector('.composer') || document.querySelector('.notice span')", timeout=300_000
        )
        check(await page.locator(".composer").count() == 1, f"all three files load (ready in {time.time() - t0:.0f} s)")
        await page.click("button[aria-label=Settings]")
        settings = await page.locator(".settings dl").inner_text()
        print("        " + settings.replace("\n", " | "))
        check("Qwen3-0.6B-Q4_0.gguf" in settings, "Qwen is the chat model")
        probe = float(settings.split("Search check")[1].split()[0])
        check(probe >= 0.98, f"search check {probe:.4f} >= 0.98")
        await page.click("button[aria-label=Settings]")

        for question, answerable in questions:
            n = await page.locator(".msg.bot").count()
            t1 = time.time()
            await page.fill("textarea", question)
            await page.click("button.send")
            await page.wait_for_function(f"document.querySelectorAll('.msg.bot').length > {n}")
            await page.wait_for_function(
                "() => document.querySelector('button.send')?.textContent.trim() === 'Ask'", timeout=600_000
            )
            last = page.locator(".msg.bot").last
            answer = await last.locator(".text").inner_text()
            sources = await last.locator(".sources summary").all_inner_texts()
            stats = await last.locator(".stats").all_inner_texts()
            print(f"\n  Q: {question}  ({time.time() - t1:.0f} s)\n  A: {answer.strip()}\n     sources: {sources}\n     {stats}")
            if answerable:
                check(bool(answer.strip()) and not answer.startswith("Something went wrong") and bool(sources),
                      "answered with sources")
            else:
                check(answer.strip() == NOT_FOUND, "unrelated question declined")

        await page.reload()
        t2 = time.time()
        await page.click("button.launcher")
        await page.wait_for_selector(".composer", timeout=120_000)
        check(True, f"files restored from browser storage (ready in {time.time() - t2:.0f} s)")
        check(not errors, f"no page errors {errors[:3]}")
        await browser.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app-dir", type=Path, default=ROOT / "assistant-ui" / "dist" / "assistant-ui" / "browser")
    ap.add_argument("--host", default="127.0.0.1", help="address to serve on and open (use a LAN IP for plain-HTTP)")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--isolate", action="store_true", help="send COOP/COEP headers like `ng serve`")
    ap.add_argument("--chrome", help="path to a Chrome/Chromium binary (default: Playwright's Chromium)")
    ap.add_argument("--question", action="append", default=[],
                    help="extra question the manual answers (repeatable); asked after the built-in ones")
    args = ap.parse_args()

    if not (args.app_dir / "index.html").exists():
        sys.exit(f"Build the app first: cd assistant-ui && npm run build  (missing {args.app_dir}/index.html)")
    missing = [str(p) for p in TEST_FILES.values() if not p.exists()]
    if missing:
        sys.exit(f"Missing files: {missing}")

    Handler.isolate = args.isolate
    server = http.server.ThreadingHTTPServer(
        (args.host, args.port), functools.partial(Handler, directory=str(args.app_dir))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        questions = QUESTIONS + [(q, True) for q in args.question]
        asyncio.run(run(f"http://{args.host}:{args.port}/", args.chrome, questions))
        print("\nAll checks passed.")
    except Failure as f:
        sys.exit(f"\nFailed: {f}")
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
