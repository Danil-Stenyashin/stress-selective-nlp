"""Optional offline UI and browser/Python parity test. First run experiment.py."""
import argparse
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
from experiment import build, readfiles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", nargs="?", type=Path, default=Path("dreaddit.zip"))
    parser.add_argument("--chromium", help="Path to a local Chromium executable")
    parser.add_argument("--screenshot", type=Path, help="Optional screenshot of the synthetic exam example")
    args = parser.parse_args()
    if not args.archive.is_file():
        parser.error("Pass your local dreaddit.zip. Run experiment.py first.")
    if not Path("demo.html").exists():
        parser.error("demo.html not found. Run experiment.py first.")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chromium, headless=True, args=["--disable-gpu"])
        page = browser.new_page(viewport={"width":1060,"height":602},device_scale_factor=1.5)
        page.context.set_offline(True)
        page.goto(Path("demo.html").resolve().as_uri())
        labels = ["Есть маркеры стресса","Маркеры не выявлены","Нужна ручная проверка"]
        for i, label in enumerate(labels):
            page.locator(".example").nth(i).click()
            page.wait_for_function('document.querySelector("#status").dataset.ready==="yes"')
            assert page.locator("#status").inner_text() == label
            print(label, page.locator("#score").inner_text())
        if args.screenshot:
            page.screenshot(path=str(args.screenshot))
        page.locator("#input").fill("Текст на русском языке")
        page.locator("#run").click()
        assert page.locator("#status").inner_text()=="Нужен английский текст"
        page.locator("#clear").click()
        assert not page.locator("#input").input_value()
        train, test=readfiles(args.archive)
        m=build().fit(train.text,train.label)
        js=[]
        for j in range(0,len(test),40):
            js.extend(page.evaluate("texts=>Promise.all(texts.map(s=>predict(s).then(x=>x.p)))",
                                    test.text.iloc[j:j+40].to_list()))
        py=m.predict_proba(test.text)[:,1]
        print("Maximum absolute difference on",len(test),"scores:",np.abs(py-js).max())
        assert np.allclose(py,js,rtol=0,atol=1.e-10)
        browser.close()


if __name__=="__main__":
    main()
