"""Run the same pages twice through one Generator with different batch compositions (all at once, then
in reverse order with staggered submissions) and check that every page gets the same text.

usage: python determinism.py SAMPLE_DIR [--n 24] [--stagger 0.3] [generator options]
SAMPLE_DIR holds page PNGs and a manifest.json ([{"png": ...}, ...]).
"""

import argparse
import json
import os
import time

from PIL import Image

PROMPT = (
    "OCR this image to HTML. Each block is a div with data-label and data-bbox "
    "(x0 y0 x1 y1, normalized 0-1000)."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample_dir")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--stagger", type=float, default=0.3)
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--kv", default="int8")
    ap.add_argument("--state", default="fp16")
    ap.add_argument("--no-overlap", action="store_true")
    ap.add_argument("--vision-batch", type=int, default=1)
    a = ap.parse_args()

    from surya_cuda.generator import Generator, Request

    man = json.load(open(os.path.join(a.sample_dir, "manifest.json")))[: a.n]
    imgs = [Image.open(os.path.join(a.sample_dir, m["png"])).convert("RGB") for m in man]
    gen = Generator(kv=a.kv, state=a.state, overlap=not a.no_overlap, vision_batch=a.vision_batch)

    def req(im):
        return Request(image=im, prompt=PROMPT, max_tokens=a.max_tokens)

    first = [f.result() for f in [gen.submit(req(im)) for im in imgs]]
    futs = {}
    for i in reversed(range(len(imgs))):
        futs[i] = gen.submit(req(imgs[i]))
        time.sleep(a.stagger)
    second = [futs[i].result() for i in range(len(imgs))]
    gen.close()
    same = [x.text == y.text and x.token_count == y.token_count for x, y in zip(first, second)]
    print(json.dumps({"pages": len(same), "identical": sum(same), "overlap": gen.overlap,
                      "vision_batch": a.vision_batch,
                      "differing": [m["png"] for m, s in zip(man, same) if not s]}, indent=1))


if __name__ == "__main__":
    main()
