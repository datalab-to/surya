"""Surya on olmOCR-bench: N pages in flight through the stock RecognitionPredictor, on any backend.

Each worker renders one bench page (first page of each PDF) and calls
RecognitionPredictor([image]) on it, so the full-page request, the block-mode
fallback and the table rescue all run exactly as shipped. Pages stream: a worker
picks up the next page as soon as its page is done, so there is no batch tail
until the very end.

Writes <bench_dir>/<candidate>/<category>/<name>_pg1_repeat1.md for
`python -m olmocr.bench.benchmark --dir <bench_dir> --candidate <candidate>`,
plus a JSON with per-page timings, request counts, token counts and raw output.

The blocks' HTML becomes markdown with chandra's converter and olmOCR-bench postprocessing
(`pip install chandra-ocr "olmocr[bench]"`), so scores compare between runs of this script; they are
not Surya's published olmOCR-bench number, which comes from a different conversion.

    # vLLM (a running server):  --url http://127.0.0.1:8000/v1
    # in-process engine:        SURYA_INFERENCE_BACKEND=cuda SURYA_CUDA_KV=int8 ... --backend cuda
    python cuda/bench/olmocr_bench.py --bench-dir BENCH_DATA_DIR --candidate RUN --workers 64 --timings RUN.json
"""

from __future__ import annotations

import argparse
import glob
import html as _html
import json
import os
import sys
import threading
import time
import urllib.request


def _metrics(url: str) -> dict:
    """Sum vLLM's prompt/generation token counters (0 if the endpoint is absent)."""
    base = url[: -len("/v1")] if url.endswith("/v1") else url
    out = {"prompt": 0.0, "generation": 0.0}
    try:
        text = urllib.request.urlopen(base + "/metrics", timeout=10).read().decode()
    except Exception:
        return out
    for line in text.splitlines():
        if line.startswith("vllm:prompt_tokens_total"):
            out["prompt"] += float(line.rsplit(" ", 1)[1])
        elif line.startswith("vllm:generation_tokens_total"):
            out["generation"] += float(line.rsplit(" ", 1)[1])
    return out


def blocks_to_html(res) -> str:
    parts = []
    for b in res.blocks:
        if b.skipped or not b.html:
            continue
        x0, y0, x1, y1 = (int(round(v)) for v in b.bbox)
        parts.append(
            f'<div data-label="{_html.escape(b.raw_label or b.label)}" '
            f'data-bbox="{x0} {y0} {x1} {y1}">{b.html}</div>'
        )
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--every", type=int, default=1, help="take every k-th page")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dpi", type=int, default=192)
    ap.add_argument("--url", default=os.environ.get("SURYA_INFERENCE_URL"))
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--timings", required=True)
    args = ap.parse_args()

    if args.url:
        os.environ["SURYA_INFERENCE_URL"] = args.url
    os.environ.setdefault("DISABLE_TQDM", "1")

    from chandra.output import parse_markdown
    from chandra.scripts.olmocr_bench import postprocess
    from surya.input.load import load_pdf
    from surya.inference import SuryaInferenceManager
    from surya.recognition import RecognitionPredictor

    pdf_dir = os.path.join(args.bench_dir, "pdfs")
    pdfs = sorted(glob.glob(os.path.join(pdf_dir, "**", "*.pdf"), recursive=True))
    pdfs = pdfs[:: args.every]
    if args.limit:
        pdfs = pdfs[: args.limit]
    cand_dir = os.path.join(args.bench_dir, args.candidate)

    mgr = SuryaInferenceManager(method=args.backend)
    mgr.start()

    # Per-thread record of every backend request a page makes.
    tls = threading.local()
    inner = mgr.backend.generate

    def generate(batch):
        t0 = time.time()
        outs = inner(batch)
        dt = time.time() - t0
        rec = getattr(tls, "rec", None)
        if rec is not None:
            for item, o in zip(batch, outs):
                rec.append(
                    {
                        "prompt_type": item.prompt_type,
                        "tokens": o.token_count,
                        "finish": o.finish_reason,
                        "error": o.error,
                        "secs": dt,
                        "raw": o.raw if item.prompt_type == "high_accuracy_bbox" else None,
                    }
                )
        return outs

    mgr.backend.generate = generate
    pred = RecognitionPredictor(mgr)
    render_lock = threading.Lock()  # pdfium is not thread safe

    def work(pdf):
        rel = os.path.relpath(pdf, pdf_dir)
        with render_lock:
            imgs, _ = load_pdf(pdf, [0], dpi=args.dpi)
        img = imgs[0]
        tls.rec = []
        t0 = time.time()
        res = pred([img])[0]
        t1 = time.time()
        md = postprocess(parse_markdown(blocks_to_html(res)))
        op = os.path.join(cand_dir, f"{os.path.splitext(rel)[0]}_pg1_repeat1.md")
        os.makedirs(os.path.dirname(op), exist_ok=True)
        with open(op, "w", encoding="utf-8") as f:
            f.write(md)
        rec, tls.rec = tls.rec, None
        return {
            "pdf": rel,
            "size": list(img.size),
            "start": t0,
            "secs": t1 - t0,
            "requests": rec,
            "blocks": len(res.blocks),
        }

    from concurrent.futures import ThreadPoolExecutor, as_completed

    m0 = _metrics(args.url or "")
    t_start = time.time()
    pages = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, p) for p in pdfs]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                pages.append(f.result())
            except Exception as e:  # noqa: BLE001
                print(f"page failed: {e}", file=sys.stderr)
            if i % 50 == 0 or i == len(futs):
                el = time.time() - t_start
                print(f"{i}/{len(futs)} {el:.0f}s {i / el:.3f} pages/s", flush=True)
    wall = time.time() - t_start
    m1 = _metrics(args.url or "")

    toks = [r["tokens"] for p in pages for r in p["requests"]]
    summary = {
        "candidate": args.candidate,
        "backend": args.backend,
        "pages": len(pages),
        "workers": args.workers,
        "dpi": args.dpi,
        "wall_s": wall,
        "pages_per_s": len(pages) / wall,
        "requests": len(toks),
        "fallback_pages": sum(
            1 for p in pages if any(r["prompt_type"] != "high_accuracy_bbox" for r in p["requests"])
        ),
        "length_capped": sum(1 for p in pages for r in p["requests"] if r["finish"] == "length"),
        "client_completion_tokens": sum(toks),
        "server_prompt_tokens": m1["prompt"] - m0["prompt"],
        "server_generation_tokens": m1["generation"] - m0["generation"],
    }
    summary["gen_tok_per_s"] = summary["server_generation_tokens"] / wall
    print(json.dumps(summary, indent=1))
    with open(args.timings, "w") as f:
        json.dump({"summary": summary, "pages": pages}, f)
    mgr.stop()


if __name__ == "__main__":
    main()
