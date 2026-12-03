"""Surya 2.5 on surya_cuda's engine: (image, prompt) requests in, generated text out, in-process.

    gen = Generator()                                  # loads the checkpoint, starts the engine thread
    fut = gen.submit(Request(image, prompt, max_tokens=12288))
    out = fut.result()                                 # Output: text, token_count, finish_reason, ...

transformers provides the processor, the vision tower and the (t, h, w) positions; the decoder
(engine.py) runs the language model's prefill and decode steps. One engine thread owns the GPU:

* Continuous batching: up to `slots` sequences decode together; a sequence leaves at an end token or
  at its max_tokens, and waiting requests are admitted into free slots (vision, then prefill) as soon
  as one frees up. The processor runs ahead in `cpu_workers` threads, at most `prefetch` pages ahead.
* Decode steps are CUDA graphs, one per number of sequences, re-pointed at the current sequences.
  Steps feed their own greedy tokens back on the device, so the host reads step N's tokens while
  step N + 1 runs; a sequence that ended at step N runs one extra step whose token is discarded.
* Rows whose token the host must pick (temperature > 0, or a JSON schema through xgrammar) switch the
  loop to one synchronous step at a time while they are active.
* With overlap, a worker thread runs vision and prefill on most of the SMs beside the decode steps.

Tokens are those of greedy decoding on the BF16 logits of the tied head (lowest index on ties), and
each token's log-probability is that of the raw logits, as vLLM reports them. A page's tokens do not
depend on the other pages in flight: vision and prefill run one page at a time (vision_batch=1), and
the decode kernels give each row the same result whatever the batch. vision_batch > 1 runs several
pages through the vision tower in one call, whose GEMMs then round differently with the batch.
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import torch

from .engine import Decoder, snapshot_dir

MIN_PIXELS = 3136
MAX_PIXELS = 6291456


@dataclass
class Request:
    image: Any  # PIL.Image (RGB)
    prompt: str
    max_tokens: int = 2048
    temperature: float = 0.0
    top_p: float = 1.0
    logprobs: bool = False  # keep the per-token log-probabilities (the mean is always returned)
    json_schema: dict | None = None  # constrain the output to this JSON schema (xgrammar)
    seed: int | None = None


@dataclass
class Output:
    text: str
    token_count: int
    finish_reason: str  # "stop" (end token) or "length" (max_tokens)
    prompt_tokens: int
    mean_token_prob: float | None
    logprobs: list | None = None  # [{"token", "logprob", "bytes", "top_logprobs"}] when requested


@dataclass
class _Seq:
    req: Request
    fut: Future
    slot: int
    prompt_tokens: int
    tokens: list = field(default_factory=list)
    lps: list = field(default_factory=list)
    done: bool = False
    special: bool = False  # the host picks this row's tokens
    gen: Any = None  # torch.Generator for sampling
    matcher: Any = None  # xgrammar matcher


class Generator:
    def __init__(self, checkpoint: str = "datalab-to/surya-ocr-2.5", slots: int = 64, weights: str = "bf16",
                 kv: str = "bf16", state: str = "fp32", max_prompt_tokens: int = 6400,
                 max_output_tokens: int = 12288, cpu_workers: int = 4, prefetch: int | None = None,
                 fused_vision: bool = True, vision_batch: int = 1, capture_at_start: bool = True,
                 overlap: bool = False, decode_sms: int | None = None, device: str = "cuda"):
        """overlap: run vision and prefill on most of the SMs beside the decode steps (green contexts,
        CUDA 12.4+ driver; without them the engine runs vision, prefill and decode in turn).
        decode_sms: the decode steps' share while vision or prefill runs (default ~28% of the SMs);
        alone, the steps use the whole GPU."""
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = torch.device(device)
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(self.device)
        snap = snapshot_dir(checkpoint)
        self.processor = AutoProcessor.from_pretrained(snap)
        ip = self.processor.image_processor
        ip.size = {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}  # vLLM's mm_processor_kwargs
        for k, v in (("min_pixels", MIN_PIXELS), ("max_pixels", MAX_PIXELS)):
            if hasattr(ip, k):
                setattr(ip, k, v)
        self.tokenizer = self.processor.tokenizer
        hf = AutoModelForImageTextToText.from_pretrained(snap, dtype=torch.bfloat16, device_map={"": "cpu"}).eval()
        self.hf = hf
        self.visual = hf.model.visual.to(self.device)
        if fused_vision:
            from .vision import patch_vision

            patch_vision(self.visual)
        self.img_tok = hf.config.image_token_id
        self.merge = hf.config.vision_config.spatial_merge_size
        self.max_prompt_tokens = max_prompt_tokens
        self.max_output_tokens = max_output_tokens
        self.dec = Decoder(snap, device=str(self.device), max_seqs=slots,
                           max_ctx=max_prompt_tokens + max_output_tokens + 64, weights=weights, kv=kv,
                           state_dtype=torch.float16 if state == "fp16" else torch.float32)
        eos = hf.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.eos.add(self.tokenizer.convert_tokens_to_ids("<|im_end|>"))
        parts = None
        if overlap:
            from .partition import sm_partitions

            sms = torch.cuda.get_device_properties(self.device).multi_processor_count
            parts = sm_partitions(self.device, decode_sms or max(4, 2 * round(sms * 0.14)))
        self._start(slots, cpu_workers, prefetch, vision_batch, capture_at_start, parts)

    def _start(self, slots: int, cpu_workers: int = 4, prefetch: int | None = None, vision_batch: int = 1,
               capture_at_start: bool = True, parts=None):
        """Start the engine thread on self.dec (and, with overlap, the SM partitions `parts`)."""
        self.slots = slots
        self.vision_batch = vision_batch
        self.prefetch = prefetch or max(8, cpu_workers * 2)
        self._pool = ThreadPoolExecutor(cpu_workers, thread_name_prefix="surya-cuda-prep")
        self._graphs: dict[int, Any] = {}
        self._graph_pool = torch.cuda.graph_pool_handle()
        self._capture_at_start = capture_at_start
        self._parts = parts
        self.overlap = parts is not None
        self._xgr = None
        self._q: queue.Queue = queue.Queue()
        self._closed = False
        self._error: BaseException | None = None
        self.stats = {"prefill_s": 0.0, "vision_s": 0.0, "steps": 0, "step_s": 0.0, "sync_steps": 0,
                      "graph_captures": 0, "pages": 0, "tokens": 0}
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="surya-cuda-engine", daemon=True)
        self._thread.start()
        while not self._ready.wait(1.0):  # graphs captured (or the engine thread failed)
            if self._error is not None:
                raise RuntimeError("the engine thread failed") from self._error

    # ---- public ------------------------------------------------------------------------------

    def submit(self, req: Request) -> Future:
        if self._error is not None:
            raise RuntimeError("the engine thread failed") from self._error
        if self._closed:
            raise RuntimeError("generator is closed")
        fut: Future = Future()
        self._q.put((req, fut))
        return fut

    def generate(self, reqs: list[Request]) -> list[Output]:
        futs = [self.submit(r) for r in reqs]
        return [f.result() for f in futs]

    def close(self):
        if not self._closed:
            self._closed = True
            self._q.put(None)
            self._thread.join(timeout=60)
            self._pool.shutdown(wait=False, cancel_futures=True)

    # ---- CPU side --------------------------------------------------------------------------

    def _prepare(self, req: Request):
        msg = [{"role": "user", "content": [{"type": "image", "image": req.image},
                                            {"type": "text", "text": req.prompt}]}]
        inputs = self.processor.apply_chat_template(msg, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt")
        ids = inputs["input_ids"]
        n = ids.shape[1]
        if n > self.max_prompt_tokens:
            raise ValueError(f"prompt of {n} tokens > {self.max_prompt_tokens}")
        pos, delta = self.hf.model.get_rope_index(ids, inputs.get("mm_token_type_ids"), inputs["image_grid_thw"],
                                                  None, inputs["attention_mask"])
        pos3 = pos[:, 0].transpose(0, 1).contiguous().to(torch.int32)
        thw = inputs["image_grid_thw"]
        img = (ids[0] == self.img_tok).nonzero()[:, 0]
        a, n_img = int(img[0]), int(img.numel())
        if n_img != int(thw.prod()) // self.merge ** 2 or int(img[-1]) != a + n_img - 1:
            raise ValueError("expected one image with contiguous image tokens")
        # The vision tower's per-patch metadata, computed here so the tower runs without host syncs.
        from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

        vm = self.visual
        idx, w = mq.get_vision_interpolation_indices_and_weights(
            thw, num_grid_per_side=vm.num_grid_per_side, mode=vm.interpolation_mode,
            align_corners=vm.interpolation_align_corners, spatial_merge_size=vm.config.spatial_merge_size)
        vpos = mq.get_vision_position_ids(thw, vm.spatial_merge_size)
        pv = inputs["pixel_values"].to(torch.bfloat16).pin_memory()
        return dict(ids=ids[0].pin_memory(), pv=pv, thw=thw, pos3=pos3.pin_memory(), delta=int(delta[0]),
                    img_start=a, n_img=n_img, interp_indices=idx.pin_memory(), interp_weights=w.pin_memory(),
                    position_ids=vpos.pin_memory())

    def _matcher(self, schema: dict):
        if self._xgr is None:
            import xgrammar as xgr

            info = xgr.TokenizerInfo.from_huggingface(self.tokenizer, vocab_size=self.dec.vocab)
            self._xgr = (xgr, xgr.GrammarCompiler(info), {})
        xgr, compiler, cache = self._xgr
        key = json.dumps(schema, sort_keys=True)
        if key not in cache:
            cache[key] = compiler.compile_json_schema(key, any_whitespace=True)
        return xgr.GrammarMatcher(cache[key])

    # ---- GPU side --------------------------------------------------------------------------

    @torch.no_grad()
    def _vision(self, batch: list):
        """Prepared pages through the vision tower in one call (all images at once: larger GEMMs, one
        attention launch per layer). Returns per page (prompt embeddings [n, 1024], positions, delta)."""
        dev = self.device
        t0 = time.perf_counter()
        torch.cuda.nvtx.range_push("vision")

        def cat(key):
            return torch.cat([p[key] for p in batch]).to(dev, non_blocking=True)

        thw = torch.cat([p["thw"] for p in batch])
        patches = thw.prod(dim=-1)
        cu = torch.nn.functional.pad(patches.cumsum(0), (1, 0)).to(torch.int32)
        feats = self.visual(cat("pv"), grid_thw=thw, interp_indices=cat("interp_indices"),
                            interp_weights=cat("interp_weights"), position_ids=cat("position_ids"),
                            cu_seqlens=cu.to(dev, non_blocking=True), max_seqlen=int(patches.max())).pooler_output
        out = []
        for p, f in zip(batch, torch.split(feats, [q["n_img"] for q in batch])):
            ids = p["ids"].to(dev, non_blocking=True)
            emb = self.dec.embed[ids]
            a = p["img_start"]
            emb[a : a + p["n_img"]] = f.to(emb.dtype)
            out.append((emb, p["pos3"].to(dev, non_blocking=True), p["delta"]))
        torch.cuda.nvtx.range_pop()
        self.stats["vision_s"] += time.perf_counter() - t0
        return out

    @torch.no_grad()
    def _prefill(self, slot: int, emb, pos3, delta: int):
        t0 = time.perf_counter()
        torch.cuda.nvtx.range_push("prefill")
        hidden, tok, lp = self.dec.prefill(slot, emb, pos3, delta)
        torch.cuda.nvtx.range_pop()
        self.stats["prefill_s"] += time.perf_counter() - t0
        return hidden, tok, lp

    def _graph(self, slots: list[int], tokens: list[int]):
        g = self._graphs.get(len(slots))
        if g is None:
            torch.cuda.nvtx.range_push("capture")
            g = self._graphs[len(slots)] = self.dec.graph_step(slots, pool=self._graph_pool)
            torch.cuda.nvtx.range_pop()
            self.stats["graph_captures"] += 1
        g.rebind(slots, tokens)
        return g

    def _pick(self, seqs: list[_Seq], hidden: torch.Tensor):
        """Host-picked tokens for special rows: hidden [r, 1024] -> (tokens, logprobs) lists."""
        logits = self.dec.logits(hidden).float()
        lse = torch.logsumexp(logits, dim=-1)
        toks = []
        for i, s in enumerate(seqs):
            row = logits[i]
            if s.matcher is not None:
                xgr = self._xgr[0]
                mask = xgr.allocate_token_bitmask(1, self.dec.vocab)
                s.matcher.fill_next_token_bitmask(mask)
                row = row.clone()[None]
                xgr.apply_token_bitmask_inplace(row, mask.to(row.device))
                row = row[0]
            if s.req.temperature > 0:
                p = torch.softmax(row / s.req.temperature, dim=-1)
                if s.req.top_p < 1.0:
                    ps, ix = torch.sort(p, descending=True)
                    keep = (torch.cumsum(ps, 0) - ps) < s.req.top_p
                    ps = ps * keep
                    t = int(ix[torch.multinomial(ps / ps.sum(), 1, generator=s.gen)])
                else:
                    t = int(torch.multinomial(p, 1, generator=s.gen))
            else:
                t = int(row.argmax())
            toks.append(t)
        lps = (logits.gather(1, torch.tensor(toks, device=logits.device)[:, None])[:, 0] - lse).tolist()
        return toks, lps

    def _deliver(self, s: _Seq, reason: str):
        s.done = True
        ids = [t for t in s.tokens if t not in self.eos]
        text = self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        mean = sum(math.exp(x) for x in s.lps) / len(s.lps) if s.lps else None
        lp = None
        if s.req.logprobs:
            strs = self.tokenizer.convert_ids_to_tokens(s.tokens)
            lp = [{"token": t, "logprob": v, "bytes": None, "top_logprobs": []} for t, v in zip(strs, s.lps)]
        self.stats["pages"] += 1
        self.stats["tokens"] += len(s.tokens)
        s.fut.set_result(Output(text=text, token_count=len(s.tokens), finish_reason=reason,
                                prompt_tokens=s.prompt_tokens, mean_token_prob=mean, logprobs=lp))

    def _accept(self, s: _Seq, t: int, lp: float) -> bool:
        """Append a token; True when the sequence has ended (and is delivered)."""
        s.tokens.append(t)
        s.lps.append(lp)
        if s.matcher is not None and t not in self.eos:
            s.matcher.accept_token(t)
        if t in self.eos:
            self._deliver(s, "stop")
            return True
        if len(s.tokens) >= s.req.max_tokens:
            self._deliver(s, "length")
            return True
        return False

    def _run(self):
        try:
            torch.cuda.set_device(self.device)
            if self._capture_at_start:  # every decode graph now, not in the middle of a run
                with torch.no_grad():
                    for b in range(1, self.slots + 1):
                        self._graphs[b] = self.dec.graph_step(list(range(b)), pool=self._graph_pool)
                        self.stats["graph_captures"] += 1
            self._ready.set()
            if self._parts is not None:
                self._loop_overlap()
            else:
                self._loop()
        except BaseException as e:  # noqa: BLE001 - fail every request still waiting
            self._error = e
            self._ready.set()
            raise
        finally:
            err = self._error or RuntimeError("generator closed")
            while True:
                try:
                    item = self._q.get_nowait()
                except queue.Empty:
                    break
                if item is not None and not item[1].done():
                    item[1].set_exception(err)
            for s in list(getattr(self, "_live", {}).values()):
                if not s.fut.done():
                    s.fut.set_exception(err)
            for _, fut, _ in list(getattr(self, "_prepping", ())):
                if not fut.done():
                    fut.set_exception(err)

    # ---- decode steps (both loops) --------------------------------------------------------

    def _step_buffers(self):
        """Pinned host buffers and events for two steps in flight."""
        return ([torch.empty(self.slots, dtype=torch.int64, pin_memory=True) for _ in range(2)],
                [torch.empty(self.slots, dtype=torch.float32, pin_memory=True) for _ in range(2)],
                [torch.cuda.Event() for _ in range(2)])

    def _take(self, live: dict, last_tok: dict, members: list, toks: list, lps: list) -> bool:
        """The host side of one finished step: each member's token, in slot order. True when a
        sequence ended. A sequence that ended at an earlier step gets nothing (the token of the step
        that ran after its end is discarded)."""
        ended = False
        for slot, t, l in zip(members, toks, lps):
            s = live.get(slot)
            if s is None or s.done:
                continue
            last_tok[slot] = t
            if self._accept(s, t, l):
                ended = True
        return ended

    def _steps(self, g, members: list, live: dict, last_tok: dict, bufs, interrupt) -> None:
        """Decode steps of graph g for a fixed set of sequences, until one ends or interrupt() is true.
        If the host must pick a row's token (sampling, a schema), one synchronous step. Otherwise the
        steps are pipelined: the host reads step N's tokens while step N + 1 runs."""
        t0 = time.perf_counter()
        b = len(members)
        special = [live[s] for s in members if live[s].special]
        if special:
            g.replay()
            rows = torch.tensor([members.index(s.slot) for s in special], device=self.device)
            picks, plps = self._pick(special, g.hidden.index_select(0, rows))
            toks, lps = g.next.tolist(), g.logprob.tolist()
            for s, t, l in zip(special, picks, plps):
                j = members.index(s.slot)
                toks[j], lps[j] = t, l
            self.stats["steps"] += 1
            self.stats["sync_steps"] += 1
            self._take(live, last_tok, members, toks, lps)
        else:
            host_tok, host_lp, events = bufs

            def read(k):
                events[k].synchronize()
                return self._take(live, last_tok, members, host_tok[k][:b].tolist(), host_lp[k][:b].tolist())

            k, inflight = 0, None
            while True:
                g.replay()
                host_tok[k][:b].copy_(g.next, non_blocking=True)
                host_lp[k][:b].copy_(g.logprob, non_blocking=True)
                events[k].record()
                self.stats["steps"] += 1
                ended = read(inflight) if inflight is not None else False
                inflight, k = k, k ^ 1
                if ended or interrupt():
                    break
            read(inflight)
        self.stats["step_s"] += time.perf_counter() - t0

    @torch.no_grad()
    def _loop(self):
        """Vision, prefill and decode in turn on one stream (no green contexts)."""
        waiting: deque = deque()  # (req, fut)
        prepping: deque = deque()  # (req, fut, prep future)
        self._prepping = prepping
        seen: deque = deque()  # pages through vision, waiting for a slot: (req, fut, n, (emb, pos3, delta))
        live: dict[int, _Seq] = {}  # slot -> sequence
        self._live = live
        free = list(range(self.slots))
        last_tok: dict[int, int] = {}  # slot -> next input token (host copy)
        bufs = self._step_buffers()
        stop = False

        def intake(block: bool):
            nonlocal stop
            while not stop:
                try:
                    item = self._q.get(block=block)
                except queue.Empty:
                    return
                block = False
                if item is None:
                    stop = True
                    return
                waiting.append(item)

        def top_up():
            while waiting and len(prepping) < self.prefetch:
                req, fut = waiting.popleft()
                prepping.append((req, fut, self._pool.submit(self._prepare, req)))

        def run_vision():
            """Up to vision_batch prepared pages (those ready; at least one, waiting for it if nothing
            decodes) through the vision tower in one call."""
            batch = []
            while prepping and len(batch) < self.vision_batch and (prepping[0][2].done() or not (live or batch)):
                req, fut, pf = prepping.popleft()
                top_up()
                try:
                    batch.append((req, fut, pf.result()))
                except BaseException as e:  # noqa: BLE001 - a bad page fails only its request
                    fut.set_exception(e)
            if batch:
                for (req, fut, p), v in zip(batch, self._vision([p for _, _, p in batch])):
                    seen.append((req, fut, int(p["ids"].shape[0]), v))

        def admit():
            """Pages into free slots: vision (batched) when none is waiting, then each page's prefill."""
            while free and (seen or prepping):
                if not seen:
                    run_vision()
                    if not seen:
                        return
                req, fut, n, (emb, pos3, delta) = seen.popleft()
                slot = free.pop(0)
                s = self._new_seq(req, fut, slot, n)
                hidden, tok, lp = self._prefill(slot, emb, pos3, delta)
                if s.special:
                    toks, lps = self._pick([s], hidden)
                    t, l = toks[0], lps[0]
                else:
                    t, l = int(tok), float(lp)
                if self._accept(s, t, l) or req.max_tokens <= 1:
                    if not s.done:
                        self._deliver(s, "length")
                    free.append(slot)
                    continue
                live[slot] = s
                last_tok[slot] = t

        def interrupt() -> bool:  # stop decoding to admit a page into a free slot
            intake(block=False)
            return stop or bool(free and (seen or (prepping and prepping[0][2].done())))

        while True:
            intake(block=not (live or prepping or waiting or seen))
            if stop and not (live or prepping or waiting or seen):
                return
            top_up()
            admit()
            if not live:
                continue
            members = sorted(live)
            g = self._graph(members, [last_tok[s] for s in members])
            self._steps(g, members, live, last_tok, bufs, interrupt)
            for slot in members:
                if live[slot].done:
                    free.append(slot)
                    del live[slot]

    def _new_seq(self, req: Request, fut: Future, slot: int, n: int) -> _Seq:
        s = _Seq(req=req, fut=fut, slot=slot, prompt_tokens=n)
        if req.temperature > 0:
            s.special = True
            s.gen = torch.Generator(device=self.device)
            s.gen.manual_seed(req.seed if req.seed is not None else 0)
        if req.json_schema is not None:
            s.special = True
            s.matcher = self._matcher(req.json_schema)
        return s

    def _worker(self, wstream, full, free_q, ready, busy):
        """Overlap mode: requests -> CPU prep -> vision (batched) -> prefill into a free slot, on the
        large SM partition. Hands (sequence, first token, its log-prob, event) to the engine thread.
        `busy` is set while this thread has GPU work in flight."""
        pend: deque = deque()  # (req, fut, prep future)
        self._prepping = pend

        def idle_wait(fn):
            wstream.synchronize()  # our GPU work is done: the decode steps may take the whole GPU
            busy.clear()
            try:
                return fn()
            finally:
                busy.set()

        try:
            torch.cuda.set_device(self.device)
            busy.set()
            wstream.wait_stream(full)
            closing = False
            with torch.no_grad(), torch.cuda.stream(wstream):
                while True:
                    while not closing and len(pend) < self.prefetch:
                        try:
                            item = self._q.get_nowait() if pend else idle_wait(self._q.get)
                        except queue.Empty:
                            break
                        if item is None:
                            closing = True
                            break
                        req, fut = item
                        pend.append((req, fut, self._pool.submit(self._prepare, req)))
                    if not pend:
                        if closing:
                            break
                        continue
                    batch = []  # the first page (waiting for it) and any others already prepared
                    while pend and len(batch) < self.vision_batch and (not batch or pend[0][2].done()):
                        req, fut, pf = pend.popleft()
                        try:
                            prepared = pf.result() if pf.done() else idle_wait(pf.result)
                            batch.append((req, fut, prepared))
                        except BaseException as e:  # noqa: BLE001 - a bad page fails only its request
                            fut.set_exception(e)
                    if not batch:
                        continue
                    for (req, fut, p), (emb, pos3, delta) in zip(batch, self._vision([p for _, _, p in batch])):
                        try:
                            slot = free_q.get_nowait()
                        except queue.Empty:
                            slot = idle_wait(free_q.get)
                        if slot is None:
                            return
                        s = self._new_seq(req, fut, slot, int(p["ids"].shape[0]))
                        hidden, tok, lp = self._prefill(slot, emb, pos3, delta)
                        th = torch.empty(1, dtype=torch.int64, pin_memory=True)
                        lh = torch.empty(1, dtype=torch.float32, pin_memory=True)
                        if s.special:  # the host picks this token (rare: sampling or a schema)
                            toks, lps = self._pick([s], hidden)
                            th[0], lh[0] = toks[0], lps[0]
                        else:  # no host read here: the stream keeps going into the next page
                            th.copy_(tok.view(1), non_blocking=True)
                            lh.copy_(lp.view(1), non_blocking=True)
                        ev = torch.cuda.Event()
                        ev.record(wstream)
                        ready.put((s, th, lh, ev))
            ready.put(None)
        except BaseException as e:  # noqa: BLE001 - handed to the engine thread
            ready.put(e)
        finally:
            busy.clear()

    @torch.no_grad()
    def _loop_overlap(self):
        """Decode steps on the small SM partition while the worker runs vision and prefill on the rest
        (on the whole GPU while the worker has nothing to do). Steps are pipelined as in _loop."""
        dev = self.device
        (_, dstream), (_, wstream) = self._parts
        full = torch.cuda.current_stream(dev)
        free_q: queue.Queue = queue.Queue()
        for slot in range(self.slots):
            free_q.put(slot)
        ready: queue.Queue = queue.Queue()
        busy = threading.Event()
        live: dict[int, _Seq] = {}
        self._live = live
        last_tok: dict[int, int] = {}
        bufs = self._step_buffers()
        worker = threading.Thread(target=self._worker, args=(wstream, full, free_q, ready, busy),
                                  name="surya-cuda-prefill", daemon=True)
        worker.start()
        cur = full
        done = False

        arrived: deque = deque()  # prefilled pages whose first token may still be in flight

        def collect(block: bool):
            """Admit prefilled pages whose prefill has finished on the GPU; block (for the next
            page, and for its prefill) only when nothing decodes."""
            nonlocal done
            while not done:
                try:
                    r = ready.get(block=block and not arrived)
                except queue.Empty:
                    break
                if r is None:
                    done = True
                    break
                if isinstance(r, BaseException):
                    raise r
                arrived.append(r)
            while arrived and (arrived[0][3].query() or (block and not live)):
                s, th, lh, ev = arrived.popleft()
                ev.synchronize()
                cur.wait_event(ev)
                t, l = int(th[0]), float(lh[0])
                if self._accept(s, t, l) or s.req.max_tokens <= 1:
                    if not s.done:
                        self._deliver(s, "length")
                    free_q.put(s.slot)
                    continue
                live[s.slot] = s
                last_tok[s.slot] = t

        def release(members):
            for slot in members:
                if slot in live and live[slot].done:
                    del live[slot]
                    free_q.put(slot)

        try:
            while True:
                want = dstream if busy.is_set() else full
                if want is not cur:
                    want.wait_stream(cur)
                    cur = want
                with torch.cuda.stream(cur):
                    collect(block=not live)
                    if done and not live and not arrived:
                        return
                    if not live:
                        continue
                    members = sorted(live)
                    g = self._graph(members, [last_tok[s] for s in members])
                    on_small = cur is dstream

                    def interrupt() -> bool:  # a page to admit, or the worker started / stopped
                        return (not ready.empty() or bool(arrived and arrived[0][3].query())
                                or busy.is_set() != on_small)

                    self._steps(g, members, live, last_tok, bufs, interrupt)
                    release(members)
        finally:
            free_q.put(None)
            worker.join(timeout=60)
            full.wait_stream(cur)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
