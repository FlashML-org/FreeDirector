# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Prompt encoding with MiniMax-H3's Qwen3-VL conditioner, a content-addressed cache, and
token lookup for attention control.

The encoding replicates VDN's src/inference/encode_prompt.py: the prompt verbatim, no chat
template, no special tokens, hidden state 50, every row tagged as text. The cache file also
keeps the tokenizer's character offsets so a phrase can be mapped to its text rows.

The encoder (65 GiB in use with an answer about three frames) runs in its own process, which `freedirector up`
starts (`python -m freedirector.prompts serve [--gpu 2,3]`), on one GPU that holds it or spread evenly over
two; generator processes request encodings through files in PROMPT_CACHE/requests and wait for the
result. Several servers may share PROMPT_CACHE: each request is answered by the one that claims it. A
claim older than STALE_CLAIM_S with no answer is a stopped server's, and goes back in the queue.
"""
import argparse
import contextlib
import hashlib
from itertools import chain, islice
import json
import os
import socket
import threading
import time

import torch

from freedirector.runtime.paths import PROMPT_CACHE, TEXT_ENCODER_ROOT

TEXT_ENCODER_LAYER = 50
TEXT_TAG = 1
STALE_CLAIM_S = 600                 # a server answers one claim at a time, in seconds


def prompt_key(prompt):
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16]


def cache_path(prompt):
    return os.path.join(PROMPT_CACHE, prompt_key(prompt) + ".pt")


HEADROOM_GIB = 6           # left free on each GPU for the activations of a VLM answer about a few frames
HOST_GIB = 128             # host memory a capped encoder keeps its other layers in (the model is ~64 GiB)


def _room_gib(index):
    return int(torch.cuda.get_device_properties(index).total_memory / 2 ** 30 - HEADROOM_GIB)


@contextlib.contextmanager
def _answer_weights(model, device, extra_gib):
    """Opt in to one transfer per answer on a serial, single-GPU encoder.

    The normal memory cap remains in force outside a question group. If the offloaded
    weights do not fit alongside the other services, leave streaming in place.
    """
    if not extra_gib:
        yield
        return
    from accelerate.utils.modeling import align_module_device, has_offloaded_params
    modules = [m for m in model.modules() if has_offloaded_params(m)]
    size = sum(p.numel() * p.element_size() for p in model.parameters() if p.is_meta)
    if not modules or not size or size > extra_gib * 2**30:
        yield
        return
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info(device)[0] < size + HEADROOM_GIB * 2**30:
        yield
        return
    try:
        with contextlib.ExitStack() as stack:
            try:
                for module in modules:
                    # Accelerate's context materializes this layer and restores it
                    # on exit. Suspend its per-token unload until that exit.
                    stack.enter_context(align_module_device(module))
                    hook = module._hf_hook
                    stack.callback(setattr, hook, "offload", hook.offload)
                    hook.offload = False
            except torch.cuda.OutOfMemoryError:
                stack.close()
                torch.cuda.empty_cache()
            yield
    finally:
        torch.cuda.empty_cache()


class Encoder:
    def __init__(self, root=TEXT_ENCODER_ROOT, devices=None, max_memory_gib=None, answer_cache_gib=0):
        """The model spread evenly over `devices` (torch devices; default every visible GPU; accelerate's
        balanced placement), at most max_memory_gib on each (default its size less HEADROOM_GIB). Capped, the layers
        that do not fit stay in host memory and are moved to the GPU for each forward: the same weights computed on
        the GPU, slower (one GPU shared with the worker and the harness server)."""
        if max_memory_gib is not None and max_memory_gib < 1:
            raise ValueError(f"max_memory_gib: at least 1 GiB of each GPU, not {max_memory_gib}")
        indices = [d.index for d in devices] if devices else list(range(torch.cuda.device_count()))
        if answer_cache_gib < 0 or (answer_cache_gib and (not max_memory_gib or len(indices) != 1)):
            raise ValueError("answer_cache_gib: use a nonnegative allowance with one capped encoder GPU")
        self.answer_cache_gib = answer_cache_gib
        from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
        self.processor = Qwen3VLProcessor.from_pretrained(root, subfolder="processor")
        max_memory = {i: f"{max_memory_gib or _room_gib(i)}GiB" for i in indices}
        if max_memory_gib:
            max_memory["cpu"] = f"{HOST_GIB}GiB"
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            root, subfolder="text_encoder", dtype=torch.bfloat16, device_map="auto",
            max_memory=max_memory)
        self.model.eval().requires_grad_(False)
        self.device = self.model.model.language_model.embed_tokens.weight.device
        if self.device.type == "meta":          # the embeddings kept in host memory too: inputs go to the GPU they run on
            hook = getattr(self.model.model.language_model.embed_tokens, "_hf_hook", None)
            ran = getattr(hook, "execution_device", None)        # accelerate's: not the first GPU if that fits no layer
            self.device = torch.device("cuda", indices[0]) if ran is None else torch.device(ran)

    @torch.no_grad()
    def encode(self, prompt):
        tokens = self.processor.tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ids = tokens["input_ids"]
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        mm_types = torch.tensor(self.processor.create_mm_token_type_ids([ids]), dtype=torch.long,
                                device=self.device)
        out = self.model.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                               mm_token_type_ids=mm_types, use_cache=False, output_hidden_states=True)
        embeds = out.hidden_states[TEXT_ENCODER_LAYER][0].to(torch.bfloat16).cpu()
        return {"prompt": prompt, "prompt_embeds": embeds,
                "text_token_tags": torch.full((len(ids),), TEXT_TAG, dtype=torch.long),
                "offsets": torch.tensor(tokens["offset_mapping"], dtype=torch.long)}

    @torch.no_grad()
    def yes_probability(self, images, question, options=("Yes", "No")):
        """The same Qwen3-VL as a judge: the probability of options[0] among `options` for the
        first answer token."""
        from PIL import Image
        content = [{"type": "image", "image": Image.open(p).convert("RGB")} for p in images]
        content.append({"type": "text", "text": question + f" Answer with {' or '.join(options)}."})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(self.device)
        # A yes/no check never generates a continuation. Project only the
        # answer position, not every image token, and retain no decoding KV.
        logits = self.model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1].float()
        tok = self.processor.tokenizer
        ids = [tok.convert_tokens_to_ids(o) for o in options]
        return torch.softmax(logits[ids], 0)[0].item()

    @torch.no_grad()
    def answer(self, images, question, max_new_tokens=48):
        """Greedy free-text answer about the images (counts, text reading, short descriptions)."""
        return self._generate([images], question, max_new_tokens)[0]

    @torch.no_grad()
    def _generate(self, rows, question, max_new_tokens):
        """One independent conversation per row. Preserve the single-row processor input."""
        from PIL import Image
        dialogs = []
        for images in rows:
            content = [{"type": "image", "image": Image.open(p).convert("RGB")} for p in images]
            content.append({"type": "text", "text": question})
            dialogs.append([{"role": "user", "content": content}])
        inputs = self.processor.apply_chat_template(
            dialogs[0] if len(rows) == 1 else dialogs, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(self.device)
        if inputs["input_ids"].shape[0] != len(rows):
            raise ValueError("Expected one token sequence per question")
        with _answer_weights(self.model, self.device, self.answer_cache_gib):
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        texts = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        if len(texts) != len(rows):
            raise ValueError("Expected one text answer per question")
        return [s.strip() for s in texts]

    def answer_batch(self, rows, question, max_new_tokens):
        """Use separate calls when the batch is incompatible or needs more memory."""
        try:
            return dict(texts=self._generate(rows, question, max_new_tokens), batch_size=len(rows))
        except torch.cuda.OutOfMemoryError:
            reason = "insufficient GPU memory"
        except ValueError:
            reason = "incompatible batch inputs"
        # Leave the exception scope first to release any tensors in the failed call.
        torch.cuda.empty_cache()
        return dict(texts=[self.answer(row, question, max_new_tokens) for row in rows],
                    batch_size=1, fallback=reason)


def _own(path, suffix):
    """`path` with this process's and thread's name added: a name no other writer or server uses."""
    return f"{path}.{socket.gethostname()}-{os.getpid()}-{threading.get_ident()}.{suffix}"


def _publish(path, text):
    """Write `text` to `path` whole: under a name of this writer's own first, then moved into place."""
    tmp = _own(path, "tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def encode_to_cache(encoder, prompt):
    path = cache_path(prompt)
    if not os.path.exists(path):
        os.makedirs(PROMPT_CACHE, exist_ok=True)
        tmp = _own(path, "tmp")
        torch.save(encoder.encode(prompt), tmp)
        os.replace(tmp, path)
    return path


def load(prompt, timeout=1800):
    """The cached encoding of `prompt`; asks the encoder server for it if missing."""
    path = cache_path(prompt)
    if not os.path.exists(path):
        requests = os.path.join(PROMPT_CACHE, "requests")
        os.makedirs(requests, exist_ok=True)
        _publish(os.path.join(requests, prompt_key(prompt) + ".txt"), prompt)
        deadline = time.time() + timeout
        while not os.path.exists(path):
            if time.time() > deadline:
                raise TimeoutError(f"no encoding for prompt {prompt_key(prompt)} after {timeout}s")
            time.sleep(1.0)
    return torch.load(path, map_location="cpu", weights_only=True)


def token_rows(encoded, phrase, occurrence=None):
    """Text-row indices of `phrase` in the encoded prompt (every occurrence by default,
    or only the n-th). Matching is case-insensitive on characters, then mapped to tokens
    through the tokenizer offsets."""
    text = encoded["prompt"].lower()
    needle = phrase.lower()
    spans, start = [], 0
    while True:
        at = text.find(needle, start)
        if at < 0:
            break
        spans.append((at, at + len(needle)))
        start = at + 1
    if not spans:
        raise ValueError(f"phrase {phrase!r} not in prompt")
    if occurrence is not None:
        spans = [spans[occurrence]]
    offsets = encoded["offsets"].tolist()
    rows = [i for i, (a, b) in enumerate(offsets) if any(a < e and b > s for s, e in spans)]
    return rows


JUDGE_DIR = os.path.join(PROMPT_CACHE, "judge")


def judge(images, question, timeout=1800, options=("Yes", "No")):
    """Ask the encoder server's Qwen3-VL a question about frames (image paths); returns
    dict(p_yes, seconds) with p_yes the probability of options[0]."""
    return judge_many([images], question, timeout, options)[0]


def judge_many(rows, question, timeout=1800, options=("Yes", "No")):
    """Queue ordinary independent judgements before waiting. Preserve the per-row cache and order."""
    return judge_questions(((images, question) for images in rows), timeout, options)


def judge_questions(questions, timeout=1800, options=("Yes", "No")):
    """Publish independent (image paths, question) rows with the ordinary single-row key, all before the first is waited for:
    the encoder answers what waits one after another, so the rows cost their own work and no wait between them."""
    with _timed("encoder_binary") as work:
        os.makedirs(JUDGE_DIR, exist_ok=True)
        keys, asked = [], set()
        for images, question in questions:
            stamped = [(p, os.path.getmtime(p)) for p in images]
            key = hashlib.sha1(json.dumps([stamped, question, list(options)]).encode()).hexdigest()[:16]
            if key not in keys and not os.path.exists(_answer(key + ".json")):
                _publish(os.path.join(JUDGE_DIR, key + ".json"), json.dumps(
                    {"images": images, "question": question, "options": list(options)}))
                asked.add(key)
            keys.append(key)
        deadline = time.monotonic() + timeout
        replies = {key: _awaited(_answer(key + ".json"), deadline, f"no judgement {key} after {timeout}s") for key in keys}
        work += [replies[key].get("seconds", 0.0) for key in asked]
        return [replies[key] for key in keys]


def ask(images, question, max_new_tokens=48, timeout=1800):
    """Free-text answer from the encoder server's Qwen3-VL about frames: dict(text, seconds)."""
    os.makedirs(JUDGE_DIR, exist_ok=True)
    stamped = [(p, os.path.getmtime(p)) for p in images]
    key = hashlib.sha1(json.dumps([stamped, question, max_new_tokens, "ask"]).encode()).hexdigest()[:16]
    return _question(key, ".ask", dict(images=images, question=question, max_new_tokens=max_new_tokens), timeout)


def ask_batch(rows, question, max_new_tokens, timeout=1800):
    """Greedy text can differ in a batch, so cache exactly this ordered group of questions."""
    os.makedirs(JUDGE_DIR, exist_ok=True)
    stamped = [[(p, os.stat(p).st_mtime_ns) for p in images] for images in rows]
    key = hashlib.sha1(json.dumps([stamped, question, max_new_tokens, "batch"]).encode()).hexdigest()[:16]
    return _question(key, ".batch", dict(rows=rows, question=question, max_new_tokens=max_new_tokens), timeout)


def _question(key, suffix, spec, timeout):
    request, answer = os.path.join(JUDGE_DIR, key + suffix), _answer(key + suffix)
    with _timed("encoder_text") as work:
        new = not os.path.exists(answer)
        if new:
            _publish(request, json.dumps(spec))
        reply = _awaited(answer, time.monotonic() + timeout, f"no answer {key} after {timeout}s")
        work += [reply.get("seconds", 0.0)] * new
        return reply


def _awaited(answer, deadline, late):
    """The answer published at `answer`: looked for often at first (a judgement takes a fraction of a second), then less."""
    pause = 0.02
    while not os.path.exists(answer):
        if time.monotonic() > deadline:
            raise TimeoutError(late)
        time.sleep(pause)
        pause = min(0.5, pause * 1.3)
    with open(answer) as f:
        return json.load(f)


@contextlib.contextmanager
def _timed(name):
    """A traced harness call's wait for answers as its stage `name`; of it, the encoder's own work on them as `name`_work. The rest
    is the queue's: other callers' questions, and the time until the server and this process look."""
    from freedirector.harness import timing
    work = []
    with timing.stage(name):
        yield work
    timing.overlap(name + "_work", sum(work))


def _answer(request):
    """Where the answer to a request file name is published."""
    key, kind = request.split(".")[:2]
    return {"txt": os.path.join(PROMPT_CACHE, key + ".pt"), "json": os.path.join(JUDGE_DIR, key + ".answer"),
            "ask": os.path.join(JUDGE_DIR, key + ".text"), "batch": os.path.join(JUDGE_DIR, key + ".texts")}[kind]


def _claimed(directory, suffix):
    """The waiting requests in `directory` that this server takes, one at a time: each is renamed to a
    name of this server's own with the time of the claim (a rename keeps the request's mtime), and
    one another server renamed first (or that is gone) is skipped, as is one answered meanwhile."""
    for name in sorted(f for f in os.listdir(directory) if f.endswith(suffix)):
        claimed = _own(os.path.join(directory, name), f"{time.time():.0f}.claimed")
        try:
            os.rename(os.path.join(directory, name), claimed)
        except FileNotFoundError:
            continue
        if os.path.exists(_answer(name)):
            _release(claimed)
            continue
        yield name, claimed


def _release(claimed):
    try:
        os.remove(claimed)
    except FileNotFoundError:          # taken back as stale while this server answered it
        pass


def _recover(directory):
    """Put stale claims back in the queue: a claim older than STALE_CLAIM_S is renamed back to its
    request, or removed if the request has an answer by now."""
    for name in os.listdir(directory):
        if not name.endswith(".claimed"):
            continue
        path, request = os.path.join(directory, name), ".".join(name.split(".")[:2])
        stamp = name[:-len(".claimed")].rsplit(".", 1)[1]       # no time in an older server's claim name
        try:
            claimed_at = float(stamp) if stamp.isdigit() else os.path.getmtime(path)
            if time.time() - claimed_at < STALE_CLAIM_S:
                continue
            if os.path.exists(_answer(request)):
                os.remove(path)
            else:
                os.rename(path, os.path.join(directory, request))
                print(f"took back the stale claim {name}", flush=True)
        except FileNotFoundError:      # another server took it back, or its server just finished
            pass


def _judgement(encoder, name, claimed):
    try:
        with open(claimed) as f:
            spec = json.load(f)
    except FileNotFoundError:
        return  # Another encoder recovered this claim.
    started = time.time()
    p = encoder.yes_probability(spec["images"], spec["question"], tuple(spec.get("options", ("Yes", "No"))))
    answer = {"p_yes": p, "seconds": time.time() - started}
    _publish(_answer(name), json.dumps(answer))
    _release(claimed)
    print(f"judged {name} p_yes={p:.3f} in {answer['seconds']:.1f}s", flush=True)


def serve_pending(encoder, answer_batch_size=1):
    """Answer the waiting requests once: encodings, judgements, then questions. Returns whether any waited."""
    served = False
    requests = os.path.join(PROMPT_CACHE, "requests")
    os.makedirs(requests, exist_ok=True)
    os.makedirs(JUDGE_DIR, exist_ok=True)
    _recover(requests)
    _recover(JUDGE_DIR)
    for name, claimed in _claimed(requests, ".txt"):
        with open(claimed, encoding="utf-8") as f:
            prompt = f.read()
        served, started = True, time.time()
        path = encode_to_cache(encoder, prompt)
        _release(claimed)
        print(f"encoded {os.path.basename(path)} in {time.time() - started:.1f}s", flush=True)
    pending = _claimed(JUDGE_DIR, ".json")
    for first in pending:
        served, current = True, first
        if (answer_batch_size > 1 and getattr(encoder, "answer_cache_gib", 0)
                and any(f.endswith(".json") for f in os.listdir(JUDGE_DIR))):
            # Claim one at a time, even when sharing a transfer. Peers can take
            # remaining rows and their leases start only when they can run.
            try:
                with _answer_weights(encoder.model, encoder.device, encoder.answer_cache_gib):
                    for current in chain((first,), islice(pending, answer_batch_size - 1)):
                        _judgement(encoder, *current)
                continue
            except torch.cuda.OutOfMemoryError:
                pass  # Retry only the interrupted row with streamed weights.
            torch.cuda.empty_cache()
        _judgement(encoder, *current)
    for name, claimed in _claimed(JUDGE_DIR, ".ask"):
        with open(claimed) as f:
            spec = json.load(f)
        served, started = True, time.time()
        text = encoder.answer(spec["images"], spec["question"], spec.get("max_new_tokens", 48))
        answer = {"text": text, "seconds": time.time() - started}
        _publish(_answer(name), json.dumps(answer))
        _release(claimed)
        print(f"answered {name} in {time.time() - started:.1f}s: {text[:60]!r}", flush=True)
    for name, claimed in _claimed(JUDGE_DIR, ".batch"):
        with open(claimed) as f:
            spec = json.load(f)
        served, started = True, time.time()
        rows = spec["rows"]
        if 1 < len(rows) <= answer_batch_size:
            answer = encoder.answer_batch(rows, spec["question"], spec["max_new_tokens"])
        else:
            # A smaller encoder may have replaced a larger one while the request was queued.
            answer = dict(texts=[encoder.answer(row, spec["question"], spec["max_new_tokens"]) for row in rows],
                          batch_size=1, fallback="encoder batch limit")
        answer["seconds"] = time.time() - started
        _publish(_answer(name), json.dumps(answer))
        _release(claimed)
        print(f"answered {name} ({len(rows)} rows) in {answer['seconds']:.1f}s", flush=True)
    return served


BUSY_S, BUSY_POLL = 5.0, 0.1        # an edit's questions follow one another: looked for this often until none came for BUSY_S


def serve(gpu=None, name=None, max_memory_gib=None, poll=0.5, answer_cache_gib=0, answer_batch_size=1):
    """Answer requests until stopped (SIGTERM, or freedirector down's stop file); runs/servers/encoder_<name>.json
    says it runs."""
    from freedirector.runtime import gpu_select, servers
    if answer_batch_size < 1:
        raise ValueError("answer_batch_size must be positive")
    state = servers.State("encoder", name or f"{socket.gethostname()}-{os.getpid()}", cache=PROMPT_CACHE)
    try:
        devices = gpu_select.bind(gpu)
        gpus, _ = gpu_select.inventory()
        state.set(devices=[str(d) for d in devices], gpus=[gpus[d.index]["id"] for d in devices])
        encoder = Encoder(devices=devices, max_memory_gib=max_memory_gib, answer_cache_gib=answer_cache_gib)
        used = {str(d): round(torch.cuda.memory_reserved(d) / 2 ** 30, 2) for d in devices}
        state.set(state="ready", loaded_gib=used, answer_cache_gib=answer_cache_gib, answer_batch_size=answer_batch_size,
                  judgement_group_size=answer_batch_size if answer_cache_gib else 1)
        print(f"encoder ready on {encoder.device} (GiB per device: {used})", flush=True)
        last = time.monotonic()
        while not state.stop_requested():
            if serve_pending(encoder, answer_batch_size):
                last = time.monotonic()
            time.sleep(min(poll, BUSY_POLL) if time.monotonic() - last < BUSY_S else poll)
        print("encoder stopped", flush=True)
    finally:
        state.close()


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m freedirector.prompts", description="The encoder server: prompt encodings "
                                "and Qwen3-VL answers for the workers and the harness.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="load the encoder and answer requests")
    s.add_argument("--gpu", help="its GPUs, indices or IDs as freedirector doctor lists them (default every visible GPU; the "
                   "model is spread evenly over them, leaving 6 GiB of each free)")
    s.add_argument("--name", help="its state file's name (default <host>-<pid>)")
    s.add_argument("--max-memory-gib", type=int, help="use at most this many GiB of each GPU; the layers that do not "
                   "fit stay in host memory, moved to the GPU for each forward (the same weights, slower)")
    s.add_argument("--answer-cache-gib", type=int, default=0,
                   help="allow this many additional GiB for offloaded weights during text answers or grouped checks, "
                        "on one capped GPU with no concurrent renders (default 0)")
    s.add_argument("--answer-batch-size", type=int, default=1,
                   help="independent text answers per generation or binary requests per weight transfer (default 1). "
                        "Parallel text answers use additional memory and can change the decoded wording.")
    a = p.parse_args(argv)
    serve(a.gpu, a.name, a.max_memory_gib, answer_cache_gib=a.answer_cache_gib, answer_batch_size=a.answer_batch_size)


if __name__ == "__main__":
    main()
