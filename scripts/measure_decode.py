"""Replay the MoE prompts against one fresh local llama-server."""

import argparse
import hashlib
import json
import random
import urllib.error
import urllib.request


SYSTEM = "Write clear, detailed technical explanations in English."
TOPIC = (
    "Write an extended technical tutorial about CPU caches, RAM, VRAM, and NVMe storage "
    "during autoregressive inference for mixture-of-experts language models. Explain "
    "locality, cache eviction, bandwidth, latency, and practical examples. Continue "
    "developing the explanation until the token limit."
)
PROMPTS = {
    "qwen": (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{TOPIC}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ),
    "ds4": f"<｜begin▁of▁sentence｜>{SYSTEM}<｜User｜>{TOPIC}<｜Assistant｜></think>",
    "other": (
        "Write a detailed technical explanation of CPU caches, RAM, VRAM and SSD storage "
        "in a mixture of experts inference engine. Include practical examples and reasons "
        "why performance varies. Continue until the token limit.\n\nAnswer:"
    ),
}
COUNT = "Write the integers from 1 to 20 in order, separated by commas.\nAnswer: 1, 2,"


def digest(tokens):
    return hashlib.sha256(b"".join(t.to_bytes(4, "little") for t in tokens)).hexdigest()


def run(profile, post, pilot=False):
    def tokenize(text):
        return post("/tokenize", content=text, add_special=False, parse_special=True)["tokens"]

    if profile == "other":
        chat = post("/apply-template", messages=[{"role": "user", "content": PROMPTS[profile]}],
                    chat_template_kwargs={"enable_thinking": False})
        prompt = post("/tokenize", content=chat["prompt"], add_special=True, parse_special=True)["tokens"]
    else:
        prompt = tokenize(PROMPTS[profile])
    warm = tokenize(COUNT) if profile == "ds4" else prompt
    setup = {"qwen": 257, "ds4": 24, "other": 65}[profile]
    rows = []
    measured = [("first", prompt, 128)] if pilot else [("first", prompt, 256), ("second", prompt, 256)]
    for name, ids, count in [("setup", warm, setup), *measured]:
        response = post("/completion", prompt=ids, n_predict=count, temperature=0, top_k=1,
                        seed=42, cache_prompt=False, ignore_eos=True, return_tokens=True, stream=False)
        timing = response["timings"]
        tokens = response["tokens"]
        if (len(tokens) != count or response.get("truncated") or not response["content"].strip()
                or response["stop_type"] != "limit" or timing["predicted_ms"] <= 0):
            raise ValueError(f"{name} returned an incomplete response")
        rows.append(dict(request=name, inputs=len(ids), prompt_hash=digest(ids),
                         outputs=len(tokens), output_hash=digest(tokens),
                         prompt_ms=timing["prompt_ms"], predicted_ms=timing["predicted_ms"],
                         tok_s=(count - 1) * 1000 / timing["predicted_ms"]))
    intervals = sum(row["outputs"] - 1 for row in rows[1:])
    return dict(profile=profile, requests=rows,
                decode_tok_s=1000 * intervals / sum(row["predicted_ms"] for row in rows[1:]))


def context_requests(size, tokenize):
    """Keep the priority record fixed while extending the prefix."""
    long = size == 262144
    lengths = [8192, 32768, 65536, 131072, 196608, 261120] if long else [3584]
    short = tokenize(PROMPTS["qwen"])
    yield "setup", short, 257, False
    header = ("You are checking a warehouse database export. Read the rows and keep the code "
              "from the SEA KITE priority record.\n" if long else
              "Read the inventory records. One record has the label SEA KITE. Remember its numeric code.\n")
    start = tokenize(header)
    end = tokenize("\nQuestion: Which four-digit code belongs to SEA KITE? Return the code only.\nAnswer: ")
    target = tokenize("\nPriority inventory record: SEA KITE. The code for SEA KITE is 7439.\n")
    rng = random.Random(301)
    rows = lengths[-1] // 14 + 4 if long else lengths[-1] // 12 + 5
    items = tokenize("".join(
        f"Shelf {i}: lot {rng.randrange(1000,9999)} contains {rng.randrange(2,98)} "
        f"blue or green items in box {i % 166}.\n" for i in range(rows)))
    spare = lengths[0] - len(start) - len(end) - len(target)
    cut = (lengths[0] if long else spare) // 4
    context = start + items[:cut] + target + items[cut:]
    for length in lengths:
        prompt = context[:length - len(end)] + end
        if len(prompt) != length:
            raise ValueError("Insufficient input for the requested length")
        yield f"recall-{length}", prompt, 128 if long else 48, True
    follow = prompt[:-2] + tokenize(" Quote the code of SEA KITE now.\nCode: ")
    yield "reuse", follow, 64 if long else 32, True
    yield "oversize", prompt + [tokenize(COUNT)[-1]] * (size + 8 - length), 8, True
    yield "recovery", short, 256, False
    if not long:
        yield "continuous", short, 1536, False


def context_results(size, post):
    def tokenize(text):
        return post("/tokenize", content=text, add_special=False, parse_special=True)["tokens"]

    for name, ids, count, cache in context_requests(size, tokenize):
        row = dict(request=name, inputs=len(ids), prompt_hash=digest(ids))
        try:
            response = post("/completion", prompt=ids, n_predict=count, temperature=0, top_k=1,
                            seed=42, cache_prompt=cache, ignore_eos=True, return_tokens=True, stream=False)
        except urllib.error.HTTPError as error:
            if name != "oversize" or error.code not in (400, 413, 422):
                raise
            yield dict(row, http=error.code, reason=error.read().decode(errors="replace")[:300])
            continue
        tokens = response["tokens"]
        row.update(outputs=len(tokens), requested=count, output_hash=digest(tokens),
                   stop=response.get("stop_type"), truncated=response.get("truncated"),
                   timings=response["timings"])
        if name.startswith("recall-") or name == "reuse":
            row["first_text"] = response["content"][:80]
            row["contains_code"] = "7439" in response["content"]
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROMPTS)
    parser.add_argument("--port", type=int, default=19931)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="One 128-token sample after setup")
    mode.add_argument("--context", type=int, choices=(4096, 262144),
                      help="Replay the Qwen context exercise on a server with this slot size")
    args = parser.parse_args()
    if args.context and args.profile != "qwen":
        parser.error("--context uses the Qwen prompt")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(path, **body):
        req = urllib.request.Request(f"http://127.0.0.1:{args.port}{path}",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with opener.open(req) as response:
            return json.load(response)

    if args.context:
        for result in context_results(args.context, post):
            print(json.dumps(result), flush=True)
    else:
        print(json.dumps(run(args.profile, post, args.pilot), indent=2))


if __name__ == "__main__":
    main()
