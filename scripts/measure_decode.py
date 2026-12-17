"""Replay the short MoE prompts against one fresh local llama-server."""

import argparse
import hashlib
import json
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


def run(profile, post):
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
    for name, ids, count in (("setup", warm, setup), ("first", prompt, 256), ("second", prompt, 256)):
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
    return dict(profile=profile, requests=rows,
                decode_tok_s=510000 / sum(row["predicted_ms"] for row in rows[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROMPTS)
    parser.add_argument("--port", type=int, default=19931)
    args = parser.parse_args()

    def post(path, **body):
        req = urllib.request.Request(f"http://127.0.0.1:{args.port}{path}",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as response:
            return json.load(response)

    print(json.dumps(run(args.profile, post), indent=2))


if __name__ == "__main__":
    main()
