"""Zero-shot and 5-shot star-rating baseline with a local model served by llama-server.

Runs over the fixed 1,000-review Yelp test subset through llama-server's OpenAI-compatible
endpoint and writes results/main/prompted_<mode>.json (same shape evaluate.py uses, plus the
per-review predictions, the exact prompt text and the server's speed counters). Replies with no
digit 1-5 count as wrong (prediction -1) and are reported as the unparseable share. Stops early
when --cap-minutes is reached and reports how many reviews were completed.

  python experiments/prompted_baseline.py --server-url http://127.0.0.1:8080 \
      --model-file <gguf path> --server-flags "<flags used>" --cap-minutes 45
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import evaluate as ev  # noqa: E402
import yelp_data  # noqa: E402
from yelp_metrics import metrics_from_predictions, parse_stars  # noqa: E402

SYSTEM = ("You rate Yelp reviews. Reply with a single digit from 1 to 5 (1 = worst, 5 = best) "
          "and nothing else.")
MAX_CHARS = 2000
SHOT_CHARS = (200, 700)
SHOT_SEED = 5
MAX_TOKENS = 8


def pick_examples(train) -> list[tuple[str, int]]:
    """One short-to-medium training review per star, fixed seed."""
    rng = np.random.default_rng(SHOT_SEED)
    labels = np.array(train["label"])
    shots = []
    for star in range(5):
        pool = [int(i) for i in np.flatnonzero(labels == star)
                if SHOT_CHARS[0] <= len(train[int(i)]["text"]) <= SHOT_CHARS[1]]
        i = int(rng.choice(pool))
        shots.append((train[i]["text"], star))
    return shots


def parse(reply: str) -> int:
    """Label 0-4 from a reply, or -1 when it has no digit 1-5."""
    stars = parse_stars(reply)
    return -1 if stars is None else stars - 1


def chat(url: str, messages: list[dict]) -> dict:
    body = {"messages": messages, "temperature": 0, "max_tokens": MAX_TOKENS,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server-url", default="http://127.0.0.1:8080")
    p.add_argument("--model-file", required=True)
    p.add_argument("--server-flags", required=True, help="recorded verbatim in the results")
    p.add_argument("--cap-minutes", type=float, default=45, help="total time budget for both modes")
    p.add_argument("--limit", type=int, default=0, help="score only the first N reviews (smoke test)")
    p.add_argument("--modes", default="zeroshot,fewshot")
    p.add_argument("--out-suffix", default="")
    args = p.parse_args()

    splits = yelp_data.load_splits()
    test = splits["test_1000"]
    texts, labels = test["text"], np.array(test["label"])
    if args.limit:
        texts, labels = texts[:args.limit], labels[:args.limit]
    shots = pick_examples(splits["train_10000"])
    shot_messages = []
    for text, star in shots:
        shot_messages += [{"role": "user", "content": f"Review:\n{text[:MAX_CHARS]}"},
                          {"role": "assistant", "content": str(star + 1)}]
    model_file = Path(args.model_file)
    deadline = time.time() + 60 * args.cap_minutes

    for mode in args.modes.split(","):
        prefix = shot_messages if mode == "fewshot" else []
        preds, replies, ms, prefill, decode, reasoning_seen = [], [], [], [], [], 0
        for text in texts:
            if time.time() > deadline:
                break
            messages = [{"role": "system", "content": SYSTEM}, *prefix,
                        {"role": "user", "content": f"Review:\n{text[:MAX_CHARS]}"}]
            t = time.perf_counter()
            r = chat(args.server_url, messages)
            ms.append(1000 * (time.perf_counter() - t))
            msg = r["choices"][0]["message"]
            reasoning_seen += bool(msg.get("reasoning_content"))
            reply = msg.get("content") or ""
            replies.append(reply)
            preds.append(parse(reply))
            timings = r.get("timings", {})
            prefill.append(timings.get("prompt_per_second"))
            decode.append(timings.get("predicted_per_second"))
        n = len(preds)
        preds = np.array(preds)
        valid = lambda xs: [x for x in xs if x]  # noqa: E731
        out = {"name": f"prompted_{mode}{args.out_suffix}", "kind": "prompted", "mode": mode,
               "model_file": model_file.name, "model_file_size_mb": model_file.stat().st_size / 2**20,
               "server_flags": args.server_flags, "context_tokens": 4096, "max_tokens": MAX_TOKENS,
               "temperature": 0, "enable_thinking": False, "review_truncation_chars": MAX_CHARS,
               "params": None, "checkpoint_size_mb": model_file.stat().st_size / 2**20,
               "completed_reviews": n, "requested_reviews": len(texts),
               "reasoning_content_seen": reasoning_seen,
               "unparseable_count": int(np.sum(preds == -1)),
               "unparseable_share": float(np.mean(preds == -1)),
               "median_ms_per_review": statistics.median(ms),
               "ms_per_review_batch32": statistics.median(ms),
               "prefill_tokens_per_second_median": statistics.median(valid(prefill)) if valid(prefill) else None,
               "decode_tokens_per_second_median": statistics.median(valid(decode)) if valid(decode) else None,
               "prompt": {"system": SYSTEM, "user_template": "Review:\n{review[:2000]}",
                          "few_shot_examples": [{"stars": s + 1, "review": t[:MAX_CHARS]} for t, s in shots]
                          if prefix else []},
               "sets": {"yelp_test_1000": metrics_from_predictions(preds, labels[:n])},
               "per_review": [{"true": int(l) + 1, "pred": int(q) + 1 if q >= 0 else None, "reply": rp}
                              for l, q, rp in zip(labels[:n], preds, replies)]}
        (ev.RESULTS_DIR / f"prompted_{mode}{args.out_suffix}.json").write_text(json.dumps(out, indent=2))
        ev.plot_confusions(out["name"], out)
        m = out["sets"]["yelp_test_1000"]
        print(f"[{mode}] n={n} acc={m['accuracy']:.3f} f1={m['macro_f1']:.3f} off1={m['off_by_one_accuracy']:.3f} "
              f"unparseable={out['unparseable_count']} median_ms={out['median_ms_per_review']:.0f} "
              f"reasoning={reasoning_seen}", flush=True)


if __name__ == "__main__":
    main()
