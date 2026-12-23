"""Shenzhen: prior knowledge written into the prompt, with image descriptions in place of the images.

    uv run python scripts/shenzhen_text_prior.py plan     # count the requests; nothing is sent
    uv run python scripts/shenzhen_text_prior.py probe    # one request, to see that the endpoint answers
    uv run python scripts/shenzhen_text_prior.py run      # all requests; safe to stop and start again

Ma and Kwan (2026) write the descriptions and human ratings of similar rated images into the prompt.
The Shenzhen images are no longer available, so the model cannot look at them. Their data package
has a text description of every image (data/shenzhen/image_descriptions.csv). Here the model reads
that description instead of the image. Two settings differ in one thing only:

- ``no_prior``: the prompt and the description of the image to rate;
- ``prior``:    the same, plus the descriptions and the four human ratings of the 10 most similar
                rated images.

So the difference between the two is what the prior knowledge adds. The design was fixed before
any result was seen:

- model ``gpt-6-luna`` (as for Milan); prompt tasks/prompts/prs11.txt with one change, "image"
  becomes "image that is given as a text description";
- similar images by cosine similarity of the published CLIP image vectors;
- the description of the image to rate carries no rating, and the whole city block of the image
  is left out of the search, so its own rating and those of its neighbours never reach its prompt;
- when block h is held out, the prompt of a training image must not hold a rating from block h
  either. Every image is therefore scored once for every held-out block: the search leaves out its
  own block and block h. Two searches that return the same images give the same prompt, which is
  sent once (the cache key is a hash of the whole prompt);
- k = 5 and k = 20 are run once each (own block left out) as a check.

Requests: 465 without prior, 465 x 5 with k = 10, 465 x 2 for the check, less the repeated prompts.
At most 6 requests run at a time. The key is read from the environment or from the file named by
--env-file (default: .env); it is not printed or stored.
Outputs: data/shenzhen/vlm_scores_from_descriptions.csv and docs/results/text_prior_run_record.json.
The tables and intervals are made from the stored scores by scripts/shenzhen_tables.py.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from pyrestore.benchmark import cosine_similarity, longitude_blocks, most_similar
from pyrestore.cache import Cache
from pyrestore.vlm import load_task, parse_response, similar_places_text, template_text

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data" / "shenzhen", ROOT / "docs" / "results"
CACHE_DB, USAGE_LOG = ROOT / "cache" / "shenzhen_text_prior.sqlite", ROOT / "cache" / "shenzhen_text_prior_usage.jsonl"

MODEL, K, K_CHECK, WORKERS = "gpt-6-luna", 10, (5, 20), 6
MAX_COMPLETION_TOKENS, ATTEMPTS, TIMEOUT_S = 800, 4, 120
TASK_ID = "restorative_quality_prs11_text"
DIMENSIONS = {"being_away": "Being-away", "coherence": "Coherence", "scope": "Scope", "fascination": "Fascination"}
IMAGE_WORDS = "quality of an urban street-view image,"
TEXT_WORDS = "quality of an urban street-view image that is given as a text description,"
PRICE_USD_PER_MTOK = (0.10, 0.50)      # list price of gpt-6-luna, input and output, as in scripts/milan_04_vlm.py


def load() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The 465 images with description and human ratings, their blocks and their similarity matrix."""
    table = (pd.read_csv(DATA / "manifest.csv")[["capture_id", "lon"]]
             .merge(pd.read_csv(DATA / "image_descriptions.csv"), on="capture_id", validate="one_to_one")
             .merge(pd.read_csv(DATA / "reference.csv"), on="capture_id", validate="one_to_one"))
    assert len(table) == 465
    stored = np.load(DATA / "clip_image_vectors.npz", allow_pickle=False)
    order = pd.Series(np.arange(len(stored["capture_id"])), index=stored["capture_id"])
    similarity = cosine_similarity(stored["vector"][order.loc[table["capture_id"]].to_numpy()])
    return table, longitude_blocks(table["lon"], 5), similarity


def base_prompt() -> str:
    """The PRS-11 prompt with the one change that says a description is given, not an image."""
    text = template_text(load_task(ROOT / "tasks" / "prs11.yaml"))
    assert text.count(IMAGE_WORDS) == 1
    return text.replace(IMAGE_WORDS, TEXT_WORDS).rstrip()


def similar_places(table: pd.DataFrame, blocks: np.ndarray, similarity: np.ndarray, image: int, k: int,
                   held_out: int) -> list[dict]:
    """The k most similar rated images outside the block of ``image`` and outside the held-out block."""
    rows = most_similar(similarity, blocks, image, k, exclude_blocks=[held_out])
    assert image not in rows and not np.isin(blocks[rows], [blocks[image], held_out]).any()
    return [{"description": table["description"].iat[row],
             "ratings": {name: float(table[column].iat[row]) for name, column in DIMENSIONS.items()}}
            for row in rows]


def build_prompt(base: str, description: str, places: list[dict] | None = None) -> str:
    """Prompt, then the similar places if there are any, then the description of the image to rate."""
    parts = [base] + ([similar_places_text(places)] if places else [])
    return "\n\n".join(parts + [f"Description of the image to rate: {description}"])


def jobs(table: pd.DataFrame, blocks: np.ndarray, similarity: np.ndarray) -> pd.DataFrame:
    """One row per score that is needed, with its prompt."""
    base = base_prompt()
    rows = []
    for image in range(len(table)):
        own, description = int(blocks[image]), table["description"].iat[image]
        wanted = [("no_prior", 0, own)] + [("prior", K, int(h)) for h in np.unique(blocks)] + \
                 [("prior", k, own) for k in K_CHECK]
        for setting, k, held_out in wanted:
            places = similar_places(table, blocks, similarity, image, k, held_out) if k else None
            prompt = build_prompt(base, description, places)
            rows.append({"capture_id": table["capture_id"].iat[image], "block": own, "setting": setting, "k": k,
                         "held_out_block": held_out, "prompt": prompt,
                         "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16]})
    return pd.DataFrame(rows)


def settings_hash() -> str:
    contract = {"model": MODEL, "max_completion_tokens": MAX_COMPLETION_TOKENS, "temperature": None}
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:16]


def request(client, task: dict, prompt: str) -> tuple[dict | None, str, list[dict]]:
    """Send one prompt; return the checked reply (or None), the raw text or last error, and the usage of every try."""
    usage, last = [], ""
    for attempt in range(ATTEMPTS):
        started = time.perf_counter()
        entry = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": MODEL}
        try:
            reply = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}],
                                                   max_completion_tokens=MAX_COMPLETION_TOKENS)
            used = getattr(reply, "usage", None)
            entry.update(seconds=round(time.perf_counter() - started, 2),
                         prompt_tokens=getattr(used, "prompt_tokens", None),
                         completion_tokens=getattr(used, "completion_tokens", None))
            content = reply.choices[0].message.content
            response = parse_response(content, task)
            usage.append({**entry, "ok": True})
            return response, content, usage
        except Exception as exc:  # noqa: BLE001 - every failure is retried, then reported
            last = f"{type(exc).__name__}: {str(exc)[:160]}"
            usage.append({**entry, "ok": False, "seconds": round(time.perf_counter() - started, 2), "error": last})
            time.sleep(2 ** attempt)
    return None, last, usage


def send(todo: pd.DataFrame, cache: Cache, task: dict, env_file: Path) -> int:
    """Send every prompt of ``todo`` that is not in the cache yet; return how many failed."""
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(env_file)
    import os

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=TIMEOUT_S, max_retries=0,
                    base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    unique = todo.drop_duplicates("prompt_sha256")
    missing = [(row.prompt_sha256, row.prompt) for row in unique.itertuples()
               if cache.get(f"text:{row.prompt_sha256}", TASK_ID, MODEL, settings_hash()) is None]
    print(f"{len(todo)} scores, {len(unique)} different prompts, {len(missing)} not in the cache", flush=True)
    failed, started = 0, time.perf_counter()
    USAGE_LOG.parent.mkdir(exist_ok=True)
    with ThreadPoolExecutor(WORKERS) as pool, open(USAGE_LOG, "a") as log:
        futures = {pool.submit(request, client, task, prompt): sha for sha, prompt in missing}
        for done, future in enumerate(as_completed(futures), start=1):
            response, raw, usage = future.result()
            for entry in usage:
                log.write(json.dumps({**entry, "prompt_sha256": futures[future]}) + "\n")
            log.flush()
            if response is None:
                failed += 1
                print("failed:", futures[future], raw, flush=True)
            else:                                           # the cache is written from this thread only
                cache.put(f"text:{futures[future]}", TASK_ID, MODEL, settings_hash(), response, raw)
            if done % 100 == 0 or done == len(missing):
                print(f"{done}/{len(missing)} replies, {failed} failed, {time.perf_counter() - started:.0f} s", flush=True)
    return failed


def write_outputs(plan: pd.DataFrame, cache: Cache) -> None:
    """The stored scores of every job, and a record of the run."""
    replies = {sha: cache.get(f"text:{sha}", TASK_ID, MODEL, settings_hash()) for sha in plan["prompt_sha256"].unique()}
    missing = [sha for sha, reply in replies.items() if reply is None]
    if missing:
        raise SystemExit(f"{len(missing)} prompts have no reply yet; run again")
    scores = plan.drop(columns="prompt")
    for name in DIMENSIONS:
        scores[name] = [replies[sha][name] for sha in scores["prompt_sha256"]]
    scores.to_csv(DATA / "vlm_scores_from_descriptions.csv", index=False)

    usage = pd.DataFrame([json.loads(line) for line in open(USAGE_LOG)]) if USAGE_LOG.exists() else pd.DataFrame()
    ok = usage[usage["ok"]] if len(usage) else usage
    price_in, price_out = PRICE_USD_PER_MTOK
    with_prior = plan[(plan["setting"] == "prior") & (plan["k"] == K)]
    record = {
        "model": MODEL, "task_id": TASK_ID, "prompt_file": "tasks/prompts/prs11.txt",
        "prompt_change": [IMAGE_WORDS, TEXT_WORDS],
        "temperature": "not sent", "max_completion_tokens": MAX_COMPLETION_TOKENS, "settings_hash": settings_hash(),
        "similar_images_k": K, "similar_images_k_check": list(K_CHECK), "workers": WORKERS,
        "images": int(plan["capture_id"].nunique()), "scores": int(len(plan)),
        "different_prompts": int(plan["prompt_sha256"].nunique()),
        "scores_with_prior_k10": int(len(with_prior)),
        "different_prompts_with_prior_k10": int(with_prior["prompt_sha256"].nunique()),
        "requests_sent": int(len(usage)), "requests_failed_or_rejected": int(len(usage) - len(ok)),
        "prompt_tokens": int(ok["prompt_tokens"].sum()) if len(ok) else 0,
        "completion_tokens": int(ok["completion_tokens"].sum()) if len(ok) else 0,
        "usd_list_price": round(float(ok["prompt_tokens"].sum() * price_in / 1e6
                                      + ok["completion_tokens"].sum() * price_out / 1e6), 4) if len(ok) else 0.0,
        "list_price_usd_per_mtok_in_out": list(PRICE_USD_PER_MTOK),
        "request_seconds_summed": round(float(usage["seconds"].sum()), 1) if len(usage) else 0.0,
        "first_request_utc": usage["utc"].min() if len(usage) else None,
        "last_request_utc": usage["utc"].max() if len(usage) else None,
    }
    (RESULTS / "text_prior_run_record.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    print(json.dumps(record, indent=1, ensure_ascii=False))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "plan"
    env_file = Path(sys.argv[sys.argv.index("--env-file") + 1]).expanduser() if "--env-file" in sys.argv else ROOT / ".env"
    table, blocks, similarity = load()
    plan = jobs(table, blocks, similarity)
    print(plan.groupby(["setting", "k"]).agg(scores=("prompt", "size"), prompts=("prompt_sha256", "nunique"),
                                             characters=("prompt", lambda p: int(p.str.len().mean()))))
    print("different prompts in all:", plan["prompt_sha256"].nunique())
    if mode == "plan":
        return
    task = load_task(ROOT / "tasks" / "prs11.yaml")
    with Cache(str(CACHE_DB)) as cache:
        if mode == "probe":
            raise SystemExit(send(plan.head(1), cache, task, env_file))
        if mode != "run":
            raise SystemExit("usage: shenzhen_text_prior.py plan | probe | run [--env-file PATH]")
        failed = send(plan, cache, task, env_file)
        if failed:
            raise SystemExit(f"{failed} prompts got no valid reply; run again to retry them")
        write_outputs(plan, cache)


if __name__ == "__main__":
    main()
