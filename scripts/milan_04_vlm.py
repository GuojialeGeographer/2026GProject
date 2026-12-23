"""Milan demo, step 4: VLM scoring with the unchanged PRS-11 prompt (tasks/prs11.yaml).

    uv run python scripts/milan_04_vlm.py trial            # 3 photos per candidate model
    uv run python scripts/milan_04_vlm.py full  <model>    # all photos + 10 repeats

Needs OPENAI_API_KEY (and OPENAI_BASE_URL for another OpenAI-compatible endpoint) in .env.
Only the open-licence Milan photos are sent. Every request's token usage is logged so the cost
can be reported. Replies are cached in cache/, so a second run only repeats the 10 stability
requests.
List prices (USD per million tokens, retrieved 2026-12-22):
  gpt-6-luna        input 0.10, output 0.50   https://developers.openai.com/api/docs/pricing
  claude-haiku-5-5  input 0.10, output 0.50   https://platform.claude.com/docs/en/about-claude/pricing
Runtime: trial about 1 minute, full run about 5-10 minutes.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
MILAN, WORK, RESULTS = REPO / "data" / "milan", REPO / "outputs" / "milan_work", REPO / "docs" / "results"
ENV = REPO / ".env"
PRICES = {"gpt-6-luna": (0.10, 0.50), "claude-haiku-5-5": (0.10, 0.50)}
CANDIDATES = ["gpt-6-luna", "claude-haiku-5-5"]
USAGE: list[dict] = []
FIELDS = ["vlm_being_away", "vlm_coherence", "vlm_scope", "vlm_fascination", "vlm_restorative_average"]


def install_usage_logger() -> None:
    """Record the token usage of every chat-completion call made through the OpenAI client."""
    import openai

    original = openai.OpenAI

    class LoggedOpenAI(original):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            create = self.chat.completions.create

            def logged_create(**kw):
                started = time.perf_counter()
                entry = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": kw.get("model"),
                         "sent_parameters": sorted(k for k in kw if k != "messages")}
                try:
                    response = create(**kw)
                except Exception as exc:
                    USAGE.append({**entry, "ok": False, "error": str(exc)[:200], "seconds": round(time.perf_counter() - started, 2)})
                    raise
                usage = getattr(response, "usage", None)
                USAGE.append({**entry, "ok": True, "seconds": round(time.perf_counter() - started, 2),
                              "prompt_tokens": getattr(usage, "prompt_tokens", None),
                              "completion_tokens": getattr(usage, "completion_tokens", None),
                              "total_tokens": getattr(usage, "total_tokens", None)})
                return response

            self.chat.completions.create = logged_create

    openai.OpenAI = LoggedOpenAI


def config_for(model: str, cache_name: str) -> dict:
    from pyrestore import load_config

    (REPO / "cache").mkdir(exist_ok=True)
    return load_config(str(REPO / "config" / "milan.yaml"), overrides={
        "vlm": {"model": model, "offline": False, "allow_remote_images": True,
                "cache_db": str(REPO / "cache" / cache_name)}})


def cost(rows: list[dict]) -> float:
    total = 0.0
    for row in rows:
        if row.get("ok") and row.get("prompt_tokens") is not None:
            price_in, price_out = PRICES[row["model"]]
            total += row["prompt_tokens"] * price_in / 1e6 + (row["completion_tokens"] or 0) * price_out / 1e6
    return total


def save_usage(stage: str) -> None:
    path = WORK / "vlm_usage.csv"
    new = pd.DataFrame([{**row, "stage": stage, "sent_parameters": " ".join(row["sent_parameters"])} for row in USAGE])
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)


def trial() -> None:
    from pyrestore import load_manifest, load_task
    from pyrestore.vlm import score_vlm_batch

    task = load_task(str(REPO / "tasks" / "prs11.yaml"))
    manifest = load_manifest(MILAN / "manifest.csv").iloc[[0, 20, 40]]
    n_total = len(pd.read_csv(MILAN / "manifest.csv"))
    summary = []
    for model in CANDIDATES:
        before = len(USAGE)
        cfg = config_for(model, f"trial_{model}.sqlite")
        scores = score_vlm_batch(manifest, task, cfg)
        calls = USAGE[before:]
        ok_calls = [c for c in calls if c.get("ok")]
        per_photo = cost(calls) / max(len(manifest), 1)
        summary.append({
            "model": model, "photos": len(manifest), "valid_json": int(scores["vlm_status"].eq("ok").sum()),
            "requests": len(calls), "failed_requests": len(calls) - len(ok_calls),
            "mean_prompt_tokens": pd.Series([c["prompt_tokens"] for c in ok_calls]).mean(),
            "mean_completion_tokens": pd.Series([c["completion_tokens"] for c in ok_calls]).mean(),
            "mean_seconds": pd.Series([c["seconds"] for c in ok_calls]).mean(),
            "usd_per_photo_list_price": per_photo,
            "usd_estimate_full_run": per_photo * (n_total + 10),
            "errors": "; ".join(sorted({str(e)[:120] for e in scores["vlm_error"].dropna() if str(e)})),
            "scores_first_photo": scores.iloc[0][[f for f in FIELDS if f in scores.columns]].to_dict()
            if scores["vlm_status"].iloc[0] == "ok" else None,
        })
    save_usage("trial")
    table = pd.DataFrame(summary)
    table.drop(columns="scores_first_photo").round(6).to_csv(RESULTS / "milan_vlm_trial.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.drop(columns=["errors", "scores_first_photo"]).round(6).to_string(index=False))
    for row in summary:
        print(row["model"], "| errors:", row["errors"] or "none", "| first photo:", row["scores_first_photo"])


def full(model: str) -> None:
    from pyrestore import load_manifest, load_task, run_task
    from pyrestore.vlm import request_hash, score_vlm_batch, task_prompt_hash

    task_path = str(REPO / "tasks" / "prs11.yaml")
    task = load_task(task_path)
    cfg = config_for(model, f"milan_{model}.sqlite")
    started = time.perf_counter()
    result = run_task(str(MILAN / "manifest.csv"), task_path, cfg, out_dir=str(REPO / "outputs" / "milan_scoring"), make_map=False)
    first_pass_requests = list(USAGE)
    scores = result["vlm_scores"]
    scores.to_csv(MILAN / "vlm_scores.csv", index=False)

    # Second scoring of 10 photos (every sixth photo), with a separate empty cache, to see stability.
    before = len(USAGE)
    repeat_manifest = load_manifest(MILAN / "manifest.csv").iloc[::6].head(10)
    repeat_cfg = config_for(model, f"repeat_{model}_{int(time.time())}.sqlite")
    second = score_vlm_batch(repeat_manifest, task, repeat_cfg)
    repeat_requests = USAGE[before:]
    both = scores.merge(second, on="capture_id", suffixes=("_first", "_second"))
    repeat_rows = []
    for field in FIELDS:
        a, b = both[f"{field}_first"].astype(float), both[f"{field}_second"].astype(float)
        repeat_rows.append({"field": field, "n": len(both), "mean_abs_difference": (a - b).abs().mean(),
                            "max_abs_difference": (a - b).abs().max(), "pearson_r": a.corr(b),
                            "identical_values": int((a == b).sum())})
    repeat = pd.DataFrame(repeat_rows)
    repeat.round(4).to_csv(RESULTS / "milan_vlm_repeat_10_photos.csv", index=False)
    both[["capture_id"] + [f"{f}_{s}" for f in FIELDS for s in ("first", "second")]].to_csv(
        RESULTS / "milan_vlm_repeat_10_photos_values.csv", index=False)

    save_usage("full")
    record = {
        "model": model, "provider_id": cfg["vlm"]["provider_id"], "task_id": task["id"], "task_version": task["version"],
        "prompt_file": "tasks/prompts/prs11.txt (unchanged)", "task_prompt_hash": task_prompt_hash(task),
        "request_hash": request_hash(task, cfg), "temperature": "not sent (task sets temperature: null; provider default applies)",
        "max_completion_tokens": cfg["vlm"]["max_completion_tokens"], "max_image_px": cfg["vlm"]["max_image_px"],
        "jpeg_quality": cfg["vlm"]["jpeg_quality"], "max_retries": cfg["vlm"]["max_retries"],
        "photos": int(len(scores)), "vlm_ok": int(scores["vlm_status"].eq("ok").sum()),
        "vlm_error": int(scores["vlm_status"].eq("error").sum()),
        "requests_first_pass": len(first_pass_requests), "requests_repeat": len(repeat_requests),
        "cache_hits_first_pass": int(scores["cache_hit"].astype(str).eq("True").sum()),
        "usd_list_price_first_pass": round(cost(first_pass_requests), 5),
        "usd_list_price_repeat": round(cost(repeat_requests), 5),
        "list_price_usd_per_mtok_in_out": PRICES[model], "seconds": round(time.perf_counter() - started, 1),
        "run_started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (RESULTS / "milan_vlm_run_record.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    print(json.dumps(record, indent=1, ensure_ascii=False))
    print(repeat.round(4).to_string(index=False))
    print(scores[FIELDS].astype(float).describe().loc[["mean", "std", "min", "max"]].round(3).to_string())


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(ENV)
    install_usage_logger()
    if sys.argv[1] == "trial":
        trial()
    elif sys.argv[1] == "full":
        full(sys.argv[2])
    else:
        raise SystemExit("usage: milan_04_vlm.py trial | full <model>")
