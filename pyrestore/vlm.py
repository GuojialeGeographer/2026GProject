"""Vision-language-model scoring driven by a task file.

The task file (``tasks/*.yaml``) holds the prompt, the output fields and the derived fields. This
module builds the request, checks the reply against the declared fields, caches valid replies and
retries failed ones. A record that still fails is returned with ``vlm_status='error'``, so one bad
image never stops a batch. Output columns are prefixed ``vlm_``.

Optional prior knowledge: ``score_vlm_batch(..., similar_places=...)`` adds to the prompt of an image
the descriptions and human ratings of similar places that the user supplies. It is off by default.
The tool does not search for similar places itself.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import io as _io
import json
import math
import numbers
import os
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .cache import Cache, scene_cache_key

_TRANSIENT = ("timeout", "rate limit", "429", "500", "502", "503", "overloaded", "connection")
_INPUT_SIGNATURES = ("single_scene",)
_FIELD_TYPES = ("score", "number", "string", "category", "list")
_RESERVED_OUTPUT_NAMES = {"status", "error", "model", "task_id", "prompt_hash", "cache_hit"}


# ------------------------------------------------------------------ task definition
def load_task(task: str | os.PathLike[str] | dict[str, Any]) -> dict[str, Any]:
    """Load and validate a task definition from a YAML path (or accept an in-memory dict).

    Required keys: ``id``, ``input_signature`` (``single_scene``), ``prompt.template``
    and a non-empty ``output_fields`` mapping. Field specs accept the shorthand ``"score"`` or a
    mapping like ``{type: category, options: [yes, no]}``. The prompt template path is resolved
    relative to the YAML file's directory. Validation of *results* (validation section) is
    declared here but executed by ``pyrestore.validate`` / ``pyrestore.pipeline``.
    """
    if isinstance(task, dict):
        spec = copy.deepcopy(task)
        base_dir = Path.cwd()
    else:
        path = Path(task).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Task definition not found: {path}")
        with open(path, encoding="utf-8") as stream:
            spec = yaml.safe_load(stream)
        if not isinstance(spec, dict):
            raise ValueError(f"Task definition must be a mapping: {path}")
        base_dir = path.parent

    task_id = spec.get("id")
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("Task definition is missing a non-empty 'id'.")
    signature = spec.get("input_signature")
    if signature not in _INPUT_SIGNATURES:
        raise ValueError(
            f"Task {task_id!r} has invalid input_signature {signature!r}; "
            f"expected one of {_INPUT_SIGNATURES}."
        )
    prompt = spec.get("prompt") or {}
    template = prompt.get("template")
    if not template:
        raise ValueError(f"Task {task_id!r} is missing prompt.template.")
    template_path = Path(str(template)).expanduser()
    if not template_path.is_absolute():
        template_path = base_dir / template_path
    if not template_path.exists():
        raise FileNotFoundError(f"Prompt template not found for task {task_id!r}: {template_path}")
    with open(template_path, encoding="utf-8") as stream:
        text = stream.read()

    raw_fields = spec.get("output_fields")
    if not isinstance(raw_fields, dict) or not raw_fields:
        raise ValueError(f"Task {task_id!r} must declare a non-empty output_fields mapping.")
    fields: dict[str, dict[str, Any]] = {}
    for name, raw_spec in raw_fields.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Task {task_id!r}: output field names must be non-empty strings.")
        if name in _RESERVED_OUTPUT_NAMES:
            raise ValueError(
                f"Task {task_id!r}: output field {name!r} is reserved by the VLM result contract."
            )
        if isinstance(raw_spec, str):
            field_spec: dict[str, Any] = {"type": raw_spec}
        elif isinstance(raw_spec, dict):
            field_spec = dict(raw_spec)
        else:
            raise ValueError(f"Task {task_id!r}: unsupported output_fields entry for {name!r}")
        field_type = field_spec.get("type")
        if field_type not in _FIELD_TYPES:
            raise ValueError(
                f"Task {task_id!r}: field {name!r} has unknown type {field_type!r}; "
                f"expected one of {_FIELD_TYPES}."
            )
        if field_type == "category":
            _validate_options(task_id, name, field_spec.get("options"))
        if field_type == "list" and field_spec.get("items") is not None:
            items = field_spec["items"]
            if not isinstance(items, dict) or items.get("type") not in ("string", "category"):
                raise ValueError(
                    f"Task {task_id!r}: list field {name!r} items must declare type "
                    "'string' or 'category'."
                )
            if items["type"] == "category":
                _validate_options(task_id, f"{name}[]", items.get("options"))
        for bound in ("minimum", "maximum"):
            if bound in field_spec and field_type not in ("score", "number"):
                raise ValueError(
                    f"Task {task_id!r}: field {name!r} uses {bound} but is not numeric."
                )
        if (
            "minimum" in field_spec
            and "maximum" in field_spec
            and float(field_spec["minimum"]) > float(field_spec["maximum"])
        ):
            raise ValueError(f"Task {task_id!r}: field {name!r} has minimum > maximum.")
        fields[str(name)] = field_spec
    spec["output_fields"] = fields
    spec["prompt"] = {**prompt, "template": str(template_path), "_text": text}
    spec["_base_dir"] = str(base_dir)

    for name, derived in (spec.get("derived_fields") or {}).items():
        if name in fields or name in _RESERVED_OUTPUT_NAMES:
            raise ValueError(f"Task {task_id!r}: derived field {name!r} conflicts with another field.")
        if not isinstance(derived, dict) or derived.get("func") not in ("mean", "sum"):
            raise ValueError(
                f"Task {task_id!r}: derived field {name!r} must declare func 'mean' or 'sum'."
            )
        if not derived.get("fields"):
            raise ValueError(f"Task {task_id!r}: derived field {name!r} needs a fields list.")
        unknown = [field for field in derived["fields"] if field not in fields]
        if unknown:
            raise ValueError(
                f"Task {task_id!r}: derived field {name!r} references unknown fields {unknown}."
            )
        non_numeric = [
            field for field in derived["fields"] if fields[field]["type"] not in ("score", "number")
        ]
        if non_numeric:
            raise ValueError(
                f"Task {task_id!r}: derived field {name!r} requires numeric inputs; got {non_numeric}."
            )
    return spec


def _validate_options(task_id: str, field_name: str, options: Any) -> None:
    if not isinstance(options, list) or not options:
        raise ValueError(f"Task {task_id!r}: category field {field_name!r} requires options.")
    if any(not isinstance(option, str) or not option.strip() for option in options):
        raise ValueError(
            f"Task {task_id!r}: category field {field_name!r} options must be non-empty strings."
        )
    if len(set(options)) != len(options):
        raise ValueError(f"Task {task_id!r}: category field {field_name!r} has duplicate options.")


def template_text(task: dict[str, Any]) -> str:
    """Return the task's prompt template text (loaded by :func:`load_task`)."""
    return task["prompt"]["_text"]


def task_prompt_hash(task: dict[str, Any]) -> str:
    """Stable hash of all task-level inputs that can change a VLM result."""
    contract = {
        "id": task["id"],
        "version": task.get("version"),
        "input_signature": task["input_signature"],
        "template": template_text(task),
        "temperature": task["prompt"].get("temperature"),
        "output_fields": task["output_fields"],
        "derived_fields": task.get("derived_fields") or {},
    }
    payload = json.dumps(contract, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def request_hash(task: dict[str, Any], cfg: dict[str, Any]) -> str:
    """Hash the task plus image/request preprocessing settings used for one VLM call."""
    vcfg = cfg["vlm"]
    request_contract = {
        "task_prompt_hash": task_prompt_hash(task),
        "model": vcfg.get("model", "gpt-6-luna"),
        "provider_id": vcfg.get("provider_id", "openai-compatible"),
        "max_image_px": int(vcfg.get("max_image_px", 1024)),
        "jpeg_quality": int(vcfg.get("jpeg_quality", 85)),
        "max_completion_tokens": int(vcfg.get("max_completion_tokens", 800)),
    }
    payload = json.dumps(request_contract, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def prior_request_hash(base_hash: str, prior_text: str | None) -> str:
    """The request hash itself without prior knowledge; with it, a hash of both."""
    if not prior_text:
        return base_hash
    return hashlib.sha256(f"{base_hash}\n{prior_text}".encode()).hexdigest()[:16]


# ------------------------------------------------------------------ response contract
def parse_response(content: str | None, task: dict[str, Any]) -> dict[str, Any]:
    """Extract and validate the task's output fields from a model reply.

    Handles code fences and surrounding prose by taking the first JSON object in the reply, then
    enforces the field contract declared in the task definition. Raises ``ValueError`` with a
    precise message on any violation — the caller records it as a per-record failure.
    """
    if not content or not content.strip():
        raise ValueError("empty model reply")
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in reply: {content[:120]!r}")
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in reply: {exc}") from exc

    return validate_response_object(obj, task)


def validate_response_object(obj: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    """Validate an already-decoded response object against a task's output contract."""
    if not isinstance(obj, dict):
        raise ValueError("model reply must decode to a JSON object")
    response: dict[str, Any] = {}
    for name, spec in task["output_fields"].items():
        if name not in obj:
            raise ValueError(f"missing output field {name!r} in reply")
        value = obj[name]
        field_type = spec["type"]
        if field_type in ("score", "number"):
            # A JSON number only: true/false and numbers written as text are rejected.
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise ValueError(f"field {name!r} is not numeric: {value!r}")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(f"field {name!r} must be a finite number")
            if field_type == "score" and not 0.0 <= numeric <= 1.0:
                raise ValueError(f"field {name!r} must be a score between 0 and 1")
            if "minimum" in spec and numeric < float(spec["minimum"]):
                raise ValueError(f"field {name!r} must be >= {spec['minimum']}")
            if "maximum" in spec and numeric > float(spec["maximum"]):
                raise ValueError(f"field {name!r} must be <= {spec['maximum']}")
            response[name] = numeric
        elif field_type == "string":
            if value is None or not str(value).strip():
                raise ValueError(f"field {name!r} must be a non-empty string")
            response[name] = str(value)
        elif field_type == "category":
            category = str(value)
            if category not in spec.get("options", []):
                raise ValueError(
                    f"field {name!r} value {category!r} not in options {spec.get('options')}"
                )
            response[name] = category
        elif field_type == "list":
            if not isinstance(value, list):
                raise ValueError(f"field {name!r} must be a list")
            items = [str(item) for item in value]
            item_spec = spec.get("items") or {"type": "string"}
            if item_spec.get("type") == "category":
                invalid = [item for item in items if item not in item_spec["options"]]
                if invalid:
                    raise ValueError(
                        f"field {name!r} contains values {invalid!r} not in options "
                        f"{item_spec['options']}"
                    )
            if spec.get("unique_items") and len(set(items)) != len(items):
                raise ValueError(f"field {name!r} must not contain duplicate values")
            response[name] = items
    return response


def apply_derived_fields(response: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    """Compute the task's derived fields (mean/sum over declared input fields)."""
    derived = task.get("derived_fields") or {}
    out: dict[str, Any] = {}
    for name, spec in derived.items():
        values = [float(response[field]) for field in spec["fields"] if field in response]
        if len(values) != len(spec["fields"]):
            raise ValueError(f"derived field {name!r}: missing inputs among {spec['fields']}")
        if spec["func"] == "mean":
            out[name] = sum(values) / len(values)
        else:
            out[name] = sum(values)
    return out


# ------------------------------------------------------------------ transport
def image_data_url(image_path: str, max_px: int = 1024, jpeg_quality: int = 85) -> str:
    """Encode an image as a base64 JPEG data URL, downscaling large images.

    Full street-view PNGs are ~2 MB; their base64 payloads cause proxy connection drops and
    needless cost. Downscaling the longest side to ``max_px`` and re-encoding as JPEG shrinks
    the payload ~10x with no meaningful loss for perceptual scoring.
    """
    if max_px <= 0:
        raise ValueError("max_px must be positive")
    if not 1 <= jpeg_quality <= 95:
        raise ValueError("jpeg_quality must be between 1 and 95")
    buf = _io.BytesIO()
    from PIL import Image

    with Image.open(image_path) as img:
        converted = img.convert("RGB")
        width, height = converted.size
        if max(width, height) > max_px:
            scale = max_px / max(width, height)
            converted = converted.resize((max(1, int(width * scale)), max(1, int(height * scale))))
        converted.save(buf, format="JPEG", quality=jpeg_quality)
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"


def _credentials() -> tuple[str, str]:
    try:
        from dotenv import load_dotenv

        load_dotenv(os.path.join(os.getcwd(), ".env"))
    except ImportError:
        pass
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set (put it in .env or the environment).")
    return key, os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")


PRIOR_HEADING = (
    "Prior knowledge: the most similar places that already have human ratings, each with a short "
    "description and the mean rating that people gave on every dimension. Use them to calibrate the "
    "level and the spread of your scores."
)


def similar_places_text(places: Sequence[Mapping[str, Any]]) -> str:
    """The paragraph that gives the model similar places that people have already rated.

    Every place is a mapping with ``description`` (text) and ``ratings`` (name -> number). The
    caller chooses the places; they must not include the image being scored.
    """
    if not places:
        raise ValueError("similar_places needs at least one place")
    lines = [PRIOR_HEADING]
    for number, place in enumerate(places, start=1):
        description = str(place.get("description") or "").strip()
        ratings = place.get("ratings")
        if not description or not isinstance(ratings, Mapping) or not ratings:
            raise ValueError(f"similar place {number} needs a description and a mapping of ratings")
        values = []
        for name, value in ratings.items():
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
                raise ValueError(f"similar place {number}: rating {name!r} is not a finite number")
            values.append(f"{name} {float(value):.2f}")
        lines.append(f"\nPlace {number}: {description}\nHuman ratings: {', '.join(values)}")
    return "\n".join(lines)


def build_messages(
    task: dict[str, Any], image_paths: list[str], max_px: int, jpeg_quality: int = 85, prior_text: str | None = None
) -> list[dict]:
    """Assemble one user message: the task prompt text followed by one image per capture.

    ``prior_text`` (see :func:`similar_places_text`) is appended to the prompt text when given.
    """
    text = template_text(task) if not prior_text else f"{template_text(task).rstrip()}\n\n{prior_text}"
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for path in image_paths:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": image_data_url(path, max_px, jpeg_quality)},
            }
        )
    return [{"role": "user", "content": content}]


def analyse_images(
    image_paths: list[str],
    task: dict[str, Any],
    cfg: dict[str, Any],
    *,
    cache: Cache | None = None,
    client: Any = None,
    cache_key: str | None = None,
    prior_text: str | None = None,
) -> tuple[dict[str, Any], str, bool]:
    """One VLM call for one record (normally one image).

    Cache-first; honours ``cfg['vlm']['offline']``. Returns ``(response, raw_text, cache_hit)``.
    ``client`` may be injected for testing; otherwise an OpenAI-compatible client is built from
    the environment. Raises ``RuntimeError`` on an offline cache miss or after exhausting retries.
    ``prior_text`` is added to the prompt and to the cache key, so a reply obtained with other
    similar places, or with none, is never reused.
    """
    vcfg = cfg["vlm"]
    model = vcfg.get("model", "gpt-6-luna")
    task_id = task["id"]
    prompt_hash = prior_request_hash(request_hash(task, cfg), prior_text)
    paths = [str(p) for p in image_paths]
    if not paths:
        raise ValueError("analyse_images requires at least one image path")
    if cache is None and vcfg.get("cache_db"):
        with Cache(vcfg["cache_db"]) as owned_cache:
            return analyse_images(
                paths,
                task,
                cfg,
                cache=owned_cache,
                client=client,
                cache_key=cache_key,
                prior_text=prior_text,
            )
    key = cache_key or scene_cache_key(
        paths, content_addressed=bool(vcfg.get("content_addressed_cache", True))
    )

    if cache is not None:
        hit = cache.get(key, task_id, model, prompt_hash)
        if hit is not None:
            return hit, "", True

    if vcfg.get("offline", False):
        raise RuntimeError(f"offline mode: no cached VLM response for {key!r} (task {task_id!r})")

    # Every image must be readable before anything leaves the machine: check the
    # files and encode the message locally first, so a missing image never reaches the credential
    # lookup or the client (with content_addressed_cache off, the cache key reads no file).
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"image file(s) not found for {key!r}: {missing}")

    if client is None and not vcfg.get("allow_remote_images", False):
        raise RuntimeError(
            "Remote image transmission is disabled. Set vlm.allow_remote_images: true "
            "only after confirming image privacy, licence and provider terms."
        )
    messages = build_messages(
        task,
        paths,
        int(vcfg.get("max_image_px", 1024)),
        int(vcfg.get("jpeg_quality", 85)),
        prior_text,
    )
    if client is None:
        from openai import OpenAI

        api_key, base_url = _credentials()
        client = OpenAI(api_key=api_key, base_url=base_url)

    max_tokens = int(vcfg.get("max_completion_tokens", 800))
    retries = int(vcfg.get("max_retries", 3))
    temperature = task["prompt"].get("temperature")

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            kwargs: dict[str, Any] = {"model": model, "messages": messages, "max_completion_tokens": max_tokens}
            if temperature is not None:
                kwargs["temperature"] = float(temperature)
            resp = client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content
            response = parse_response(content, task)
            if cache is not None:
                cache.put(key, task_id, model, prompt_hash, response, content)
            return response, content, False
        except Exception as exc:  # noqa: BLE001 — classify transient vs fatal, retry either way
            last_err = exc
            if any(t in str(exc).lower() for t in _TRANSIENT) and attempt < retries - 1:
                time.sleep(2**attempt)
                continue
            if attempt < retries - 1:
                continue
    raise RuntimeError(f"VLM analysis failed for {key!r} after {retries} attempts: {last_err}")


# ------------------------------------------------------------------ batch
def score_vlm_batch(
    inputs: pd.DataFrame,
    task: dict[str, Any],
    cfg: dict[str, Any],
    *,
    cache: Cache | None = None,
    client: Any = None,
    similar_places: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> pd.DataFrame:
    """Score every image of a manifest; one output row per input row.

    The input needs ``capture_id`` and ``image_path``. Every row records the model, the prompt
    hash, the task id and whether the cache was used; failures are kept as rows with
    ``vlm_status='error'``.

    ``similar_places`` is optional and off by default. It maps a ``capture_id`` to a list of similar
    places that people have rated, each ``{"description": text, "ratings": {name: number}}``; they
    are written into the prompt of that image (see :func:`similar_places_text`). The user chooses
    them and must leave out the image itself. An image without an entry is scored as usual. With
    this argument the table gets a column ``n_similar_places``, and ``prompt_hash`` of a row also
    covers the places it was given.
    """
    required = {"capture_id", "image_path"}
    id_col, path_cols = "capture_id", ["image_path"]
    if not required.issubset(inputs.columns):
        raise ValueError(f"Input table is missing required columns: {sorted(required)}")

    vcfg = cfg["vlm"]
    model = vcfg.get("model", "gpt-6-luna")
    prompt_hash = request_hash(task, cfg)
    owns_cache = cache is None and bool(vcfg.get("cache_db"))
    if owns_cache:
        cache = Cache(vcfg["cache_db"])

    rows: list[dict[str, Any]] = []
    for record in inputs.to_dict("records"):
        record_id = str(record[id_col])
        paths = [str(record[column]) for column in path_cols]
        # The key is a hash of the image bytes, so a changed file never reuses an old reply.
        key = scene_cache_key(
            paths,
            content_addressed=bool(vcfg.get("content_addressed_cache", True)),
            label=record_id,
        )
        row: dict[str, Any] = {
            id_col: record_id,
            "task_id": task["id"],
            "vlm_model": model,
            "prompt_hash": prompt_hash,
        }
        prior_text = None
        try:
            if similar_places is not None:
                places = similar_places.get(record_id) or []
                row["n_similar_places"] = len(places)
                prior_text = similar_places_text(places) if places else None
                row["prompt_hash"] = prior_request_hash(prompt_hash, prior_text)
            response, _raw, cache_hit = analyse_images(
                paths, task, cfg, cache=cache, client=client, cache_key=key, prior_text=prior_text
            )
            row["cache_hit"] = cache_hit
            for name, value in response.items():
                row[f"vlm_{name}"] = value
            for name, value in apply_derived_fields(response, task).items():
                row[f"vlm_{name}"] = value
            row["vlm_status"] = "ok"
            row["vlm_error"] = ""
        except Exception as exc:  # noqa: BLE001 — preserve the batch, expose the failure
            row["cache_hit"] = False
            row["vlm_status"] = "error"
            row["vlm_error"] = str(exc)
        rows.append(row)
    result = pd.DataFrame(rows)
    if owns_cache and cache is not None:
        cache.close()
    return result
