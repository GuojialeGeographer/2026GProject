# data/live_smoke/ — templates for a live run

This folder holds no images. Both manifests point to `your_authorised_images/`, which is
git-ignored and does not exist in a fresh clone.

| File | Content |
|---|---|
| `manifest.example.csv` | A blank template with two example rows. Replace the file names and coordinates with your own. |
| `manifest.csv` | Identifiers, coordinates and source FIDs of two Barcelona captures. Local records show two successful requests for the Barcelona capture IDs listed in the manifest. PyRestore does not run an automatic preflight check. The file is a record, not a runnable test. The Barcelona photographs carry no redistribution licence and are not shipped. |

A live run is never part of the default workflow, the tests or the notebooks. To try one:

1. Put images you are authorised to send to your provider in `data/live_smoke/your_authorised_images/`
   and edit a copy of `manifest.example.csv` so that `image_path` names them.
2. Set `vlm.offline: false` and `vlm.allow_remote_images: true` in your own config, and put the
   provider key in `.env` (see [`.env.example`](../../.env.example) and [USER_MANUAL.md §2.1](../../USER_MANUAL.md)).
3. Run `pyrestore.run_task("data/live_smoke/<your copy>.csv", "tasks/prs11.yaml", "<your config>.yaml")`.

Without images, either manifest stops at the missing-image check, before any credential is read or
any client is built (`tests/test_live_smoke.py`). The `allow_remote_images` check applies to the
built-in OpenAI-compatible client only; a client you inject through `vlm_client=` is your own
responsibility.
