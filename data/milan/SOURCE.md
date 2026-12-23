# data/milan: 59 open street-level photos, Porta Venezia, Milan

**Origin.** KartaView (https://kartaview.org), sequence 7461, taken on 15 June 2016. The photos
were listed through the public API `https://api.kartaview.org/2.0/photo/` (no key needed) and
downloaded at the 1280 x 956 size that KartaView serves.

**Licence of the photos.** Creative Commons Attribution-ShareAlike 4.0 International
(CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/). KartaView's terms
(https://kartaview.org/terms) state that the street images on KartaView are licensed under
CC BY-SA 4.0. Credit: "(c) KartaView contributors". `attribution.csv` lists every photo with its
photo id, sequence id, capture time, coordinates and a link to its page on KartaView.
The photos in `images/` were changed in one way: the bottom 2.2% of each frame, which shows the
bonnet of the car, was cut off. They remain under CC BY-SA 4.0. The MIT licence of this repository
covers the code only, not these photos.

**How the 59 photos were chosen** (`scripts/milan_01_fetch_metadata.py`,
`scripts/milan_02_select_download.py`; nothing was picked by hand):
all photos of sequence 7461 within 800 m of 45.4746 N, 9.2050 E (271 photos); 12 blurred photos
removed (sharpness below a quarter of the sequence median); then photos kept in driving order if at
least 50 m from every photo already kept. `selection_options.csv` gives the number of photos that
other sequences and other months would have given.

| File | Content |
|---|---|
| `images/kv_<photo id>.jpg` | the 59 photos |
| `manifest.csv` | input table for `pyrestore.run_task` |
| `attribution.csv` | credit, licence and source link for every photo; `setting` says whether the photo is within 60 m of the park Giardini pubblici Indro Montanelli |
| `cv_features.csv` | SegFormer class shares, GVI, SVF and enclosure computed with `pyrestore.cv` |
| `vlm_scores.csv` | PRS-11 scores from `gpt-6-luna` with `tasks/prs11.yaml` |
| `park_outline_osm.json` | outline of the park from OpenStreetMap (way 5110320), (c) OpenStreetMap contributors, ODbL |
| `basemap_osm.jpg`, `basemap_osm.json` | OpenStreetMap standard tiles at zoom 16 under the photos, joined into one picture, with the pixel origin; (c) OpenStreetMap contributors, ODbL; fetched by `scripts/make_milan_figure.py --capture` |
| `selection_candidates.csv` | the 271 candidate photos in driving order with position, sharpness and the decision (blurred, closer than 50 m, kept); `tests/test_selection.py` reproduces the 59 choices from it |
| `selection_options.csv`, `selection_log.json`, `kartaview_sequences_summary.csv` | what the selection rules found: other sequences and radii, the blurred photos that were dropped, the bonnet strip |

There are no human ratings for these photos. The scores show that the toolbox runs from open
images to a map; they are not a validation.
