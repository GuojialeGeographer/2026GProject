# data/example: the example photo of Figure 2

**Photo.** `commons_citta_studi_1920.jpg` is "Città Studi" by Jwslubbock, from Wikimedia Commons
(https://commons.wikimedia.org/wiki/File:Citt%C3%A0_Studi.jpg), licensed under
CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/). It shows Piazza Leonardo da Vinci
in Milan. The file here is the 1920 x 1440 px version offered by Commons, unchanged. The
coordinates in `manifest.csv` (9.225 E, 45.47777778 N) are the ones declared on the Commons page.
The figure that shows this photo (`docs/figures/fig_framework.*`, Figure 2 of the report) is a derived
work and is shared under CC BY-SA 4.0, as stated in its caption. The MIT licence of this repository covers the code only.

| File | Content |
|---|---|
| `manifest.csv` | the one-row input table for `pyrestore.run_task` |
| `cv_features.csv` | SegFormer-B0 class shares, GVI, SVF and enclosure of the photo |
| `vlm_scores.csv` | the four PRS-11 scores from `gpt-6-luna` with `tasks/prs11.yaml` |
| `segmentation_classes.png`, `segmentation_id2label.json` | class index of every pixel and the class names |

`scripts/make_example_data.py` made these files: it runs SegFormer and sends the photo to the model.
`scripts/make_framework_figure.py` draws Figure 2 from them. There is no human rating for this photo.
