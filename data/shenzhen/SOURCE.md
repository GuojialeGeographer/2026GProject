# data/shenzhen: 465 Shenzhen street-view records with human PRS-11 ratings

**Origin.** H. Ma and M.-P. Kwan, "Measuring the psychological restorative quality of urban spaces:
a vision language model-based method", *Scientific Reports* 16, 16534 (2026),
https://doi.org/10.1038/s41598-026-43360-8. The table `ground_truth.csv` in the authors' repository
https://github.com/MMHHRR/VLM_restorative-quality holds 566 rows.

| File | Content | Comes from |
|---|---|---|
| `reference.csv` | Human PRS-11 ratings on a 0-1 scale: Being-away, Coherence, Scope, Fascination and their Average | columns of `ground_truth.csv`, unchanged |
| `cv_features.csv` | GVI, SVF, enclosure and four colour/edge descriptors | segmentation shares and descriptors of `ground_truth.csv`; enclosure = building + wall + fence, computed here |
| `vlm_scores.csv` | Four PRS-11 scores and their mean for each image | scored for this project with `gpt-5.4-mini` and the prompt in `prompt_used_june_2026.txt` |
| `manifest.csv` | Image id and coordinates | file names of `ground_truth.csv`, which encode longitude and latitude |
| `matching_report.csv`, `unmatched_capture_ids.csv` | 465 of the 566 rows had an image in the local image folder (coordinates matched at five decimals); 101 did not | this project |
| `prompt_used_june_2026.txt` | The prompt behind `vlm_scores.csv` (recorded prompt hash `35128c8cfbadece8`) | this project |
| `clip_image_vectors.npz` | One image vector of length 512 for each of the 465 images (`capture_id`, `vector`; float32) | `clip_embeddings.npy` of the authors' repository, see below |
| `image_descriptions.csv` | A text description of each of the 465 images (`capture_id`, `description`) | the description part of the texts in `clip_embeddings.npy` of the authors' repository, see below |
| `vlm_scores_from_descriptions.csv` | Four PRS-11 scores that a VLM gave to each description, without and with prior knowledge in the prompt (8 rows per image) | scored for this project with `gpt-6-luna`, `scripts/shenzhen_text_prior.py` |

**What is not here.** The street-view images. They are Baidu street-view panoramas that the dataset
authors supplied for this project; they may not be redistributed, and the local copy is no longer
available. The `image_path` column therefore points to files that do not exist in this repository,
and the notebooks read the tables with `check_files=False`.

**Image vectors.** `clip_embeddings.npy` in the authors' repository holds CLIP image vectors
(model `openai/clip-vit-base-patch32`, named in their `main_code.ipynb`) for all 566 images. The
Git blob hash of the source file is `7f40a2eb27009367aa75edd7ca3feb095386d005`.
The file is a Python pickle that also contains text vectors,
texts and file paths. `scripts/shenzhen_prior_vectors.py` reads it with an unpickler that accepts
NumPy arrays only, keeps the image vectors of the 465 matched images and writes
`clip_image_vectors.npz`, which loads with `allow_pickle=False`. The vectors are used for one
optional step, the rating of similar places (`pyrestore.benchmark.similar_place_rating`), and to
choose the similar images whose ratings are written into a prompt.

**Image descriptions.** The same file holds one English text for every image: a description of the
picture, followed by a list of ratings. `scripts/shenzhen_prior_vectors.py` keeps the description
part of the 465 matched images only, so `image_descriptions.csv` holds no rating. Every description starts with
"This image taken in Shenzhen."; this is the published wording and was left as it is.

**Scores of the descriptions.** `vlm_scores_from_descriptions.csv` has, for each image, one row
without prior knowledge (`setting` = `no_prior`) and seven rows with the descriptions and human
ratings of the k most similar rated images in the prompt (`setting` = `prior`): k = 10 for each of
the five held-out blocks, and k = 5 and k = 20 once. `block` is the longitude block of the image;
`held_out_block` is the block that was left out of the search in addition to the image's own block
(equal to `block` when only the own block was left out). `prompt_sha256` identifies the prompt;
rows with the same value come from one request. Settings and token counts of the run are in
`docs/results/text_prior_run_record.json`.

**Licence.** The source repository states no licence. The dataset author (H. Ma) gave permission
to use these tables and to redistribute the derived tables in this folder (personal communication,
2026). They are provided for reproducing the comparison in this project; anyone reusing them should
cite the article above and contact its authors. The MIT licence of this repository covers the
code only, not the files in this folder.

**Note on the prompt.** `prompt_used_june_2026.txt` and `tasks/prompts/prs11.txt` have the same
wording; they differ only in how the four output keys are written (`Being-away` and `being_away`).
The model `gpt-5.4-mini` is no longer available on the endpoint used in this project, so these scores cannot be produced again with the same model.
