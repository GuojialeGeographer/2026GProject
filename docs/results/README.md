# docs/results: the tables behind the report

The result tables, and the values quoted from them in the report and on the slides, are generated from these files.
The last column gives the table and figure numbers used in the report.

| File | Made by | Content |
|---|---|---|
| `table6_cv_vs_human.csv` | `scripts/shenzhen_tables.py` | visual indicators against the human mean rating (Table 9) |
| `table7_vlm_vs_human.csv` | same | VLM scores against human ratings by dimension (Table 10) |
| `table8_model_comparison.csv` | same | out-of-block R2 and RMSE of every feature set and model, with per-block values (Tables 11 and 12 of the report show the ridge rows); the sets `Prior (1)` and `VLM + prior (5)` use the prior rating, the mean human rating of similar photos; the three `Text ...` sets use the scores a VLM gave to the image descriptions, without and with prior knowledge in the prompt |
| `table8_paired_differences.csv` | same | differences in R2 with intervals (Figure 14) |
| `table8_all_seeds.csv`, `table8_chosen_settings.csv` | same | the forest with five seeds; the settings chosen in every fold, with the number of similar images `prior_k` |
| `text_prior_direct_correlation.csv` | same | mean of the four description scores against the human mean, without prior and with 5, 10 and 20 similar images in the prompt |
| `text_prior_run_record.json` | `scripts/shenzhen_text_prior.py` | settings, number of requests, tokens and list-price cost of scoring the descriptions |
| `check_boundary_buffer.csv` | `scripts/shenzhen_tables.py` | the comparison again when images within 1 km of a block boundary are used neither for training nor as similar images |
| `check_ridgecv_feature_sets.csv` | `scripts/shenzhen_tables.py` | a simpler ridge run, also with the four colour and edge values |
| `check_fewer_rated_images.csv` | `scripts/shenzhen_fewer_ratings.py` | VLM scores with and without the prior rating when only 40 to 240 rated images are kept per fold (30 random draws, ridge) |
| `check_anchors.json` | `scripts/shenzhen_tables.py` | sample size, block sizes, number of cells and resamples |
| `shenzhen_moran.csv` | `scripts/make_shenzhen_map.py` | global Moran's I of the VLM score and of the human rating (the script also writes the interactive map `docs/shenzhen_map.html`) |
| `check_extractor_other_batch.csv` | SegFormer-B0 | the extractor against published class shares on 933 other street images of the dataset authors (not in Shenzhen) |
| `milan_indicators.csv` | `scripts/milan_05_outputs.py` | the merged Milan table, 59 rows |
| `milan_summary.csv`, `milan_summary_by_setting.csv`, `milan_highest_lowest.csv` | same | summaries of the Milan table |
| `milan_bonnet_effect.csv` | `scripts/milan_03_cv.py` | indicators with and without the bonnet strip |
| `milan_vlm_run_record.json`, `milan_vlm_trial.csv` | `scripts/milan_04_vlm.py` | settings, time and list-price cost of the Milan scoring; a three-photo trial |
| `milan_vlm_repeat_10_photos.csv`, `milan_vlm_repeat_10_photos_values.csv` | same | ten photos scored a second time |
