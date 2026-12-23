::: {custom-style="CoverSmall"}
Politecnico di Milano
:::

::: {custom-style="CoverSmall"}
MSc Geoinformatics Engineering
:::

::: {custom-style="CoverSmall"}
054183 GeoInformatics Project (5 CFU), academic year 2025/26
:::

::: {custom-style="CoverTitle"}
Python toolbox for urban restorative quality\
assessment from street-view imagery
:::

::: {custom-style="CoverSubtitle"}
PyRestore project report
:::

::: {custom-style="CoverInfo"}
Student: Jiale Guo
:::

::: {custom-style="CoverInfo"}
Supervisors: Prof. Daniele Oxoli, Prof. Lorenzo Gianquintieri
:::

::: {custom-style="CoverInfo"}
Course coordinator: Prof. Mariagrazia Fugini
:::

::: {custom-style="CoverInfo"}
Project period: May to December 2026
:::

::: {custom-style="CoverInfo"}
Source code: <https://github.com/GuojialeGeographer/2026GProject>
:::

::: {custom-style="CoverInfo"}
Project page: <https://guojialegeographer.github.io/2026GProject/>
:::

![](fig10_shenzhen_maps.png){width=17cm}

::: {custom-style="CoverNote"}
The same {{t7.n}} street-view positions in Shenzhen: (a) mean of the four vision-language model scores, (b) mean of the four dimensions of the human ratings. This is Figure 13 of the report.
:::

{{pagebreak}}

# Abstract

More than 1 billion people worldwide live with a mental health condition. Urban residents face many sources of stress, including heavy workloads, financial hardship, loneliness, air pollution, noise and extremes of temperature. Everyday surroundings can also aid recovery. Looking at natural scenery, for example, can ease tension. To learn which streets offer this experience, researchers usually ask several people to rate each location, which makes it difficult to survey an entire city. Street-view imagery can extend coverage if researchers can process new photos and assess how well models predict human ratings in areas outside the survey.

PyRestore is an open-source Python toolbox for georeferenced street-view photos. It computes three visual indicators (green view index, sky share and enclosure) and uses a vision-language model (VLM) to score the four dimensions of the short Perceived Restorativeness Scale (PRS-11). Users can map the results and compare them with human ratings. Across {{sz.matched}} photos in Shenzhen, the green view index showed a weak positive correlation with human ratings (*r* = {{t6.GVI.r}}). We held out one spatial block at a time and used ridge regression to predict ratings for the photos in that block. The coefficient of determination (*R*²) was {{t8.cv.ridge.r2}} with the three visual indicators and {{t8.vlm.ridge.r2}} with the four VLM scores. Adding human ratings of similar photos from the training blocks raised *R*² to {{t8.vlmprior.ridge.r2}}. A second case demonstrates the workflow from {{mi.n}} openly licensed street-view photos in Milan to an interactive map. Researchers can inspect photos alongside their scores to select streets for field visits.

::: {custom-style="Keywords"}
**Keywords:** street-view imagery, restorative quality, semantic segmentation, vision-language model, spatial cross-validation, Python, GIS
:::

{{pagebreak}}

::: {custom-style="ContentsTitle"}
Contents
:::

{{toc}}

{{pagebreak}}

# 1 Introduction

## 1.1 Motivation

The mental health of urban residents is closely tied to the conditions of daily life. The World Health Organization estimates that more than 1 billion people worldwide live with a mental health condition, most commonly anxiety and depression [@who10]. A study that pooled surveys from many places found a higher prevalence of mood and anxiety disorders among urban than among rural residents [@peen]. At work, people may face excessive workloads and job insecurity [@who]. Prospective studies have found that both the fear of losing a job and unemployment itself are associated with a higher risk of later depressive symptoms [@kimjob]. The association between financial hardship and depression is stronger among low-income groups [@guan]. Loneliness is another burden of everyday life and affects about one in six people worldwide [@lonely].

The local environment can also be a source of stress. Long-term exposure to fine particulate matter is associated with a higher risk of depression [@braithwaite]. Depression and anxiety are more common among people who report greater annoyance from noise [@beutel]. Other stressors vary with the season. Rates of hospital visits or admissions for mental illness were 9.7% higher during heatwaves than during periods without heatwaves [@thompson]. In colder months, people report lower stress on average when temperatures are higher [@fischer]. Limited winter daylight may be linked to seasonal affective disorder. A meta-analysis estimated its pooled prevalence at about 5% and found higher rates at higher latitudes [@kimsad]. People under stress may feel anxious or irritable, have trouble concentrating or sleeping, or experience headaches [@stress] (Figure 1). Some changes in attention appear reversible. Liston et al. found that after a month of reduced stress, participants no longer differed significantly from controls in attentional control [@liston].

The setting in which people rest also affects how quickly they recover. In the experiment of Ulrich et al., participants who viewed natural scenes after a stressful experience recovered faster and more completely than those who viewed urban scenes [@ulrich]. Urban green space may also reduce harmful environmental exposures and provide places for activity and social contact [@markevych]. Streets are part of daily life outdoors [@kang], and street trees, building frontages and pedestrian space can all be adjusted through planning and design. Assessing a street therefore involves recording its visible features and asking how much the view helps people feel they can relax and recover.

![**Figure 1.** Sources of stress for urban residents and their mental and physical effects. Blue lists socio-economic and environmental stressors [@who; @kimjob; @guan; @lonely; @braithwaite; @beutel; @thompson; @fischer; @kimsad], vermilion summarises the effects on mood, attention, sleep and the body [@stress; @liston], and green marks the opportunities for recovery that the environment may offer [@ulrich; @markevych; @kang]. Arrows indicate associations reported in the literature.](stress_schematic.png){width=13.8cm}

## 1.2 Measuring restorative quality

Environmental psychologists often use questionnaires to measure these perceptions. According to Attention Restoration Theory, a restorative environment lets people step away from daily concerns for a while, holds attention effortlessly, offers a rich and coherent space to explore, and is compatible with what people want to do [@kaplan]. The short version of the Perceived Restorativeness Scale (PRS-11) uses eleven items to measure four dimensions: being away, coherence, scope and fascination [@pasini]. This project uses these four scores to describe the restorative quality that people perceive in a streetscape.

Multi-source geospatial big data have made it possible to study entire cities. Zheng et al. built a daily index of expressed happiness for 144 Chinese cities in 2014 from 210 million geotagged Weibo posts and found that the happiness expressed in the posts was lower when the concentration of fine particulate matter was higher [@zheng]. Xiao et al. used mobile phone data from Shanghai to analyse when and where millions of people visited parks and found that park accessibility differed between areas [@xiao]. Georeferenced street-view imagery, in turn, records the greenery, sky and buildings that can be seen from the street [@biljecki]. Studies in Shenzhen, Shanghai and Guangzhou asked participants to rate a sample of street views and then estimated the ratings of other locations from the image content [@han; @lei; @kang]. Ma and Kwan used a vision-language model (VLM) to rate street views on the four PRS-11 dimensions [@ma].

Applying these methods to a new street survey poses three practical problems. Each additional site needs several raters, so a survey may leave much of the street network uncovered. Photos, visual indicators, model scores and coordinates often come from separate tools, leaving researchers to write code to match and check the records. There is also the question of how well a model will perform in an unsurveyed area. A random split can place neighbouring views of the same street in the training and test sets. Accuracy under that split may tell us little about predictions for an area with no local ratings.

PyRestore combines photo processing, scoring, validation and mapping. Each record links the indicators and scores to the location of one photo for use in a GIS. Where human ratings are available, researchers can withhold an entire area from training and check the predictions against its ratings before extending the analysis elsewhere. Planners can inspect the photos behind high or low scores on the map and decide which streets to visit or survey first.

## 1.3 Project aim and workflow

The aim of the project is to develop a Python toolbox that reads georeferenced street-view photos, computes visual indicators, obtains VLM scores, lets users inspect the results on an interactive map and, where human ratings are available, tests the predictive ability of the models.

The Shenzhen case takes the PRS-11 human ratings of each photo as the reference and examines three questions.

1. How are the green view index, sky share and enclosure each related to the human ratings?
2. When predicting human ratings for photos in areas excluded from training, do VLM scores yield a higher *R*² than visual indicators?
3. How much can a small sample of locally rated photos improve predictions?

We used {{sz.matched}} Shenzhen photos with human ratings for these tests [@ma]. The {{mi.n}} open photos from Milan can be distributed with the software, so that users can reproduce the process from photos to a map.

Steps 01 to 04 of Figure 2 show how one photo becomes one record. The segmentation model identifies {{ex.gvi.pct}}% of the image as vegetation, which gives a green view index of {{ex.gvi}}. For the same original photo, the mean of the four VLM scores is {{ex.mean}}. The toolbox writes both kinds of result and the coordinates into the same row of the merged table. Steps 05 and 06 show the prediction test in Shenzhen and the interactive map of Milan.

Chapters 2 and 3 set out the design rationale of PyRestore against existing studies and software. Chapters 4 and 5 present the data processing methods and the software specification. Chapters 6 and 7 report the results of the two cases and discuss the uses and limitations of the toolbox.

![**Figure 2.** PyRestore workflow. Steps 01 to 06 correspond to Sections 4.2 to 4.7. The single-photo example in steps 01 to 04 is independent of the two cases. Step 05 gives the block validation results for the {{sz.matched}} Shenzhen photos, with *R*² from ridge regression. Step 06 shows the map of the {{mi.n}} Milan photos. The example photo is Città Studi by Jwslubbock, from Wikimedia Commons, CC BY-SA 3.0. The photo in step 06 is © KartaView contributors, CC BY-SA 4.0, cropped. This figure is shared under CC BY-SA 4.0. Base map © OpenStreetMap contributors. Human ratings from Ma and Kwan [@ma]. Shenzhen district boundaries from DataV.GeoAtlas.](fig_framework.png){width=16cm}

# 2 Related work

## 2.1 Street-view imagery and visual indicators

Street-view imagery records the street environment that is visible from a given position and direction [@biljecki]. The same row of street trees can occupy very different shares of the field of view when seen from beneath the trees and from across the road. Li et al. used Google Street View to estimate the green view index, which describes street greenery by the share of visible vegetation in the image [@li].

Semantic segmentation assigns each pixel to a class such as vegetation, sky or building [@segformer]. Class proportions allow comparisons across locations. To find out whether greener views are perceived as more relaxing, we also need human ratings of those same views.

## 2.2 Image-based prediction of restorative quality

Studies in Nanshan, Shenzhen [@han], Huangpu, Shanghai [@lei], and Liwan, Guangzhou [@kang] used semantic segmentation to extract features from street views. The researchers trained random forests on rated photos to predict ratings at other locations. Lei et al. randomly assigned two thirds of the rated photos to training and measured prediction error on the remaining third.

Ma and Kwan had a VLM score the scale dimensions directly and examined whether similar street views can serve as a reference for its judgement [@ma]. They used a CLIP model to retrieve street views similar to the target photo and wrote the text descriptions and human ratings of these views into the prompt as prior knowledge. Claude-3.7-Sonnet reached an *R*² of 0.368 without prior knowledge and 0.760 with it. Among the conventional machine learning models trained on 24 features, the random forest had the highest test *R*², 0.225. The study split the data 80/20 at random, so neighbouring street views may appear in both the training set and the test set.

## 2.3 Street-view assessment tools

Existing tools already combine the automatic assessment of street views with human checks. SAGAI selects points along the OpenStreetMap road network, retrieves Google Street View images, assesses them according to a prompt, and aggregates and maps the results by point and by street segment. Its authors drew a stratified random sample of the predictions in Nice and Vienna and compared it item by item with manual annotations to test the urban–rural scene classification, the count of visible shopfronts and the estimate of pavement width [@sagai]. StreetLens generates prompts from the codebook and survey protocol supplied by the researcher and can use the manual annotations of existing surveys as examples. Researchers can review the judgements of the model against existing human coding and read the reasons that the model gives [@streetlens].

The human reference varies by task (Table 1). Observers can count shopfronts or grade pavement condition using a common protocol. The restorative quality of a view depends on how an observer feels about it. Alongside a comparison of model scores and residents’ ratings for the same photos, we need to know how well the model predicts ratings in areas excluded from training.

Table: **Table 1.** Comparison with related work.

| Work | Images | What is assessed | Validation | Reusable output |
|:----------|:-------------|:----------------------|:--------------------|:-----------|
| Li et al. 2015 [@li] | Google Street View | Green view index computed from colour | No human ratings involved | Method description |
| Han et al. 2023 [@han] | Baidu street view, Nanshan, Shenzhen, about 440,000 images | 15-item restorative components scale, random forest prediction | 25 raters, 50 images each, two thirds used for training | Segmentation code |
| Lei et al. 2025 [@lei] | Baidu street view, Huangpu, Shanghai, about 160,000 images | Restorative components scale, combined with street accessibility analysis | 30 raters, 500 images each, two thirds assigned at random to training | Not stated in the paper |
| Kang et al. 2025 [@kang] | Baidu street view, Liwan, Guangzhou, 1,516 positions | Four dimensions of the Perceived Restorativeness Scale, random forest prediction | 200 photos, about 260 valid questionnaires, 70/30 split into training and test | Not stated in the paper |
| Ma and Kwan 2026 [@ma] | Baidu street view, Shenzhen | PRS-11 scores, conventional features compared with a VLM | 122 raters, photos split 80/20 at random | Published data and code |
| SAGAI 2025 [@sagai] | Google Street View in Nice and Vienna | Urban–rural classification, shopfront count, pavement width estimate | Stratified random sample compared with manual annotations | Open-source Python scripts and Colab notebook |
| StreetLens 2025 [@streetlens] | Google Street View in the demonstration | Local features such as pavement condition, rated using a codebook | Model judgements reviewed against existing human coding | Colab notebook |
| **This project** | Georeferenced street-view photos of Shenzhen and Milan | Three visual indicators and four VLM scores | {{sz.matched}} Shenzhen photos, human ratings predicted by spatial block, paired differences reported with intervals | Python package, two notebooks, tests and manual |

# 3 Project innovations

PyRestore combines automated street-view assessment with human ratings to estimate the restorative quality of streets. Each photo links a location to a set of scores.

1. **Photo-level link between visual indicators and perception scores.** The visual indicators, VLM scores and coordinates of each photo are stored in one row. Users can export the results as a GeoPackage, or click a point on the map to view the scores next to the original photo.
2. **Spatial validation.** For the {{sz.matched}} Shenzhen photos, PyRestore uses the same spatial blocks to compare visual indicators, VLM scores and their combination. It reports paired differences in *R*² with uncertainty intervals. Only training blocks supply human ratings for the retrieval of similar photos.
3. **Open street-view case.** The {{mi.n}} photos of the Milan case are distributed with the repository under CC BY-SA 4.0, with an attribution for each photo. Users can work from the stored scores and reproduce the process from reading the photos and merging the indicators to producing the interactive map.

# 4 Project development

## 4.1 Requirements analysis

Researchers need to extract visual features from photos, estimate how restorative a street looks and inspect both results on a map. Table 2 translates the project brief into eight requirements and records how each was verified.

Table: **Table 2.** Implementation and verification of the eight project requirements.

| Requirement | Module | Verification | Results |
|:----------------|:---------------|:---------------------------|:-------------|
| R1 Read georeferenced street-view images | `manifest.py` | Automated tests: errors for missing columns, duplicate identifiers, out-of-range coordinates and missing photo files | Section 4.2, Table 8 |
| R2 Compute visual indicators | `cv.py` | Automated tests; comparison with published class shares on another batch of {{other.n}} street views | Section 4.3, Figure 3 |
| R3 Obtain scores from a VLM | `vlm.py`, `cache.py`, task file | Mocked service replies to check score ranges and error handling; count of valid scores in both cases | Section 4.4, Figure 8 |
| R4 Merge both kinds of result into one table | `harmonise.py`, `pipeline.py` | Automated tests: one-to-one join, failed rows kept with a status | Section 4.5, Figure 15 |
| R5 Machine learning analysis | `benchmark.py`, `validate.py` | Automated tests, including checks against information leakage | Section 4.6, Tables 11 and 12, Figure 14 |
| R6 Interactive visualisation | `map.py`, upload page `upload_app.py` | Automated tests: pop-up content, colour range, scale bar and north arrow; the upload page sends no photo without consent and removes metadata before sending | Section 4.7, Figure 16; Section 5.7, Figure 11 |
| R7 Case based on open street-view data | Data of the Milan case, notebook 02 | Notebook 02 runs automatically after every push | Section 6.5 |
| R8 Notebooks and documentation | Two notebooks, README, user manual | Both cases run by following the installation instructions and are checked again automatically after every push | Section 4.8, Appendix A |

PyRestore scores individual photos. Separate records for different visits to the same place preserve the link between each score and the view it describes. The segmentation model and the VLM are pretrained, so users can analyse their own photos without training a model.

## 4.2 Data sources

The Shenzhen case uses the public data package of Ma and Kwan [@ma]. Its rating table has {{sz.rows}} rows and gives, for each photo, the mean human rating on each of the four PRS-11 dimensions, rescaled to the range 0 to 1. Matching coordinates rounded to five decimal places linked {{sz.matched}} rows to photos supplied by the authors. The validation uses the records of these {{sz.matched}} photos, comprising class shares, VLM scores and human ratings. The retrieval of similar photos uses the image vectors in the data package, and the text descriptions are used in a supplementary analysis. The Baidu street-view photos may not be redistributed, and users can reproduce the validation from the tables stored in the repository.

The Milan case uses street-view photos from the open platform KartaView. The selection area is a circle with a radius of 800 m centred on a point between Porta Venezia and the park Giardini Indro Montanelli. To limit seasonal differences, the selection was restricted to the {{mi.candidates}} photos of a single drive. A script removed {{mi.blurred}} blurred photos with a sharpness threshold, then kept, in the order of capture, the photos at least 50 m away from all photos already selected, and cropped the car bonnet from the bottom of each image. The final set has {{mi.n}} photos, of which the {{mi.n.park}} within 60 m of the park boundary are classed as park edge and the other {{mi.n.street}} as street.

Human ratings must correspond one to one to the photos being tested (Table 3). In the Shenzhen survey, 122 residents took part and each photo received at least 20 ratings [@ma]. No public PRS-11 ratings were found for the Milan photos. The Shenzhen case is therefore used to test predictive ability, and the Milan case to demonstrate how open street-view data are processed and displayed.

Table: **Table 3.** Comparison of the two cases.

| Item | Shenzhen | Milan |
|:--------------|:----------------------|:----------------------|
| Photo source | Baidu street view, supplied by the data authors | KartaView, open platform |
| Number of photos | {{sz.matched}} | {{mi.n}} |
| Human ratings | PRS-11, at least 20 ratings per photo | None |
| Photo licence | No redistribution, tables only in the repository | CC BY-SA 4.0, distributed with the repository |
| Visual indicators | Taken from the class shares in the data package | Computed with the segmentation model of this project |
| Model used for the VLM scores | Photos `gpt-5.4-mini`, text descriptions `gpt-6-luna` | `gpt-6-luna` |
| Role in this project | Validation | Demonstration |

The Milan case serves as a demonstration only, and its scores are not compared with those of Shenzhen.

The single-photo example in Figure 2 comes from Wikimedia Commons, was taken in Piazza Leonardo da Vinci in Milan and is licensed under CC BY-SA 3.0. The photo contains both trees and lawn, which makes it suitable for explaining how the two are classified in semantic segmentation. The MIT licence of the repository applies to the code, and the terms for the photos and data tables are given in their respective source notes.

## 4.3 Visual indicators

The visual indicators of the Milan photos are extracted with SegFormer-B0 [@segformer]. This lightweight model was trained on the Cityscapes dataset and runs on a computer without a dedicated graphics card. The model assigns each pixel to one of 19 classes, and the toolbox divides the number of pixels in the specified classes by the total number of pixels in the photo to obtain three visual indicators (Table 4).

Table: **Table 4.** Definitions of the three visual indicators.

| Indicator | Column | Definition |
|:----------|:----------|:------------------------------------|
| Green view index | `GVI` | Share of the vegetation class |
| Sky share | `SVF` | Share of the sky class |
| Enclosure | `enclosure` | Sum of the shares of the building, wall and fence classes |

The three indicators describe the greenery, the sky and the enclosure by buildings in the field of view. They correspond to the visual cues named in the VLM scoring prompt, so users can refer to them to check which features of the street view a score relates to.

The meaning of the indicators depends on the class definitions and the viewing angle. The segmentation model assigns trees and shrubs to vegetation and grass to terrain. The lawn in the foreground of Figure 2 covers {{ex.terrain}}% of the image and is not counted in the green view index. The sky share describes only the area of sky in a forward-looking photo and differs from the sky view factor of urban climatology, which is defined on a hemispherical view. Figure 3 shows the image regions behind the three indicators in Milan street views.

![**Figure 3.** Semantic segmentation of three Milan photos: those with the highest green view index, sky share and enclosure among the {{mi.n}}. Top row: the photos. Bottom row: the classes used by the three indicators are coloured and the rest is faded. Photos © KartaView contributors, CC BY-SA 4.0, car bonnet cropped.](fig02_segmentation_examples.jpg){width=17cm}

The Shenzhen case takes the class shares directly from the original data package and combines them into enclosure following the definition in Table 4. To check the extraction method, the project compared the output of SegFormer-B0 with the values published by the data authors on a further {{other.n}} street-view photos. The correlation coefficients for the shares of vegetation, sky and building were {{other.vegetation}}, {{other.sky}} and {{other.building}}, respectively.

## 4.4 Vision-language model scoring

The VLM views the original photos one at a time and gives a score between 0 and 1 for each of the four PRS-11 dimensions (Table 5). To focus the assessment on the current view, the prompt specifies the task, criteria and output format. It omits the city name, examples and scores for other photos. The Milan prompt reads as follows. The Shenzhen case defines the four dimensions in the same way, with a slightly different spelling of the returned fields.

```
You are an expert in environmental psychology assessing the psychological restorative
quality of an urban street-view image, grounded in Attention Restoration Theory (ART)
and the Perceived Restorativeness Scale (PRS-11).

Rate the scene on each of the four ART dimensions using a continuous score from
0.0 (not at all present) to 1.0 (very strongly present):

- being_away: a sense of being psychologically distant from daily routine and stressors
  (natural, tranquil, escapist qualities).
- coherence: how orderly, organised and easy to comprehend the scene is.
- scope: the sense of a connected, immersive environment large enough to explore (extent).
- fascination: effortlessly engaging, interesting features that hold attention.

Base your judgement on visible greenery, water, sky openness, visual order, building
enclosure and the overall atmosphere of the scene.

Respond with ONLY a JSON object and nothing else:
{"being_away": <float>, "coherence": <float>, "scope": <float>, "fascination": <float>}
```

Table: **Table 5.** The four dimensions in the prompt and their mean score.

| Dimension | Name in the prompt | Definition |
|:----------|:-------------|:----------------------------------------|
| Being away | `being_away` | How far the environment lets people set aside daily concerns and mental stress for a while |
| Coherence | `coherence` | Whether the scene is orderly and easy to understand |
| Scope | `scope` | Whether the elements of the scene form a connected space that can be explored |
| Fascination | `fascination` | Whether the scene holds attention effortlessly |
| Mean of four | Computed by the toolbox | Mean of the four scores |

The toolbox reads the four scores from the JSON object in the reply, confirms that all are present and within range, and then computes the mean of the four dimensions. If repeated requests still yield no valid reply, the toolbox keeps the record of the photo, notes the reason for the failure and moves on to the next photo.

Valid replies were obtained for all {{sz.matched}} Shenzhen photos and all {{mi.n}} Milan photos.

**Repeated scoring.** We scored 10 Milan photos twice and averaged the four scores for each photo in each run. Across these 10 photos, the mean absolute difference between runs was {{rep.mean.mad}} and the correlation was *r* = {{rep.mean.r}}. By dimension, the correlation was highest for being away (*r* = {{rep.away.r}}) and lowest for coherence (*r* = {{rep.coherence.r}}).

Users can also append the descriptions and human ratings of similar photos to the prompt to give the model a reference for its judgement. This option is off by default, and the similar photos are specified by the user.

## 4.5 Data merging and export

The photo identifier links the manifest, the visual indicator table and the VLM score table one to one. Before joining, the toolbox checks the identifiers in each table and, if any are missing or duplicated, stops and reports where the problem lies. The merged table keeps every photo in the manifest. Where a valid result is missing, the corresponding fields are left empty and the status column records the reason. Human rating columns that are merged in receive the prefix `human_`, which distinguishes them from the model scores.

The toolbox exports the merged table as CSV and as GeoPackage. The latter stores the capture positions as points in WGS 84 and can be loaded directly into GIS software. The quality report lists the numbers of successes and errors, and the run record states the task version, the model and the software version. An existing visual indicator table or VLM score table can be passed directly to the merge, which avoids repeated computation.

## 4.6 Validation methods

**Agreement.** In the Shenzhen case, the Pearson correlation coefficient (*r*) measures the linear association of the visual indicators or the VLM scores with the human ratings. For a given dimension, the mean difference shows whether the model scores are higher or lower overall, and the ratio of standard deviations shows whether the two sets of scores are similarly dispersed. Neighbouring photos tend to show similar scenes, so the intervals in this report are obtained by resampling spatial cells. The {{sz.matched}} positions fall into {{anchor.cells}} cells of 0.05° (about 5 km) on a side. Cells are drawn with replacement {{anchor.resamples}} times, and the 2.5th and 97.5th percentiles of the statistic are taken as the limits of the 95% interval.

**Prediction for held-out spatial blocks.** A random split may put neighbouring views in the training and test sets, leading to overly optimistic estimates of predictive performance [@roberts]. To simulate an unsurveyed area, we sorted the {{sz.matched}} photos by longitude and divided them into five spatial blocks of {{anchor.blocksize}} photos each, from west to east. We held out each block in turn, using the other four to select parameters and fit the model. The target for each photo in the held-out block was the mean human rating across the four dimensions.

Under the same division into blocks, models were trained on the three visual indicators, on the four VLM scores and on all seven features. Ridge regression handles the correlation between features by penalising large coefficients, and random forests were used to examine non-linear relations. The baseline is the mean human rating of the training blocks. The {{sz.matched}} held-out predictions were pooled to compute the coefficient of determination (*R*²) and the root mean square error (RMSE). To compare two feature sets, the paired difference in *R*² was computed on the same resampled cells, with the predictions kept fixed. For every feature set, the *R*² of the random forest was lower than that of the corresponding ridge regression. The text therefore reports ridge regression, and the full results are provided with the repository.

**Two uses of human ratings from similar photos.** Previously rated views can help assess a new location [@ma]. We identified visually similar photos by comparing their CLIP image vectors using cosine similarity. The first approach derives a single predictor, the prior rating. For each similar photo, we took the mean human rating across the four dimensions, then averaged these means across the retrieved photos. The regression uses this prior rating alone or alongside the four VLM scores. The training data determine how many photos to retrieve. When using both types of score, ridge regression selected {{prior.k.main}} similar photos in {{prior.k.main.folds}} of the five folds.

The second approach supplies descriptions and human ratings of similar photos as prior knowledge in the prompt. Here the model reads published descriptions of the street views. One version of the prompt gives only the description of the target view. The other adds descriptions of 10 similar photos and their human ratings on the four dimensions. Each version yields four scores per description. We fitted one regression per version using all four scores to predict human ratings for the same held-out photos. A third regression combined the description scores obtained with prior knowledge and the four image-based VLM scores.

To keep the human ratings of the area being predicted out of training, the retrieval is subject to two restrictions. First, the whole spatial block that contains a photo is excluded when similar street views are retrieved for that photo. Second, the held-out block is excluded throughout training, so each training photo can retrieve only from the other three training blocks.

To examine the effect of the number of local ratings, an equal number of rated photos was additionally retained at random in each training block. Two ridge regressions used the same retained photos and tested predictive performance before and after the prior rating was added. Photos that were not retained took no part in fitting or retrieval, and {{few.draws}} draws were made at each sample size.

## 4.7 Spatial analysis and mapping

Global Moran's *I* measures whether the scores at neighbouring positions are spatially clustered. The neighbourhood of each position consists of its 8 nearest points, and the *p* value is obtained from 999 random permutations.

The toolbox provides two kinds of interactive map that open in a browser. The point map colours the positions by score and gives an overview of the distribution. The photo map used in the Milan case also offers a pop-up with the original photo, the score of each dimension, the three visual indicators, the attribution and a link to the source. Both maps carry a scale bar, a north arrow and the colour range. The static maps in the report are drawn with GeoPandas and Matplotlib.

## 4.8 Development tools and software quality

Table 6 lists the software used for image analysis, spatial computation and mapping, together with the development platforms. The code is managed with Git, and the charts, maps and specification diagrams are generated by scripts. When the report is built, the program reads the values of the analysis directly from the result tables.

Table: **Table 6.** Software, drawing tools and platforms. Versions are those of the locked project environment.

{{table:tools}}

The eight requirements in Table 2 are verified by automated tests, by running the cases and by comparing results. The {{check.tests}} automated tests cover {{check.coverage}}% of the package code and replace the external service and the models with mocked replies and segmentation outputs. After every push, GitHub Actions checks the code style, runs the tests and executes both notebooks. After installing the software as described, readers can reproduce both cases from the stored tables without a key.

# 5 Specification documents

## 5.1 Use cases

Figure 4 and Table 7 present the four use cases of the package. Reproducing the Shenzhen validation (UC1) and inspecting places on the map (UC4) rely only on the material in the repository. Scoring new photos (UC2) requires permission to send the photos and can also be done through the upload page (Section 5.7). Repeating a run from the cache (UC3) reads the stored scores directly.

![**Figure 4.** UML use case diagram of PyRestore. The user takes part in four operations, and the external VLM service takes part in scoring new photos.](fig_use_case.png){width=15.9cm}

Table: **Table 7.** The four use cases.

| Use case | Precondition | Main steps | On error | Result |
|:----------|:-------------|:--------------------------|:-----------------|:-----------|
| **UC1** Reproduce the Shenzhen validation | Package installed, data tables of the repository available | Run notebook 01, merge the stored tables, compare with the human ratings and compare models by spatial block | A missing table or column is reported with the name of the file or column | Score comparison and prediction results for Shenzhen (Tables 9 to 12, Figures 12 to 14) |
| **UC2** Score new photos | Photos, manifest, key and a configuration file that allows photos to be sent; segmentation dependencies installed or a visual indicator table at hand | Call `run_task`, obtain the visual indicators and scores, merge and export the results | Stops on invalid input; a photo whose scoring fails is marked `error` and the remaining photos are processed | `indicators.csv` and `indicators.gpkg`, one row per photo, with status |
| **UC3** Repeat a run from the cache | UC2 completed, cache complete, photos and identifiers, task, model and request settings unchanged | Call `run_task` again, optionally in offline mode | In offline mode, a photo without a cached record is marked as an error | Stored scores are read and no request is sent to the service |
| **UC4** Inspect places on the map | An existing photo map, or a merged table with scores and the photo files; browser with internet access | Open the map page or create the map with `photo_map`, move the pointer over a point and click it | Map creation stops and names the file if a photo is missing | Pop-up with photo, scores, indicators, attribution and source link |

## 5.2 Block diagram

Figure 5 traces four inputs through the main program to the output tables, spatial data and maps. It also shows how the model comparison uses these outputs.

![**Figure 5.** Block diagram of PyRestore. The blue dashed frame contains the main modules called by `run_task`. Outside the frame, `benchmark.py` uses the merged table to compare models.](fig03_block_diagram.png){width=17cm}

The manifest identifies the photos to be processed and their positions. The configuration file records the model and the run settings, and the task file defines the prompt and the output fields. Keeping the two apart allows the same scoring rules to be reused on different datasets. For validation, users can also supply a table of human ratings that corresponds one to one to the photos.

The main program first checks the input, then reads or computes the visual indicators and VLM scores, merges the tables and, where requested, compares the scores with the human ratings and draws the map. The block prediction starts from a merged table that contains human ratings and reads the image vectors only when similar photos are retrieved, so it can run independently of the image processing.

## 5.3 BPMN process

Figure 6 uses BPMN 2.0 to represent the collaboration between the user, PyRestore and the external VLM service. The user and the software each occupy a lane, the external service forms a separate pool, and photos, prompts and replies pass between the pools as messages.

![**Figure 6.** BPMN 2.0 process for the batch scoring of street-view photos. Solid lines show the sequence flow within a pool, and dashed lines the message flow to and from the VLM service. The three horizontal bars below the scoring task mark a task that is performed once per photo, in sequence. Orange tasks require human ratings. On invalid input, the process returns to the user.](fig04_bpmn.png){width=15.9cm}

If the manifest lacks a column, repeats an identifier or contains out-of-range coordinates, the whole batch cannot be merged reliably, and the program stops before any computation and asks the user to correct the input. If only the scoring request of one photo fails, the program records the reason in the row concerned and continues with the remaining photos.

The Shenzhen case starts from the stored visual indicator and VLM score tables, merges them, compares them with the human ratings and then runs the model comparison separately. The Milan case produces the photo map in a separate step once the main program has completed the merge. The spatial analysis in the main program requires more valid scores than nearest neighbours and scores that are not all equal. When these conditions are not met, the run record states why the step was skipped.

## 5.4 ER data schema

Figure 7 centres on the photo manifest and shows how the per-photo records are linked through the photo identifier `capture_id`.

![**Figure 7.** Entity–relationship diagram of the data involved in one run, with file names, keys and main columns. The ends of the connectors give the cardinalities. PK is a primary key and FK a foreign key. Orange marks tables that exist for one city only, blue the manifest, the visual indicator table and the VLM score table, green the merged output table and the run record, and grey the task file and the cache.](fig05_er_diagram.png){width=17cm}

Each photo in the manifest corresponds to at most one row of visual indicators and one row of VLM scores and occupies exactly one row of the merged table. CSV files do not themselves enforce unique identifiers, so the software checks this condition when merging. In the cache, the primary key of the database distinguishes the photo, task, model and request settings used for each score.

The human rating table of Shenzhen and the attribution table of Milan supply the additional information needed for validation and for mapping, respectively. Table 8 lists the main fields and their value ranges, and the user manual lists the contents by output file.

Table: **Table 8.** Data dictionary of the main columns.

| Column | Type | Unit or range | Empty when | Meaning |
|:-------------------|:------|:--------------|:-----------|:-------------------|
| **Input: manifest.csv** | | | | |
| `capture_id` | Text | Unique | Never | Photo identifier that links the per-photo tables |
| `site_id`, `image_path` | Text | Path relative to the manifest file | Never | Place identifier; photo file (JPEG or PNG) |
| `lon`, `lat` | Number | Degrees, WGS 84 | Never | Position of the camera |
| `captured_at`, `heading`, `source`, `licence` | Text or number | | May be empty | Capture time, heading, source and licence, kept as given |
| **Optional input: human rating table reference.csv (Shenzhen)** | | | | |
| `Being-away`, `Coherence`, `Scope`, `Fascination`, `Average` | Number | 0 to 1 | Never | Mean PRS-11 ratings of each photo and the mean of the four dimensions |
| **Output: visual indicator table cv_features.csv** | | | | |
| `GVI`, `SVF`, `enclosure` | Number | Pixel share, 0 to 1 | On error | Green view index, sky share, enclosure |
| `seg_road` … `seg_bicycle` | Number | 0 to 1, the 19 columns sum to 1 | On error; not in the Shenzhen table | Share of each Cityscapes class |
| `cv_status`, `cv_error` | Text | `ok` or `error`, reason for the error | Reason empty on success | Status of the visual indicator computation and error message |
| **Output: VLM score table vlm_scores.csv** | | | | |
| `vlm_being_away`, `vlm_coherence`, `vlm_scope`, `vlm_fascination` | Number | 0 to 1 | On error | The four scores in the reply |
| `vlm_restorative_average` | Number | 0 to 1 | On error | Mean of the four dimensions, computed by the toolbox |
| `task_id`, `vlm_model` | Text | | Model name never empty; older tables that are read in may lack `task_id` | Task and model that produced the scores |
| `prompt_hash` | Text | 16 hexadecimal digits | Never | Hash of the prompt, fields, model, provider and request settings |
| `cache_hit` | True/false | | When an existing score table did not record the cache status | Whether the reply came from the cache |
| `vlm_status`, `vlm_error` | Text | `ok` or `error`, reason for the error | Reason empty on success | Status of the VLM scoring and error message |
| **Output: merged table indicators.csv and indicators.gpkg (with all columns above)** | | | | |
| `image_sha256` | Text | 64 hexadecimal digits | When there is no photo file | Hash of the image content |
| `geometry` | Point | EPSG:4326 | Never | Built from `lon` and `lat`, in the GeoPackage only |
| **Output: comparison results and run record** | | | | |
| `pearson_r` with its interval, `mean_bias` | Number | −1 to 1 | Columns absent when no human rating table is supplied | Correlation with the human ratings, Fisher interval and mean difference |
| `global_moran_i`, `global_moran_p` | Number | *p* between 0 and 1 | When the map is skipped | Moran's *I* of the scores and permutation *p* value |
| `n_records`, `n_cv_error`, `n_vlm_error` | Number | Count | Never | Size of the run and numbers of failures |
| `spatial_note` | Text | | When the map is drawn normally | Reason why Moran's *I* and the map were skipped |
| **Milan only: attribution table attribution.csv** | | | | |
| `setting` | Text | `park edge` or `street` | Never | Whether the photo lies within 60 m of the park outline |
| `source_url`, `credit`, `licence` | Text | | Never | Source page, attribution and licence of the photo |

## 5.5 State diagram

Figure 8 shows the state transitions of a single photo from the cache lookup to a score or a recorded failure.

![**Figure 8.** UML state diagram of a VLM scoring request. The diagram starts after the photo has been read and the cache key built. Each arrow is labelled with the event, the condition and the action, and *k* is the number of attempts.](fig06_state_diagram.png){width=17cm}

The program looks up the cache by the photo identifier and content hash, the task, the model name and the request settings. The prompt counts among the request settings. When a matching record is found, the program reads the scores directly. Otherwise, it sends a request only if offline mode is off, the photo file exists, the configuration allows sending and a key has been set. Permission to send is off by default.

When the service times out or limits the request rate, the program waits longer before each new attempt, and it also retries when the format of the reply or the score values do not meet the requirements. A valid reply is written to the cache and the status of the row is set to `ok`. If a check fails, or the attempts are used up without a valid reply, the status is set to `error`, and users can decide how to proceed from the reason given in the adjacent column.

## 5.6 UML module diagram

Figure 9 marks, module by module, the dependencies inside the package and the entry points for external calls.

`pipeline` arranges the order of processing and calls seven modules. Among the other modules there are only two dependencies: the scoring module uses the cache, and the map module uses the shared colour scheme. This division makes it easy to test or reuse a single step. Users can process a whole batch of photos with `run_task`, compare models on an existing merged table with `benchmark.compare`, or create a photo map with `map.photo_map`. The upload page `upload_app.py` sits outside the package and calls functions of the five modules `config`, `manifest`, `cv`, `vlm` and `map` directly.

![**Figure 9.** UML module dependency diagram. The «module» boxes list the main operations, and the «notebooks and scripts» box lists the programs that use the package. Dashed arrows point from the user of a module to the module used. «import» denotes an import between modules, and «use» the use of a module by a notebook or script.](fig07_uml_modules.png){width=16.5cm}

## 5.7 User experience

Users select data and run the analysis in the notebooks and then view individual places on the map. Figure 10 shows how results and input errors are reported.

**Working through the notebooks.** Each step starts with a short explanation and displays its output below the code. Notebook 02 lets users load stored scores or request new ones. If scoring fails, the notebook notifies the user and loads the stored scores.

**Input and feedback.** Users specify the manifest, the task file and the configuration file in the function call. If the manifest lacks the latitude, the program states directly that the column `lat` is missing. After a run, users can read the number of failures from the quality report and then locate the photos concerned through the status columns.

![**Figure 10.** User interface and feedback. (a) Function call in the notebook (①) and the returned table (②). (b) Scores and the three visual indicators in the map pop-up (①), and the photo attribution and source link (②). (c) Function call with a manifest that lacks the latitude column (①), and the message that names the missing column `lat` (②). Photo © KartaView contributors, CC BY-SA 4.0. Base map © OpenStreetMap contributors.](fig_ux_panels.png){width=15.9cm}

**Map queries.** In the browser, moving the pointer over a point shows the photo identifier and the score, and a click opens the photo, the individual scores, the attribution and the source link. The legend states the colour range, and a note box states that the scores are model estimates.

**Upload page.** Users can select up to 50 JPG or PNG photos in a local browser window (UC2) without preparing a manifest or configuration file. The page applies the Milan selection rules (Section 4.2). It excludes unreadable files and flags blurred photos and those taken less than 50 m from a retained photo. Users can restore flagged photos before clicking Analyse. The page shows how many photos will be analysed and whether they will be sent for scoring. The three visual indicators are computed locally. Only with a key and explicit consent does the page send copies stripped of metadata to the VLM service, at the key owner’s expense. The downloadable CSV contains one row per analysed photo, including the four scores and their mean when available (Figure 11). Photos with coordinates also appear on a map. The page deletes temporary copies after analysis and does not cache scores. Scores may differ slightly on a repeat run (Section 4.4).

![**Figure 11.** The upload page running on the local computer. (a) Result table (③) obtained after ticking the consent box (①) and selecting two photos of the Milan case (②). After the photo name, the table lists the three visual indicators, the scores of the four dimensions and the mean of the four dimensions. (b) Pop-up of the map on the page, showing the second photo and the mean of its four scores. Photos © KartaView contributors, CC BY-SA 4.0. Base map © OpenStreetMap contributors.](fig_upload_page.png){width=15.9cm}

# 6 Results

## 6.1 Visual indicators and human ratings

In Shenzhen, all three visual indicators were only weakly correlated with the mean human rating across all four dimensions (Table 9). The green view index was positively correlated with the human ratings (*r* = {{t6.GVI.r}}), and sky share and enclosure were negatively correlated with them (*r* = {{t6.SVF.r}} and {{t6.enclosure.r}}, respectively).

Table: **Table 9.** The three visual indicators of the {{t7.n}} Shenzhen photos and their Pearson correlation with the mean human rating across all four dimensions. The 95% intervals are based on resampling spatial cells.

{{table:cv}}

Across the {{t7.n}} photos, views with more sky tended to show more road and less vegetation. Sky share correlated positively with road share (*r* = {{sky.road}}) and negatively with vegetation share (*r* = {{sky.vegetation}}).

## 6.2 VLM scores and human ratings

The correlation between VLM scores and human ratings varied by dimension (Figure 12, Table 10). For the mean of the four dimensions, the correlation was *r* = {{t7.mean.r}} (95% interval {{t7.mean.lo}} to {{t7.mean.hi}}). The correlation was highest for being away ({{t7.away.r}}), followed by scope ({{t7.scope.r}}) and fascination ({{t7.fascination.r}}). It was lowest for coherence ({{t7.coherence.r}}), where the lower limit of the interval was {{t7.coherence.lo}}.

![**Figure 12.** VLM scores and human ratings of the {{t7.n}} Shenzhen photos. Each point is one photo, with the human rating on the horizontal axis and the VLM score on the vertical axis. The orange line is the least-squares fit, the dashed line marks equality, and the cross marks the means of the two sets of scores with one standard deviation on either side. Pearson *r* and its 95% interval from resampling spatial cells are given below the title of each panel.](fig08_vlm_vs_human.png){width=16.5cm}

Table: **Table 10.** VLM scores compared with human ratings for the {{t7.n}} Shenzhen photos. The mean difference is the VLM mean minus the human mean, and the SD ratio is the standard deviation of the VLM scores divided by that of the human ratings. The 95% intervals are based on resampling spatial cells.

{{table:vlm}}

Although being away had the highest correlation, it also had the largest absolute mean difference between the two sets of scores. Taking VLM scores minus human ratings, the mean differences were {{t7.away.diff}} for being away and {{t7.fascination.diff}} for fascination, against {{t7.coherence.diff}} for coherence and {{t7.scope.diff}} for scope. The positive and negative differences partly cancel in the average, so the difference for the mean of the four dimensions was only {{t7.mean.diff}}.

VLM scores varied less than human ratings. Across the four dimensions, the standard deviation of the VLM scores was {{t7.sdpct.min}}% to {{t7.sdpct.max}}% of that of the human ratings, and the proportion for the mean of the four dimensions was {{t7.sdpct.mean}}%.

On a common colour scale, the map of the human ratings has more points near the two ends of the colour bar (Figure 13), in line with the larger standard deviation of the mean of the four dimensions ({{t7.mean.vlmsd}} for the VLM scores and {{t7.mean.humansd}} for the human ratings). Both sets of scores were slightly clustered in space. Moran's *I* was {{moran.vlm}} for the VLM scores and {{moran.human}} for the human ratings, and the *p* value of the permutation test was {{moran.vlm.p}} in both cases.

![**Figure 13.** Scores at the same {{t7.n}} photo positions in Shenzhen: (a) mean of the four VLM scores, (b) mean of the four dimensions of the human ratings, on the same colour scale. Human ratings: Ma and Kwan [@ma]. District boundaries: DataV.GeoAtlas, distributed with its data package and used as a backdrop only. The projection is WGS 84 / UTM zone 50N (EPSG:32650), and the coordinates on the frame are longitude and latitude.](fig10_shenzhen_maps.png){width=16cm}

## 6.3 Prediction for held-out blocks

In predicting the human ratings of individual photos in held-out blocks, ridge regression on the four VLM scores performed better than ridge regression on the three visual indicators (Table 11, Figure 14a). With the three visual indicators alone, the *R*² on the held-out spatial blocks (out-of-block *R*² in the figures) was {{t8.cv.ridge.r2}}, with a 95% interval of {{t8.cv.ridge.lo}} to {{t8.cv.ridge.hi}}.

Table: **Table 11.** Prediction of the mean human rating across all four dimensions from image features and the prior rating of Shenzhen street views. All rows except the baseline of the training-block mean use ridge regression. *R*² and RMSE are computed from all {{t7.n}} held-out predictions, and the 95% intervals come from resampling spatial cells. The last five columns give the *R*² of each spatial block from west to east, computed block by block, with {{anchor.blocksize}} photos per block. The prior rating is taken from the human ratings of similar photos in the training blocks.

{{table:image}}

With the four VLM scores, *R*² was {{t8.vlm.ridge.r2}}, which is {{u:d.vlm-cv.ridge}} higher than with the visual indicators alone, and the 95% interval of the paired difference was {{d.vlm-cv.ridge.lo}} to {{d.vlm-cv.ridge.hi}}.

Adding the three visual indicators to the VLM scores gave an *R*² of {{t8.both.ridge.r2}}. Computed from the unrounded *R*² values, the paired difference was {{u:d.both-vlm.ridge}} (95% interval {{d.both-vlm.ridge.lo}} to {{d.both-vlm.ridge.hi}}). The interval includes zero, so it remains uncertain whether adding the visual indicators improves the prediction. The two kinds of feature may reflect partly the same image information. For example, the correlation between the mean of the four VLM scores and the green view index was {{anchor.vlm-gvi}}.

![**Figure 14.** Ridge regression predictions for the {{t7.n}} Shenzhen photos. (a) Image features and the prior rating. (b) Feature sets based on description scores. In the upper part, dots give the *R*² computed from all held-out predictions pooled, and short grey vertical lines the *R*² of each spatial block. The lower part shows the paired differences. Horizontal lines are 95% intervals, and the number of features is given in parentheses.](fig09_model_comparison.png){width=15.9cm}

## 6.4 Effect of prior knowledge

Adding the human ratings of similar photos in the training blocks improved the prediction for held-out blocks (last two rows of Table 11). With the prior rating alone, *R*² was {{t8.prior.ridge.r2}}. With the prior rating and the four VLM scores together, *R*² was {{t8.vlmprior.ridge.r2}}, which is {{u:d.vlmprior-vlm.ridge}} higher than with the VLM scores alone (95% interval {{d.vlmprior-vlm.ridge.lo}} to {{d.vlmprior-vlm.ridge.hi}}).

When {{few.n80.perblock}} rated photos were retained at random in each training block, the median *R*² was {{few.n80.vlm}} before and {{few.n80.both}} after the prior rating was added, with an improvement in every one of the {{few.draws}} draws. When only {{few.n40.perblock}} photos were retained per block, the prediction improved in {{few.n40.helps}} of the {{few.draws}} draws.

In the experiment with description scores, the model first read only the description of the target street view. Predicting the human ratings from the resulting four description scores gave an *R*² of {{t8.text.ridge.r2}} (Table 12, Figure 14b). After the descriptions and human ratings of 10 similar photos were added to the prompt, *R*² rose to {{t8.textprior.ridge.r2}}, a paired difference of {{u:d.textprior-text.ridge}} (95% interval {{d.textprior-text.ridge.lo}} to {{d.textprior-text.ridge.hi}}). When the regression model additionally included the four VLM scores, *R*² was {{t8.textpriorvlm.ridge.r2}}, which is {{u:d.textpriorvlm-textprior.ridge}} higher than in the second row of Table 12 (95% interval {{d.textpriorvlm-textprior.ridge.lo}} to {{d.textpriorvlm-textprior.ridge.hi}}).

Table: **Table 12.** Ridge regression predictions based on description scores. The first two rows differ in whether the prompt contains the descriptions and human ratings of similar photos. The third row adds the four image scores to the second. The columns are as in Table 11.

{{table:text}}

Ma and Kwan reported an *R*² of 0.760 for a model with prior knowledge under a random split [@ma]. This project splits the photos by spatial block, excludes the held-out block when similar photos are retrieved, and uses different models and inputs, so the *R*² values of the two studies are not directly comparable.

Predictive performance also varied with location. In Tables 11 and 12, every model that uses the human ratings of similar photos has its lowest *R*² in the westernmost spatial block.

## 6.5 Milan case

Valid visual indicators and VLM scores were obtained for all {{mi.n}} Milan photos, each of which corresponds to one row of the merged table and one point on the interactive map. Figure 15 shows the merged table and the quality report.

![**Figure 15.** Output of the Milan run. (a) First five rows of the merged table, one row per photo: coordinates, the three visual indicators and status above, and the four VLM scores, the mean of the four dimensions and status below. (b) Quality report: the visual indicators and VLM scores succeeded for all {{mi.n}} photos, and the number of errors is zero.](fig_run_outputs.png){width=15.9cm}

On this drive, photos at the park edge generally had a higher green view index and a higher mean of the four VLM scores than those in the surrounding streets. Across all photos, the mean green view index was {{mi.gvi.mean}} and the mean enclosure {{mi.enclosure.mean}}. The mean green view index was {{mi.park.gvi}} for the {{mi.n.park}} park-edge photos and {{mi.street.gvi}} for the {{mi.n.street}} street photos. The corresponding mean VLM scores across all four dimensions were {{mi.park.score}} for the park-edge photos and {{mi.street.score}} for the street photos. Across all photos, the correlation between the mean of the four VLM scores and the green view index was {{mi.score-gvi.r}}.

On the map, the brighter points lie along the southern edge of the park (Figure 16a). A click on the point with the highest mean of the four dimensions opens a pop-up that shows a tree-lined street beside the park (Figure 16b). For this photo, the mean of the four VLM scores was {{mi.top.score}} and the green view index {{mi.top.gvi}}.

![**Figure 16.** Maps of the Milan case. (a) The {{mi.n}} photos coloured by the mean of the four VLM scores; the dashed line is the outline of the park. The colour range of 0.30 to 0.60 is set to the scores of this area, whereas the scale itself runs from 0 to 1. (b) Screenshot of the pop-up of the interactive map for the photo with the highest mean of the four dimensions, showing from top to bottom the photo identifier, the mean of the four dimensions, the scores of the four dimensions, the three visual indicators and the attribution. Photos © KartaView contributors, CC BY-SA 4.0. Base map and park outline © OpenStreetMap contributors; the base map is in Web Mercator (EPSG:3857).](fig11_milan_demo.jpg){width=15.9cm}

# 7 Conclusions

## 7.1 Main findings

Across {{sz.matched}} Shenzhen photos, human ratings showed a weak positive correlation with the green view index and weak negative correlations with sky share and enclosure. With these three indicators, ridge regression achieved an out-of-block *R*² of {{t8.cv.ridge.r2}}. Using the four VLM scores instead raised *R*² to {{t8.vlm.ridge.r2}}. Correlation with human ratings was highest for being away and lowest for coherence. Adding human ratings of similar photos from the training blocks increased *R*² to {{t8.vlmprior.ridge.r2}}. Even with only {{few.n80.perblock}} rated photos per training block, every draw showed an improvement.

PyRestore links photos, visual indicators and VLM scores to specific locations. Researchers can use the map to find street views with high or low scores, check the original photos, and then choose places for field visits and questionnaire surveys. Where local human ratings already exist, the block validation can also show, before a survey is extended, whether the ratings of similar street views improve the prediction.

## 7.2 Limitations

1. **Survey population.** The {{sz.matched}} photos used for validation come from a single survey in Shenzhen, in which 122 local residents took part. Local survey data are still needed to establish whether the results of the block validation within the city hold for other cities or populations.
2. **Models and prompts.** Each set of scores was produced with a fixed model and prompt, and results with other models or prompts were not tested.
3. **Prior knowledge.** The retrieval of similar street views depends on human ratings that already exist locally. The effect of writing these ratings into the prompt was tested only in the text description task.
4. **Data availability.** The Milan photos have no corresponding human ratings, so the predictive accuracy of the models there cannot be assessed. The original Shenzhen images are currently unavailable, so their visual indicators are taken from the class shares in the data package and their VLM scores from the stored results.

## 7.3 Sustainable Development Goals

**Goal 3: Good health and well-being.** To help researchers choose survey locations, PyRestore estimates the restorative quality of street views on the four PRS-11 dimensions and tests these estimates against human ratings (Table 2, R3 and R5). Table 10 shows the differences in scores by dimension, and Tables 11 and 12 give the predictive performance of the models in held-out blocks. Public health researchers can use this information to plan resident questionnaires on whether everyday walking environments help people relax.

**Goal 9: Industry, innovation and infrastructure.** Planning agencies, universities and companies that analyse street-view imagery can reuse the same functions for photo processing and spatial data export (R1, R2, R4 and R8). The code is open under the MIT licence, and the scoring rules are stored separately from the model configuration. The {{check.tests}} automated tests and the automatic runs after every push confirm that both cases can be reproduced (Section 4.8). Users can first run the two notebooks supplied to check the output and then replace the photo manifest and the configuration file as described in Appendix A. The user manual covers, in order, installation, running the two cases, processing one's own photos, the output files, common errors and the interpretation of results.

**Goal 11: Sustainable cities and communities.** Target 11.7 concerns green and public spaces that everyone can use. The Milan map displays openly licensed photos from the park edge and nearby streets alongside their indicators and scores (R6 and R7, Figure 16). Planners and community organisations can select street segments for site visits from the map, import the points into a GIS and view them together with other data on public space. Residents can open the same map, look at the scores of the photos in their neighbourhood and, when street improvements are discussed, point to the segments they would like to see examined first. The steps for processing photos of other neighbourhoods are given in the user manual, and a small number of photos can be handled directly on the upload page (Section 5.7).

# References

[@who10]: World Health Organization, *World mental health today: latest data*. Geneva: WHO, 2025. <https://www.who.int/publications/i/item/9789240113817>

[@peen]: J. Peen, R. A. Schoevers, A. T. Beekman, and J. Dekker, "The current status of urban-rural differences in psychiatric disorders," *Acta Psychiatrica Scandinavica*, vol. 121, no. 2, pp. 84–93, 2010. <https://doi.org/10.1111/j.1600-0447.2009.01438.x>

[@who]: World Health Organization, "Mental health at work," fact sheet, 2026. <https://www.who.int/news-room/fact-sheets/detail/mental-health-at-work>

[@kimjob]: T. J. Kim and O. von dem Knesebeck, "Perceived job insecurity, unemployment and depressive symptoms: a systematic review and meta-analysis of prospective observational studies," *International Archives of Occupational and Environmental Health*, vol. 89, no. 4, pp. 561–573, 2016. <https://doi.org/10.1007/s00420-015-1107-1>

[@guan]: N. Guan, A. Guariglia, P. Moore, F. Xu, and H. Al-Janabi, "Financial stress and depression in adults: A systematic review," *PLOS ONE*, vol. 17, no. 2, art. e0264041, 2022. <https://doi.org/10.1371/journal.pone.0264041>

[@lonely]: WHO Commission on Social Connection, *From loneliness to social connection: charting a path to healthier societies*. Geneva: World Health Organization, 2025. <https://www.who.int/publications/i/item/978240112360/>

[@braithwaite]: I. Braithwaite, S. Zhang, J. B. Kirkbride, D. P. J. Osborn, and J. F. Hayes, "Air pollution (particulate matter) exposure and associations with depression, anxiety, bipolar, psychosis and suicide risk: A systematic review and meta-analysis," *Environmental Health Perspectives*, vol. 127, no. 12, art. 126002, 2019. <https://doi.org/10.1289/EHP4595>

[@beutel]: M. E. Beutel et al., "Noise annoyance is associated with depression and anxiety in the general population – the contribution of aircraft noise," *PLOS ONE*, vol. 11, no. 5, art. e0155357, 2016. <https://doi.org/10.1371/journal.pone.0155357>

[@thompson]: R. Thompson, E. L. Lawrance, L. F. Roberts, K. Grailey, H. Ashrafian, H. Maheswaran, M. B. Toledano, and A. Darzi, "Ambient temperature and mental health: a systematic review and meta-analysis," *The Lancet Planetary Health*, vol. 7, no. 7, pp. e580–e589, 2023. <https://doi.org/10.1016/S2542-5196(23)00104-3>

[@fischer]: S. Fischer, P. Ranacher, X. Sticher, A. Mibus, and K. Naegeli, "Cold season air temperature as predictor of psychological well-being and mental health," *Scientific Reports*, vol. 15, art. 17611, 2025. <https://doi.org/10.1038/s41598-025-02486-x>

[@kimsad]: K. Kim et al., "Global prevalence of seasonal affective disorder by latitude: A systematic review and meta-analysis," *Journal of Affective Disorders*, vol. 390, art. 119807, 2025. <https://doi.org/10.1016/j.jad.2025.119807>

[@stress]: World Health Organization, "Stress," questions and answers, 2026. <https://www.who.int/news-room/questions-and-answers/item/stress>

[@liston]: C. Liston, B. S. McEwen, and B. J. Casey, "Psychosocial stress reversibly disrupts prefrontal processing and attentional control," *Proceedings of the National Academy of Sciences*, vol. 106, no. 3, pp. 912–917, 2009. <https://doi.org/10.1073/pnas.0807041106>

[@ulrich]: R. S. Ulrich, R. F. Simons, B. D. Losito, E. Fiorito, M. A. Miles, and M. Zelson, "Stress recovery during exposure to natural and urban environments," *Journal of Environmental Psychology*, vol. 11, no. 3, pp. 201–230, 1991. <https://doi.org/10.1016/S0272-4944(05)80184-7>

[@markevych]: I. Markevych et al., "Exploring pathways linking greenspace to health: Theoretical and methodological guidance," *Environmental Research*, vol. 158, pp. 301–317, 2017. <https://doi.org/10.1016/j.envres.2017.06.028>

[@kang]: W. Kang, N. Kang, and P. Wang, "Predicting perceived restorativeness of urban streetscapes using semantic segmentation and machine learning: A case study of Liwan District, Guangzhou," *Buildings*, vol. 15, no. 20, art. 3671, 2025. <https://doi.org/10.3390/buildings15203671>

[@kaplan]: S. Kaplan, "The restorative benefits of nature: Toward an integrative framework," *Journal of Environmental Psychology*, vol. 15, no. 3, pp. 169–182, 1995. <https://doi.org/10.1016/0272-4944(95)90001-2>

[@pasini]: M. Pasini, R. Berto, M. Brondino, R. Hall, and C. Ortner, "How to measure the restorative quality of environments: The PRS-11," *Procedia – Social and Behavioral Sciences*, vol. 159, pp. 293–297, 2014. <https://doi.org/10.1016/j.sbspro.2014.12.375>

[@zheng]: S. Zheng, J. Wang, C. Sun, X. Zhang, and M. E. Kahn, "Air pollution lowers Chinese urbanites' expressed happiness on social media," *Nature Human Behaviour*, vol. 3, no. 3, pp. 237–243, 2019. <https://doi.org/10.1038/s41562-018-0521-2>

[@xiao]: Y. Xiao, D. Wang, and J. Fang, "Exploring the disparities in park access through mobile phone data: Evidence from Shanghai, China," *Landscape and Urban Planning*, vol. 181, pp. 80–91, 2019. <https://doi.org/10.1016/j.landurbplan.2018.09.013>

[@biljecki]: F. Biljecki and K. Ito, "Street view imagery in urban analytics and GIS: A review," *Landscape and Urban Planning*, vol. 215, art. 104217, 2021. <https://doi.org/10.1016/j.landurbplan.2021.104217>

[@han]: X. Han, L. Wang, J. He, and T. Jung, "Restorative perception of urban streets: Interpretation using deep learning and MGWR models," *Frontiers in Public Health*, vol. 11, art. 1141630, 2023. <https://doi.org/10.3389/fpubh.2023.1141630>

[@lei]: Y. Lei, Q. Li, J. Tian, J. Hu, and J. Jiang, "Measurement of spatial heterogeneity in street restorative perceptions and street refinement design," *Scientific Reports*, vol. 15, art. 19388, 2025. <https://doi.org/10.1038/s41598-025-02841-y>

[@ma]: H. Ma and M.-P. Kwan, "Measuring the psychological restorative quality of urban spaces: a vision language model-based method," *Scientific Reports*, vol. 16, art. 16534, 2026. <https://doi.org/10.1038/s41598-026-43360-8>

[@li]: X. Li, C. Zhang, W. Li, R. Ricard, Q. Meng, and W. Zhang, "Assessing street-level urban greenery using Google Street View and a modified green view index," *Urban Forestry & Urban Greening*, vol. 14, no. 3, pp. 675–685, 2015. <https://doi.org/10.1016/j.ufug.2015.06.006>

[@segformer]: E. Xie, W. Wang, Z. Yu, A. Anandkumar, J. M. Alvarez, and P. Luo, "SegFormer: Simple and efficient design for semantic segmentation with transformers," in *Advances in Neural Information Processing Systems*, vol. 34, pp. 12077–12090, 2021.

[@sagai]: J. Perez and G. Fusco, "Streetscape Analysis with Generative AI (SAGAI): Vision-language assessment and mapping of urban scenes," *Geomatica*, vol. 77, no. 2, art. 100063, 2025. <https://doi.org/10.1016/j.geomat.2025.100063> [arXiv:2504.16538](https://arxiv.org/abs/2504.16538).

[@streetlens]: J. Kim, L. Jang, Y.-Y. Chiang, G. Wang, and M. C. Pasco, "StreetLens: Enabling human-centered AI agents for neighborhood assessment from street view imagery," in *Proc. 1st ACM SIGSPATIAL International Workshop on Human-Centered Geospatial Computing*, pp. 15–19, 2025. <https://doi.org/10.1145/3764917.3771334> [arXiv:2506.14670](https://arxiv.org/abs/2506.14670).

[@roberts]: D. R. Roberts et al., "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure," *Ecography*, vol. 40, no. 8, pp. 913–929, 2017. <https://doi.org/10.1111/ecog.02881>

# Appendix A Software access and use

**Links.**

- Source code, data and notebooks: <https://github.com/GuojialeGeographer/2026GProject>
- Project page with the report, the slides, web versions of the notebooks and the interactive maps: <https://guojialegeographer.github.io/2026GProject/>
- [User manual](https://github.com/GuojialeGeographer/2026GProject/blob/main/USER_MANUAL.md) (`USER_MANUAL.md` in the repository)
- Interactive maps of [Milan](https://guojialegeographer.github.io/2026GProject/milan_map.html) (`docs/milan_map.html` in the repository) and [Shenzhen](https://guojialegeographer.github.io/2026GProject/shenzhen_map.html) (`docs/shenzhen_map.html`)

**First run.** With Python 3.10 or later and the environment manager uv, the following commands install the software and run the tests and both cases. They use the stored results by default, so no key or dedicated graphics card is needed.

```
git clone https://github.com/GuojialeGeographer/2026GProject.git
cd 2026GProject
uv sync --extra dev --extra app           # includes the page test
uv run pytest                             # {{check.tests}} tests
uv run python scripts/run_notebooks.py    # both notebooks
```

**Using your own photos.** Prepare a photo manifest and a run configuration. The settings are described in the user manual.

1. Write a manifest with the five columns `capture_id`, `site_id`, `image_path`, `lon` and `lat`.
2. Copy `config/new_city.yaml` to `my_city/config.yaml` and fill in the model name, the service label, the output folder, the cache file and the note on the data source.
3. To send photos to a model that accepts image input, copy `.env.example` to `.env` and enter the key. Once you have confirmed that the photos may be sent to this service, set `allow_remote_images` to `true` and make sure that `offline` is `false`.
4. Install the dependencies for extracting the visual indicators with `uv sync --extra dev --extra app --extra cv`, or pass an existing visual indicator table through `cv_features` in the call.

The photos are then processed with the following call.

```
from pyrestore import run_task
result = run_task("my_city/manifest.csv", "tasks/prs11.yaml", "my_city/config.yaml")
```

The output folder contains `indicators.csv`, `indicators.gpkg`, the visual indicator table, the VLM score table, the quality report and the run record. After a run, first check the numbers of successes and errors in `quality_report.csv`. Common errors and their remedies are listed in the user manual.

**Upload page.** A few photos can be processed on a local web page without a manifest or a configuration file. After starting the page, open the address shown on the command line in a browser on the same computer. The visual indicators require no key. For VLM scores, configure the key and model as described in Section 3.7 of the user manual and tick the consent box.

```
uv sync --extra dev --extra cv --extra app    # includes SegFormer dependencies
uv run streamlit run upload_app.py            # http://127.0.0.1:8501
```

**Repository layout.**

```
pyrestore/      manifest, cv, vlm, cache, harmonise, validate, map, pipeline, config,
                benchmark, plotstyle
tasks/          prs11.yaml, prompts/prs11.txt
config/         shenzhen.yaml, milan.yaml, new_city.yaml
data/shenzhen/  manifest, CV table, VLM scores, human ratings, image vectors, image
                descriptions and their scores, SOURCE.md (tables only)
data/milan/     {{mi.n}} photos, manifest, attribution, CV table, VLM scores, SOURCE.md
data/example/   the example photo of Figure 2 with its tables, SOURCE.md
notebooks/      01_shenzhen_validation.ipynb, 02_milan_demo.ipynb
scripts/        data processing, analysis, figures and notebook execution
tests/          {{check.tests}} tests
docs/           report, slides, figures, result tables, interactive maps, project page
report/         English and Chinese sources and build scripts
upload_app.py   local upload page (Streamlit)
```
