::: {custom-style="CoverSmall"}
Politecnico di Milano
:::

::: {custom-style="CoverSmall"}
MSc Geoinformatics Engineering
:::

::: {custom-style="CoverSmall"}
054183 GeoInformatics Project（5 CFU），2025/26 学年
:::

::: {custom-style="CoverTitle"}
基于街景图像的城市恢复性品质评估\
Python 工具箱
:::

::: {custom-style="CoverTitleEn"}
Python toolbox for urban restorative quality assessment from street-view imagery
:::

::: {custom-style="CoverSubtitle"}
PyRestore 项目报告
:::

::: {custom-style="CoverInfo"}
学生：Jiale Guo
:::

::: {custom-style="CoverInfo"}
指导教师：Prof. Daniele Oxoli，Prof. Lorenzo Gianquintieri
:::

::: {custom-style="CoverInfo"}
课程负责人：Prof. Mariagrazia Fugini
:::

::: {custom-style="CoverInfo"}
项目时间：2026 年 5 月至 12 月
:::

::: {custom-style="CoverInfo"}
源代码：<https://github.com/GuojialeGeographer/2026GProject>
:::

::: {custom-style="CoverInfo"}
项目页面：<https://guojialegeographer.github.io/2026GProject/>
:::

![](fig10_shenzhen_maps_zh.png){width=17cm}

::: {custom-style="CoverNote"}
深圳同一批 {{t7.n}} 个街景位置：（a）视觉语言模型评分的四维均值，（b）人工评分的四维均值。即正文的图 13。
:::

{{pagebreak}}

# 摘要

全球有超过 10 亿人受精神健康问题影响。城市居民的压力来自多个方面，包括工作负担、经济困难、孤独，以及空气污染、噪声和严寒酷暑。日常接触的环境也能帮助人恢复精力，观看自然景观就有助于缓解紧张。要了解哪些街景能给人这样的感受，逐处邀请多人填写问卷很难覆盖整座城市。利用街景图像可以扩大评估范围，但需要便于处理新照片的软件，也需要了解模型在未调查街区预测人工评分的能力。

PyRestore 是一个开源 Python 工具箱。它读入带坐标的街景照片，计算绿视率、天空占比和围合度，调用视觉语言模型（vision-language model, VLM）按简版感知恢复性量表（PRS-11）的四个维度评分，生成交互地图，并支持与人工评分的比较。在深圳 {{sz.matched}} 张照片中，绿视率与人工评分呈弱正相关（*r* = {{t6.GVI.r}}）。轮流留出整片城区，用岭回归预测该区照片的人工评分时，三项视觉指标的决定系数（*R*²）为 {{t8.cv.ridge.r2}}，改用四项 VLM 评分为 {{t8.vlm.ridge.r2}}，再加入训练区内相似照片的人工评分后升至 {{t8.vlmprior.ridge.r2}}。米兰案例用 {{mi.n}} 张开放街景照片演示了从照片到地图的全过程。研究者可在地图上对照照片与评分，选择值得实地走访的街道。

::: {custom-style="Keywords"}
**关键词：**街景图像，恢复性品质，语义分割，视觉语言模型，空间交叉验证，Python，GIS
:::

{{pagebreak}}

::: {custom-style="ContentsTitle"}
目录
:::

{{toc}}

{{pagebreak}}

# 1 引言

## 1.1 研究意义

城市居民的心理健康与日常生活条件密切相关。世界卫生组织估计，全球有超过 10 亿人受精神健康问题影响，其中焦虑和抑郁最为常见 [@who10]。一项汇总多地调查的研究发现，城市居民中情绪障碍和焦虑障碍的患病率高于乡村居民 [@peen]。就生计而言，有工作的人可能面临负荷过重和岗位不稳的压力 [@who]。前瞻性研究发现，担心失业和实际失业都与日后出现抑郁症状的风险升高有关 [@kimjob]。从家庭收支看，经济拮据与抑郁的关联在低收入人群中更为明显 [@guan]。日常生活中的另一种负担是孤独，全球约六分之一的人受其影响 [@lonely]。

生活环境同样可能带来压力。长期暴露于细颗粒物与抑郁风险升高有关 [@braithwaite]。噪声带来的困扰越强，抑郁和焦虑也越常见 [@beutel]。另一些压力随季节变化。热浪期间，因精神疾病就诊或住院的发生率比非热浪期间高 9.7% [@thompson]。在寒冷季节，气温较高时人们自评的压力较低 [@fischer]。冬季日照不足可能与季节性情感障碍有关，一项荟萃分析估计其合并患病率约为 5%，纬度越高，患病率也越高 [@kimsad]。压力大时，人容易焦虑、烦躁，难以集中注意力，还可能出现头痛等身体不适和入睡困难 [@stress]（图 1）。注意力的变化具有一定的可逆性。Liston 等发现，压力减轻一个月后，参与者的注意控制能力与对照组已无显著差异 [@liston]。

休息时所处的环境也关系到恢复的速度。在 Ulrich 等人的实验中，经历压力后观看自然景观的参与者比观看城市景观的参与者恢复得更快、更充分 [@ulrich]。城市绿色空间还可能减少有害环境暴露，为活动和交往提供场所 [@markevych]。街道是人们日常接触户外环境的场所 [@kang]，行道树、建筑界面和步行空间都可以通过规划设计加以调整。评价街道时，除了记录这些可见的要素，还需要了解眼前的景象在多大程度上让人感到可以放松、恢复精力。

![**图 1**　城市居民的压力来源与身心反应。蓝色列出社会经济和环境两类压力源 [@who; @kimjob; @guan; @lonely; @braithwaite; @beutel; @thompson; @fischer; @kimsad]，朱红色归纳情绪、注意力、睡眠和身体四方面的反应 [@stress; @liston]，绿色表示环境可能提供的恢复机会 [@ulrich; @markevych; @kang]。箭头表示文献报告的关联。](stress_schematic_zh.png){width=13.8cm}

## 1.2 恢复性品质的测量

环境心理学研究常用问卷记录这种感受。按照注意力恢复理论，有助于恢复的环境能让人暂时远离日常事务，自然而然地吸引注意，提供丰富而有条理的探索空间，并与人的活动需要相适应 [@kaplan]。简版感知恢复性量表（PRS-11）用十一道题衡量远离日常、连贯性、延展性和吸引力四个维度 [@pasini]。本项目用这四项评分描述人们从街道景观中感受到的恢复性品质。

多源地理时空大数据的出现，为在城市尺度上开展大范围评估提供了可能。Zheng 等用 2.1 亿条带位置的微博构建了 2014 年中国 144 个城市的每日幸福感指数，发现细颗粒物浓度较高时，微博中表达的幸福感较低 [@zheng]。Xiao 等利用上海的手机数据分析数百万人到访公园的时间和地点，发现不同地区的公园可达性存在差异 [@xiao]。带坐标的街景图像数据则记录了从街道上能看到的绿化、天空和建筑 [@biljecki]。深圳、上海和广州的研究请参与者评价部分街景，再根据画面内容估计其他地点的评分 [@han; @lei; @kang]。Ma 和 Kwan 进一步让视觉语言模型（VLM）按 PRS-11 的四个维度评价街景 [@ma]。

把这些方法用到新的街道调查时，研究者仍会遇到三个实际困难。首先，问卷需要逐点组织，每增加一个地点都要再请多人评价，城市中的多数街道因此没有人工评分。其次，照片、视觉指标、模型评分和坐标往往由不同的工具处理，结果分散保存，研究者需要自行编写程序逐张对应和核对。最后，调查通常只覆盖部分街区，模型用到其他街区是否可靠并不清楚。若随机划分照片，同一条街上相邻的两张可能分别进入训练集和测试集，由此得到的精度难以说明整片街区缺少调查时的情形。

PyRestore 针对这些困难，把照片处理、评分、检验和制图放进同一套流程。对研究者来说，每张照片的指标、评分和坐标保存在同一条记录中，可以直接用于后续的 GIS 分析。已有部分街区的人工评分时，还可以先按整片城区检验模型，再决定能否把模型估计用于其余街区。对规划人员来说，标注评分的街景地图便于对照原图，找到分值较高或较低的路段，据此选择优先踏勘和补充调查的地点。

## 1.3 项目目标与技术路线

项目的目标是用 Python 开发一个工具箱，读入带坐标的街景照片，计算视觉指标并取得 VLM 评分，让用户在交互地图上查看结果，并在有人工评分时检验模型的预测能力。

深圳案例以每张照片的 PRS-11 人工评分为参照，考察以下三个问题。

1. 绿视率、天空占比和围合度分别与人工评分有怎样的关联？
2. 预测未参与训练的城区内各张照片的人工评分时，采用 VLM 评分能否比采用视觉指标获得更高的 *R*²？
3. 利用少量本地已评分照片，预测结果能改善多少？

深圳的 {{sz.matched}} 张照片有逐图人工评分，可用于上述检验 [@ma]。米兰的 {{mi.n}} 张开放照片可以随软件分发，供用户复现从照片到地图的过程。

图 2 的 01 至 04 展示了一张照片怎样形成一条记录。分割模型将画面的 {{ex.gvi.pct}}% 识别为植被，得到绿视率 {{ex.gvi}}。VLM 对同一张原图给出的四项评分均值为 {{ex.mean}}。工具把这两类结果和坐标写入合并表的同一行。05 和 06 分别展示深圳的预测检验和米兰的交互地图。

第 2、3 章对照已有研究和软件，说明 PyRestore 的设计思路。第 4、5 章介绍数据处理方法与软件规格。第 6、7 章报告两个案例的结果，讨论工具的用途和局限。

![**图 2**　PyRestore 技术路线。01 至 06 依次对应 4.2 至 4.7 节。01 至 04 中的单图示例独立于两个案例。05 给出深圳 {{sz.matched}} 张照片的分块检验结果，*R*² 来自岭回归。06 展示米兰 {{mi.n}} 张照片的地图。示例照片为 Jwslubbock 的 Città Studi，来自维基共享资源，CC BY-SA 3.0。06 的照片 © KartaView 贡献者，CC BY-SA 4.0，已裁剪。本图按 CC BY-SA 4.0 共享。底图 © OpenStreetMap 贡献者。人工评分来自 Ma 和 Kwan [@ma]。深圳区界来自 DataV.GeoAtlas。](fig_framework_zh.png){width=16cm}

# 2 相关工作

## 2.1 街景图像与视觉指标

街景图像记录了从特定位置和方向能看到的街道环境 [@biljecki]。同一排行道树，从树下和马路对面看，树冠在视野中所占的比例可能相差很大。Li 等人利用 Google 街景估算绿视率（green view index），用画面中可见绿化所占的比例描述沿街绿化 [@li]。

语义分割模型把画面中的每个像素归入植被、天空、建筑等类别 [@segformer]。统计各类像素占整幅画面的比例，就能用同一尺度比较不同地点的视觉特征。要了解绿视率较高的街景能否让人感到更放松，还需要把这些指标与人对同一批街景的评价联系起来。

## 2.2 恢复性品质的图像预测

已有研究把街景的视觉特征与人工评分配对，用一部分照片估计其他地点的恢复性品质。Han 等在深圳南山区、Lei 等在上海黄浦区、Kang 等在广州荔湾区，均采用语义分割提取特征，再用随机森林预测评分 [@han; @lei; @kang]。其中，Lei 等将已评分的照片随机分为两组，用三分之二训练模型，另三分之一检验预测误差。

Ma 和 Kwan 让 VLM 直接按量表维度评分，并考察了相似街景能否为判断提供参照 [@ma]。他们用 CLIP 模型检索与目标照片相似的街景，把这些街景的文字描述和人工评分作为先验知识写入提示词。Claude-3.7-Sonnet 在不提供先验知识时的 *R*² 为 0.368，加入先验知识后为 0.760。用 24 项特征训练的传统机器学习模型中，随机森林的测试 *R*² 最高，为 0.225。该研究按 80/20 随机划分数据，相邻街景可能同时出现在训练集和测试集中。

## 2.3 街景评估工具

现有工具已将街景的自动评估与人工核查结合起来。SAGAI 沿 OpenStreetMap 路网选点，获取 Google 街景，按提示词评估图像，再按点位和路段汇总制图。作者在尼斯和维也纳分层随机抽取预测结果，与人工标注逐项对照，检验城乡场景分类、可见店面计数和人行道宽度估计 [@sagai]。StreetLens 依据研究者提供的编码手册和调查规程生成提示词，可将既有调查中的人工标注用作示例。研究者可对照已有人工编码复核模型的判断，并查看模型给出的理由 [@streetlens]。

表 1 所列研究使用的人工参照各有侧重。店面数量可以逐一核查，人行道状况可以按统一规程分级，街景的恢复性品质则取决于观察者的感受。对这类任务，除了比较模型和居民对同一张照片的评分，还应考察模型在调查范围之外的街区能否预测居民的评分。

Table: **表 1**　与相关工作的比较。

| 工作 | 图像 | 评估内容 | 检验方法 | 可复用成果 |
|:----------|:-------------|:----------------------|:--------------------|:-----------|
| Li 等 2015 [@li] | Google 街景 | 按颜色计算绿视率 | 不涉及人工评分 | 方法描述 |
| Han 等 2023 [@han] | 百度街景，深圳南山，约 44 万张 | 恢复性成分量表 15 题，随机森林预测 | 25 人各评 50 张，三分之二用于训练 | 分割实验代码 |
| Lei 等 2025 [@lei] | 百度街景，上海黄浦，约 16 万张 | 恢复性成分量表，结合街道可达性分析 | 30 人各评 500 张，随机分配三分之二用于训练 | 文中未说明 |
| Kang 等 2025 [@kang] | 百度街景，广州荔湾，1,516 个位置 | 感知恢复性量表四个维度，随机森林预测 | 200 张照片，约 260 份有效问卷，训练与测试之比为 70/30 | 文中未说明 |
| Ma 和 Kwan 2026 [@ma] | 百度街景，深圳 | PRS-11 评分，比较传统特征与 VLM | 122 位评分者，按 80/20 随机划分照片 | 论文数据和代码 |
| SAGAI 2025 [@sagai] | 尼斯、维也纳的 Google 街景 | 城乡分类、店面计数、人行道宽度估计 | 分层随机抽样，与人工标注对照 | 开源 Python 脚本和 Colab notebook |
| StreetLens 2025 [@streetlens] | 演示采用 Google 街景 | 按编码手册评价街区环境，如人行道状况 | 对照既有人工编码复核模型判断 | Colab notebook |
| **本项目** | 深圳、米兰的带坐标街景照片 | 三项视觉指标与四项 VLM 评分 | 深圳 {{sz.matched}} 张照片，按城区分块预测人工评分，报告配对差及区间 | Python 包、两个 notebook、测试和手册 |

# 3 项目创新

PyRestore 将街景自动评估和人工对照用于同一项任务，即估计街道的恢复性品质。软件设计围绕照片、评分和位置之间的对应关系展开。

1. **逐图关联视觉指标与感知评价。**每张照片的视觉指标、VLM 评分和坐标保存在同一行。用户既可以把结果导出为 GeoPackage，也可以在地图上点击点位，对照原图查看各项分值。
2. **按城区检验预测能力。**在深圳 {{sz.matched}} 张照片上，工具用相同的城区划分比较视觉指标、VLM 评分和两者合用的预测表现，并给出各组 *R*² 的配对差及区间。检索相似照片时，留出城区的人工评分不参与预测。
3. **开放街景案例。**米兰案例的 {{mi.n}} 张照片按 CC BY-SA 4.0 许可随仓库分发，并附逐张署名。用户可以直接使用已保存的评分，复现从读取照片、合并指标到生成交互地图的过程。

# 4 项目开发

## 4.1 需求分析

研究者需要从照片中提取可见的环境特征，估计街景的恢复性品质，并在地图上查看两类结果。为便于核对软件是否满足这些需要，本项目将登记说明中的目标细化为八项功能与交付需求（表 2）。

Table: **表 2**　八项需求的实现、验证方式和结果位置。

| 需求 | 实现模块 | 验证方式 | 结果位置 |
|:----------------|:---------------|:---------------------------|:-------------|
| R1　读入带坐标的街景图像 | `manifest.py` | 自动测试：缺列、标识重复、坐标越界、照片文件缺失时报错 | 4.2 节，表 8 |
| R2　计算视觉指标 | `cv.py` | 自动测试；在另一批 {{other.n}} 张街景上与公布的类别占比对照 | 4.3 节，图 3 |
| R3　由 VLM 得到评分 | `vlm.py`、`cache.py`，任务文件 | 模拟服务回复，检查分值范围和异常处理，核对两个案例的有效评分数 | 4.4 节，图 8 |
| R4　两类结果合并成一张表 | `harmonise.py`、`pipeline.py` | 自动测试：一对一连接，失败的行保留并带状态 | 4.5 节，图 15 |
| R5　机器学习分析 | `benchmark.py`、`validate.py` | 自动测试，含防止信息泄漏的检查 | 4.6 节，表 11、表 12，图 14 |
| R6　交互式可视化 | `map.py`，上传页面 `upload_app.py` | 自动测试：弹出框的内容、色标范围、比例尺和指北针；上传页面未经同意不发送照片，发送前去除元数据 | 4.7 节，图 16；5.7 节，图 11 |
| R7　基于开放街景数据的案例 | 米兰案例的数据，notebook 02 | 每次推送代码后自动运行 notebook 02 | 6.5 节 |
| R8　notebook 和文档 | 两个 notebook、说明文件、用户手册 | 按安装说明运行两个案例，推送代码后自动复查 | 4.8 节，附录 A |

评分以单张照片为单位。同一地点在不同时间拍摄的照片各保留一条记录，便于追溯每项评分对应的画面。工具直接使用预训练的分割模型和 VLM，用户可以从自己的照片开始分析，省去训练图像模型的工作。

## 4.2 数据来源

深圳案例使用 Ma 和 Kwan 的公开数据包 [@ma]。其中的评分表有 {{sz.rows}} 行，记录了每张照片在 PRS-11 四个维度上的人工评分均值，分值已换算到 0 至 1。将经纬度保留至小数点后五位，按坐标与作者提供的照片文件匹配，共匹配到 {{sz.matched}} 张。检验采用这 {{sz.matched}} 张照片的记录，包括类别占比、VLM 评分和人工评分。相似照片检索使用数据包中的图像向量，文字描述用于补充分析。百度街景照片不能再分发，用户可从仓库保存的表格复现检验。

米兰案例使用开放平台 KartaView 的街景照片。选片范围以 Porta Venezia 与 Giardini Indro Montanelli 公园之间的一点为中心，半径为 800 米。为减少季节差异，选片限于同一次行车拍摄的 {{mi.candidates}} 张照片。脚本按清晰度阈值剔除 {{mi.blurred}} 张模糊照片，再按拍摄顺序保留与所有已选照片相距至少 50 米的照片，并裁去画面底部的车头。最终入选 {{mi.n}} 张，其中距公园边界不超过 60 米的 {{mi.n.park}} 张归为公园边缘，其余 {{mi.n.street}} 张归为街道。

人工评分必须能与待检验的照片逐张对应（表 3）。深圳调查有 122 位居民参与，每张照片至少获得 20 人次的评价 [@ma]。本项目未找到与米兰这批照片对应的公开 PRS-11 评分。因此，深圳案例用于检验预测能力，米兰案例用于演示如何处理和展示开放街景数据。

Table: **表 3**　两个案例的对照。

| 对照项 | 深圳 | 米兰 |
|:--------------|:----------------------|:----------------------|
| 照片来源 | 百度街景，由数据作者提供 | KartaView，开放平台 |
| 照片数量 | {{sz.matched}} 张 | {{mi.n}} 张 |
| 人工评分 | PRS-11，每张至少 20 人次 | 无 |
| 照片的许可 | 不能再分发，仓库里只有表 | CC BY-SA 4.0，随仓库分发 |
| 视觉指标 | 取自数据包里的类别占比 | 由本项目的分割模型计算 |
| VLM 评分所用的模型 | 照片 `gpt-5.4-mini`，文字描述 `gpt-6-luna` | `gpt-6-luna` |
| 在本项目中的用途 | 检验 | 演示 |

米兰案例只作演示，其分值不与深圳的分值比较。

图 2 的单图示例取自维基共享资源，拍摄于米兰 Piazza Leonardo da Vinci，采用 CC BY-SA 3.0 许可。照片同时包含树木和草坪，便于说明两者在语义分割中的归类。仓库的 MIT 许可适用于代码，照片与数据表的授权条件见各自的来源说明。

## 4.3 视觉指标计算

米兰照片的视觉指标由 SegFormer-B0 [@segformer] 提取。这个轻量模型在 Cityscapes 数据集上训练，可在没有独立显卡的电脑上运行。模型将每个像素归入 19 个类别之一，工具把指定类别的像素数除以照片的总像素数，得到三项视觉指标（表 4）。

Table: **表 4**　三项视觉指标的定义。

| 指标 | 列名 | 定义 |
|:----------|:----------|:------------------------------------|
| 绿视率 | `GVI` | 植被（vegetation）类的占比 |
| 天空占比 | `SVF` | 天空（sky）类的占比 |
| 围合度 | `enclosure` | 建筑、墙、栅栏（building、wall、fence）三类占比之和 |

三项指标分别描述视野中的绿化、天空和建筑围合情况。它们与 VLM 评分提示词中的观察要素相对应，用户可以据此核对评分所对应的街景特征。

指标的含义取决于类别定义和拍摄视角。分割模型将乔木、灌木归入植被，将草地归入地面（terrain）。图 2 中前景草坪占画面的 {{ex.terrain}}%，这部分未计入绿视率。天空占比只描述前视照片中的天空面积，与城市气候学中基于半球视域的天空可视因子（sky view factor）有别。图 3 展示了三项指标在米兰街景中的对应区域。

![**图 3**　三张米兰照片的语义分割结果，分别是 {{mi.n}} 张中绿视率、天空占比和围合度最高的一张。上排是照片；下排给三项指标所用的类别上了颜色，其余部分淡化。照片 © KartaView 贡献者，CC BY-SA 4.0，已裁去车头。](fig02_segmentation_examples_zh.jpg){width=17cm}

深圳案例直接采用原数据包的类别占比，按表 4 的定义合成围合度。为核对提取方法，本项目另用 {{other.n}} 张街景照片对照 SegFormer-B0 的计算结果与数据作者公布的数值。植被、天空和建筑三类占比的相关系数分别为 {{other.vegetation}}、{{other.sky}} 和 {{other.building}}。

## 4.4 视觉语言模型评分

VLM 逐张查看原始照片，对 PRS-11 的四个维度分别给出 0 至 1 之间的分值（表 5）。为使评分依据限于当前画面，提示词仅说明任务、判断依据和返回格式，省略城市名称、示例照片及其他照片的评分。以下为米兰案例的提示词原文。深圳案例对四个维度的定义相同，返回字段的拼写略有不同。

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

Table: **表 5**　提示词中四个维度的定义，以及由它们得到的四维均值。

| 维度 | 提示词里的名称 | 定义 |
|:----------|:-------------|:----------------------------------------|
| 远离日常 | `being_away` | 环境让人暂时摆脱日常事务和心理压力的程度 |
| 连贯性 | `coherence` | 场景的组织是否有序、易于理解 |
| 延展性 | `scope` | 各处景物能否构成连贯、可供探索的空间 |
| 吸引力 | `fascination` | 景物能否自然地吸引人的注意 |
| 四维均值 | 由工具计算 | 四个分数的平均值 |

工具从回复的 JSON 对象中读取四项评分，确认分值齐全且在规定范围内后计算四维均值。若多次请求仍未取得有效回复，工具保留这张照片的记录，注明失败原因，继续处理下一张照片。

深圳的 {{sz.matched}} 张照片和米兰的 {{mi.n}} 张照片均取得了有效回复。

**重复评分。**选取 10 张米兰照片各评分两次。对这 10 张照片，两次四维均值的平均绝对差为 {{rep.mean.mad}}，相关系数为 *r* = {{rep.mean.r}}。分维度看，相关系数以远离日常最高（*r* = {{rep.away.r}}），连贯性最低（*r* = {{rep.coherence.r}}）。

用户还可以在提示词中附上相似照片的描述和人工评分，为模型提供判断参照。该选项默认关闭，相似照片由用户指定。

## 4.5 数据合并与导出

照片标识把清单、视觉指标表和 VLM 评分表一一对应起来。连接前，工具逐表检查标识，发现缺失或重复即停止并指出问题所在。合并表保留清单中的每张照片。缺少有效结果时，相应字段留空，状态列记录原因。并入的人工评分列统一添加 `human_` 前缀，便于与模型评分区分。

工具将合并表导出为 CSV 和 GeoPackage。后者将拍摄位置保存为 WGS 84 坐标系下的点，可直接载入 GIS 软件。质量报告列出成功和出错的数量，运行记录注明任务版本、模型及软件版本。已有的视觉指标表或 VLM 评分表可直接参与合并，免去重复计算。

## 4.6 检验方法

**一致性比较。**在深圳案例中，Pearson 相关系数（*r*）衡量视觉指标或 VLM 评分与人工评分的线性关联。对于同一维度，均值差反映模型给分整体偏高还是偏低，标准差之比则反映两组评分的离散程度是否相近。相邻照片的景物往往相似，因此本报告按空间格重抽样。{{sz.matched}} 个位置分布在 {{anchor.cells}} 个边长 0.05°（约 5 公里）的格子内。以格子为单位有放回地抽样 {{anchor.resamples}} 次，取统计量的第 2.5 和第 97.5 百分位作为 95% 区间的上下限。

**留出城区的预测。**若随机划分照片，相邻街景可能分属训练集和测试集，导致预测表现偏乐观 [@roberts]。为模拟调查未覆盖整片街区的情形，将 {{sz.matched}} 张照片按经度由西向东分为五个城区块，每块 {{anchor.blocksize}} 张。每次留出一块，用其余四块选取参数、拟合模型，预测留出块内每张照片的人工评分四维均值。

在相同的城区划分下，分别用三项视觉指标、四项 VLM 评分及全部七项特征训练模型。岭回归通过惩罚较大的回归系数来处理特征间的相关性，随机森林用于考察非线性关系。基线为训练块的人工评分均值。将 {{sz.matched}} 个留出预测合并，计算决定系数（*R*²）和均方根误差（RMSE）。比较两组特征时，在同一批重抽样格子上计算 *R*² 的配对差，预测值保持不变。各组随机森林的 *R*² 均低于相应的岭回归结果，正文列出岭回归，完整结果随仓库提供。

**相似照片人工评分的两种用法。**已评分街景可以为新地点的判断提供参照 [@ma]。对每张待评照片，先用 CLIP 图像向量之间的余弦相似度找出画面最相似的已评分照片。第一种用法是把相似照片的人工评分汇总为一个预测特征。每张相似照片已有一个人工评分四维均值，将它们取平均，就得到待评照片的先验评分。回归模型可单用先验评分，也可将它与四项 VLM 评分合用。相似照片的数量由训练数据决定。两类评分合用时，五次岭回归检验中有 {{prior.k.main.folds}} 次选取了 {{prior.k.main}} 张相似照片。

第二种用法是把相似照片的描述和人工评分作为先验知识写入提示词。这项检验使用数据包中公开的街景文字描述。一组请求只提供待评街景的描述，另一组还提供 10 张相似照片的描述和四个维度的人工评分。每组均得到四项描述评分，分别用于预测同一批留出街景的人工评分。另设一组回归，在带先验知识的描述评分之外加入四项 VLM 评分。

为避免把待预测地区的人工评分用于训练，检索时设两项限制。第一，检索任何照片的相似街景时，排除该照片所在的整个城区块。第二，训练期间始终排除留出块，因而每张训练照片只能从其他三个训练块中检索。

为考察本地评分数量的影响，另在每个训练块随机保留等量的已评分照片。两组岭回归使用同一批保留的照片，分别检验加入先验评分前后的预测表现。未保留的照片不参与拟合或检索，每档抽取 {{few.draws}} 次。

## 4.7 空间分析与制图

全局莫兰指数（Moran's I）衡量相邻位置的评分是否呈现空间聚集。每个位置以距离最近的 8 个点为邻域，*p* 值由 999 次随机置换得到。

工具提供两种可在浏览器中打开的交互地图。点位图按评分着色，便于浏览整体分布。米兰案例采用的照片地图还提供弹出框，显示原图、各维度评分、三项视觉指标、署名和来源链接。两种地图均标有比例尺、指北针和色标范围。报告中的静态地图用 GeoPandas 和 Matplotlib 绘制。

## 4.8 开发工具与软件质量

表 6 列出图像分析、空间计算和制图所用的软件及开发平台。项目用 Git 管理代码，统计图、地图和规格图由脚本生成。生成报告时，程序直接从结果表中读取分析数值。

Table: **表 6**　所用的软件、制图工具和平台。版本取自锁定的项目环境。

{{table:tools}}

表 2 所列的八项需求分别通过自动测试、案例运行和结果对照加以核查。{{check.tests}} 项自动测试覆盖软件包 {{check.coverage}}% 的代码，测试用模拟回复和分割结果代替外部服务及模型。每次推送代码后，GitHub Actions 自动检查代码风格、运行测试并执行两个 notebook。读者按说明安装后即可用已有表格复现两个案例，无需密钥。

# 5 规格文档

## 5.1 用例

图 4 和表 7 展示了软件包的四个用例。复现深圳的检验（UC1）和在地图上查看地点（UC4）可直接使用仓库资料。给新照片评分（UC2）需授权发送照片，也可通过上传页面操作（5.7 节）。用缓存重复一次运行（UC3）可直接读取已有评分。

![**图 4**　PyRestore 的 UML 用例图。用户参与四项操作，外部 VLM 服务参与新照片评分。](fig_use_case_zh.png){width=15.9cm}

Table: **表 7**　四个用例。

| 用例 | 前置条件 | 主要步骤 | 出错时 | 结果 |
|:----------|:-------------|:--------------------------|:-----------------|:-----------|
| **UC1** 复现深圳的检验 | 已安装软件包，具备仓库中的数据表 | 运行 notebook 01，合并已有表格，与人工评分对照并按城区分块比较模型 | 表格缺失或缺列时，提示相应文件或列名 | 深圳的评分对照和预测结果（表 9 至表 12，图 12 至图 14） |
| **UC2** 给新照片评分 | 照片、清单、密钥及允许发送照片的配置文件，已安装分割模型依赖或备有视觉指标表 | 调用 `run_task`，获取视觉指标和评分，合并并导出结果 | 输入无效时停止，单张评分失败时标记为 `error`，其余照片继续处理 | `indicators.csv` 和 `indicators.gpkg`，每张照片一行，附状态 |
| **UC3** 用缓存重复一次运行 | 已完成 UC2，缓存完整，照片及标识、任务、模型和请求设置均未变 | 再次调用 `run_task`，可设为离线运行 | 离线时若缺少某张照片的记录，该行标为出错 | 读取已存评分，无需再次请求服务 |
| **UC4** 在地图上查看地点 | 已生成的照片地图，或带评分的合并表及照片文件，浏览器可联网 | 打开地图网页或用 `photo_map` 生成地图，将鼠标移到点位上并点击 | 制图时若缺少照片，停止并提示文件名 | 弹出照片、评分、指标、署名和来源链接 |

## 5.2 系统框图

图 5 展示了四类输入如何经由主程序生成结果表、地理数据和地图，以及模型比较与主程序之间的关系。

![**图 5**　PyRestore 系统框图。蓝色虚线框内是 `run_task` 调用的主要模块。框外的 `benchmark.py` 使用合并表比较模型。](fig03_block_diagram_zh.png){width=17cm}

清单标明待处理的照片及其位置。配置文件记录模型和运行设置，任务文件定义提示词及输出字段。两者分开存放，便于在不同数据集上沿用同一套评分规则。需要检验时，用户还可提供与照片逐一对应的人工评分表。

主程序先检查输入，再读取或计算视觉指标和 VLM 评分，随后合并各表，按需与人工评分比较并制图。分块预测以含人工评分的合并表为基础，检索相似照片时再读入图像向量，因而可以独立于图像处理运行。

## 5.3 BPMN 流程图

图 6 用 BPMN 2.0 表示用户、PyRestore 与外部 VLM 服务之间的协作。用户和软件各占一条泳道，外部服务单列为一个池，池间通过消息传递照片、提示词和回复。

![**图 6**　街景照片批量评分的 BPMN 2.0 流程。实线表示池内的执行顺序，虚线表示与 VLM 服务之间的消息传递。评分任务下方的三条横线表示按顺序对每张照片执行一次。橙色任务需要人工评分，输入无效时流程退回用户。](fig04_bpmn_zh.png){width=15.9cm}

清单缺列、标识重复或坐标越界时，整批数据都无法可靠合并，程序会在计算前停止，提示用户修正输入。若只是某张照片的评分请求失败，程序会在相应行记录原因，继续处理其余照片。

深圳案例从已有的视觉指标表和 VLM 评分表开始，合并后与人工评分对照，再单独运行模型比较。米兰案例在主程序完成合并后另行生成照片地图。主程序的空间分析要求有效评分的数量多于近邻数，且分值存在差异，条件不足时会在运行记录中注明跳过原因。

## 5.4 ER 数据模式

图 7 以照片清单为中心，展示逐图记录如何通过照片标识 `capture_id` 相连。

![**图 7**　一次运行所涉及数据的实体关系图，标出文件名、键和主要列。连线两端是数量关系；PK 为主键，FK 为外键。橙色是只在一个城市存在的表，蓝色是清单、视觉指标表和 VLM 评分表，绿色是合并后的输出表和运行记录，灰色是任务文件和缓存。](fig05_er_diagram_zh.png){width=17cm}

清单中每张照片最多对应一行视觉指标和一行 VLM 评分，在合并表中恰占一行。CSV 文件本身不约束标识的唯一性，软件在合并时检查这一条件。缓存则由数据库主键区分各次评分所用的照片、任务、模型和请求设置。

深圳的人工评分表与米兰的署名表分别提供检验和制图所需的补充信息。表 8 列出主要字段及其取值范围，用户手册按输出文件列出相应内容。

Table: **表 8**　主要列的数据字典。

| 列 | 类型 | 单位或范围 | 何时为空 | 含义 |
|:-------------------|:------|:--------------|:-----------|:-------------------|
| **输入：清单 manifest.csv** | | | | |
| `capture_id` | 文本 | 唯一 | 不为空 | 连接各张逐图记录表的照片标识 |
| `site_id`、`image_path` | 文本 | 路径相对于清单文件 | 不为空 | 地点标识；照片文件（JPEG 或 PNG） |
| `lon`、`lat` | 数值 | 度，WGS 84 | 不为空 | 相机的位置 |
| `captured_at`、`heading`、`source`、`licence` | 文本或数值 | | 可以为空 | 拍摄时间、朝向、来源和许可，照原样保留 |
| **可选输入：人工评分表 reference.csv（深圳）** | | | | |
| `Being-away`、`Coherence`、`Scope`、`Fascination`、`Average` | 数值 | 0 至 1 | 不为空 | 每张照片的 PRS-11 平均评分和四维均值 |
| **输出：视觉指标表 cv_features.csv** | | | | |
| `GVI`、`SVF`、`enclosure` | 数值 | 像素占比，0 至 1 | 出错时 | 绿视率、天空占比、围合度 |
| `seg_road` … `seg_bicycle` | 数值 | 0 至 1，19 列之和为 1 | 出错时；深圳的表没有这些列 | 每个 Cityscapes 类别的占比 |
| `cv_status`、`cv_error` | 文本 | `ok` 或 `error`，错误原因 | 成功时原因为空 | 视觉指标计算状态及错误说明 |
| **输出：VLM 评分表 vlm_scores.csv** | | | | |
| `vlm_being_away`、`vlm_coherence`、`vlm_scope`、`vlm_fascination` | 数值 | 0 至 1 | 出错时 | 回复里的四个评分 |
| `vlm_restorative_average` | 数值 | 0 至 1 | 出错时 | 四维均值，由工具计算 |
| `task_id`、`vlm_model` | 文本 | | 模型名不为空；读入的旧表可以没有 `task_id` | 产生评分的任务和模型 |
| `prompt_hash` | 文本 | 16 位十六进制 | 不为空 | 提示词、字段、模型、服务标识和请求设置的哈希 |
| `cache_hit` | 真/假 | | 已有评分表未记录缓存状态时 | 回复是否来自缓存 |
| `vlm_status`、`vlm_error` | 文本 | `ok` 或 `error`，错误原因 | 成功时原因为空 | VLM 评分状态及错误说明 |
| **输出：合并表 indicators.csv 和 indicators.gpkg（含以上各列）** | | | | |
| `image_sha256` | 文本 | 64 位十六进制 | 没有照片文件时 | 图像内容的哈希 |
| `geometry` | 点 | EPSG:4326 | 不为空 | 由 `lon`、`lat` 生成，只在 GeoPackage 中 |
| **输出：比较结果和运行记录** | | | | |
| `pearson_r` 及其区间、`mean_bias` | 数值 | −1 至 1 | 未提供人工评分表时无这些列 | 与人工评分的相关系数、Fisher 区间及均值差 |
| `global_moran_i`、`global_moran_p` | 数值 | *p* 在 0 至 1 | 地图被跳过时 | 评分的莫兰指数和置换 *p* 值 |
| `n_records`、`n_cv_error`、`n_vlm_error` | 数值 | 计数 | 不为空 | 运行的规模和失败数 |
| `spatial_note` | 文本 | | 地图正常画出时 | 莫兰指数和地图被跳过的原因 |
| **仅米兰：署名表 attribution.csv** | | | | |
| `setting` | 文本 | `park edge` 或 `street` | 不为空 | 是否在公园轮廓 60 米以内 |
| `source_url`、`credit`、`licence` | 文本 | | 不为空 | 照片的来源页面、署名和许可 |

## 5.5 状态图

图 8 展示单张照片从查找缓存到取得评分或记录失败的状态转换。

![**图 8**　VLM 评分请求的 UML 状态图。起点为读取照片并生成缓存键之后，箭头旁依次标出事件、条件和动作，*k* 表示尝试次数。](fig06_state_diagram_zh.png){width=17cm}

程序根据照片标识及内容摘要、任务、模型名和请求设置查找缓存。提示词也计入请求设置。找到匹配记录时，程序直接读取评分。否则，只有在非离线模式下，照片文件存在、配置允许发送且已设置密钥时，程序才发送请求。发送权限默认关闭。

服务超时或限流时，程序逐次延长等待时间，回复格式或分值不合要求时也会重试。有效回复写入缓存，该行状态记为 `ok`。检查未通过或用尽尝试次数仍未取得有效回复时，状态记为 `error`，用户可根据相邻列的原因决定如何处理。

## 5.6 UML 模块图

图 9 按模块标出软件包内部的依赖关系和外部调用入口。

`pipeline` 负责安排处理顺序，调用七个模块。其余模块之间只有两处依赖，即评分模块使用缓存，地图模块使用统一配色。这样的分工便于单独测试或复用某一步。用户可通过 `run_task` 处理整批照片，也可在已有合并表上调用 `benchmark.compare` 比较模型，或用 `map.photo_map` 制作照片地图。上传页面 `upload_app.py` 位于软件包之外，直接调用 `config`、`manifest`、`cv`、`vlm` 和 `map` 五个模块的函数。

![**图 9**　UML 模块依赖图。«模块» 框内列出主要操作，«notebook 和脚本» 框列出使用软件包的程序。虚线箭头从使用方指向被使用方，«导入» 表示模块间的导入关系，«调用» 表示 notebook 和脚本对模块的调用。](fig07_uml_modules_zh.png){width=16.5cm}

## 5.7 用户体验

用户从 notebook 中选取数据、执行分析，再通过地图查看具体地点。图 10 展示了操作结果和输入错误的反馈方式。

**分步操作。**两个 notebook 都在每一步之前说明操作目的，并在下方显示结果。运行 notebook 02 时，用户可选择读取已有评分或重新评分。若重新评分失败，程序会提示用户并改用已有评分。

**输入与反馈。**用户在函数调用中指定清单、任务文件和配置文件。若清单缺少纬度，程序直接提示缺少 `lat` 列。运行结束后，用户可从质量报告查看失败数量，再按状态列定位到具体照片。

![**图 10**　用户界面与操作反馈。（a）notebook 中的函数调用（①）和返回表格（②）。（b）地图弹出框中的评分和三项视觉指标（①）及照片署名和来源链接（②）。（c）缺少纬度列时的函数调用（①）及标明缺失列 `lat` 的提示（②）。截图保留软件的英文界面。照片 © KartaView 贡献者，CC BY-SA 4.0。底图 © OpenStreetMap 贡献者。](fig_ux_panels_zh.png){width=15.9cm}

**地图查询。**在浏览器中将鼠标移至点位上即可查看照片标识和评分，点击后可查看照片、各项分值、署名及来源链接。图例注明色标范围，说明框标明分值来自模型估计。

**上传页面。**用户可在本机网页上一次选择最多 50 张 JPG 或 PNG 照片（UC2），点击 Analyse 即可计算三项视觉指标，无需另备清单和配置文件。分析前，页面按米兰案例的选片规则（见 4.2 节）检查照片，列出无法读取、模糊或与已保留照片相距不足 50 米的照片。无法读取的文件一律剔除，其余被标出的照片默认剔除，用户可改为保留。页面显示将分析的张数和是否发送。只有已设置密钥且用户勾选同意时，页面才将去除元数据的照片副本发给 VLM 服务，费用由密钥所有者承担。结果表中每张照片占一行，可下载为 CSV 文件。取得评分后，表中还列出四项评分及四维均值（图 11）。带有拍摄坐标的照片可在地图上查看。分析结束后，程序删除临时副本，不缓存评分。重新评分时，分值可能与已保存的结果略有差别（见 4.4 节）。

![**图 11**　本机运行的上传页面。（a）勾选同意（①）并选择两张米兰案例的照片（②）后得到的结果表（③），照片名后依次列出三项视觉指标、四个维度的评分和四维均值。（b）页面中地图的弹出框，显示第二张照片及其四维均值。截图保留软件的英文界面。照片 © KartaView 贡献者，CC BY-SA 4.0。底图 © OpenStreetMap 贡献者。](fig_upload_page_zh.png){width=15.9cm}

# 6 结果

## 6.1 视觉指标与人工评分

在深圳，三项视觉指标与人工评分四维均值的相关性均较弱（表 9）。绿视率与人工评分呈正相关（*r* = {{t6.GVI.r}}），天空占比和围合度与人工评分呈负相关（*r* 分别为 {{t6.SVF.r}} 和 {{t6.enclosure.r}}）。

Table: **表 9**　深圳 {{t7.n}} 张照片的三项视觉指标，及其与人工评分四维均值的 Pearson 相关系数。区间为 95%，由空间格重抽样得到。

{{table:cv}}

在这 {{t7.n}} 张照片中，天空占比较大的画面往往也包含较多道路和较少植被。天空占比与道路占比的相关系数为 {{sky.road}}，与植被占比的相关系数为 {{sky.vegetation}}。

## 6.2 VLM 评分与人工评分

VLM 评分与人工评分的相关性因维度而异（图 12，表 10）。四维均值的相关系数为 *r* = {{t7.mean.r}}（95% 区间 {{t7.mean.lo}} 至 {{t7.mean.hi}}）。远离日常的相关系数最高（{{t7.away.r}}），其次为延展性（{{t7.scope.r}}）和吸引力（{{t7.fascination.r}}）。连贯性最低（{{t7.coherence.r}}），其区间下限为 {{t7.coherence.lo}}。

![**图 12**　深圳 {{t7.n}} 张照片的 VLM 评分与人工评分。每个点代表一张照片，横轴为人工评分，纵轴为 VLM 评分。橙线为最小二乘拟合线，虚线表示两者相等，十字表示两组评分的均值及上下各一个标准差。小图标题下列出 Pearson *r* 及空间格重抽样得到的 95% 区间。](fig08_vlm_vs_human_zh.png){width=16.5cm}

Table: **表 10**　VLM 评分与人工评分的对比，深圳 {{t7.n}} 张照片。均值差是 VLM 均值减人工均值；标准差之比是 VLM 评分的标准差除以人工评分的标准差。区间为 95%，由空间格重抽样得到。

{{table:vlm}}

远离日常的相关系数虽最高，两组评分的均值差绝对值也最大。以 VLM 评分减去人工评分，远离日常和吸引力的均值差分别为 {{t7.away.diff}} 和 {{t7.fascination.diff}}，连贯性和延展性则分别为 {{t7.coherence.diff}} 和 {{t7.scope.diff}}。正负偏差在取平均时部分抵消，四维均值之差仅为 {{t7.mean.diff}}。

模型给出的评分较为集中。四个维度上，VLM 评分的标准差为人工评分标准差的 {{t7.sdpct.min}}% 至 {{t7.sdpct.max}}%，四维均值的这一比例为 {{t7.sdpct.mean}}%。

同一色标下，人工评分地图中接近色带两端的点更多（图 13），对应的四维均值标准差也更大（VLM 评分为 {{t7.mean.vlmsd}}，人工评分为 {{t7.mean.humansd}}）。两组评分均呈轻微的空间聚集，VLM 评分和人工评分的莫兰指数分别为 {{moran.vlm}} 和 {{moran.human}}，置换检验的 *p* 值均为 {{moran.vlm.p}}。

![**图 13**　深圳同一批 {{t7.n}} 个照片位置的评分：（a）VLM 四维均值，（b）人工评分的四维均值，两图色标相同。人工评分：Ma 和 Kwan [@ma]。区界：DataV.GeoAtlas，随其数据包分发，只作底图。投影为 WGS 84 / UTM zone 50N（EPSG:32650），图框上的坐标是经纬度。](fig10_shenzhen_maps_zh.png){width=16cm}

## 6.3 留出城区的预测

预测留出城区内各张照片的人工评分时，采用四项 VLM 评分的岭回归比采用三项视觉指标的岭回归表现更好（表 11，图 14a）。仅用三项视觉指标时，留出城区块的 *R*² 为 {{t8.cv.ridge.r2}}，95% 区间为 {{t8.cv.ridge.lo}} 至 {{t8.cv.ridge.hi}}。

Table: **表 11**　深圳街景图像特征与先验评分对人工评分四维均值的预测。除训练块均值基线外，各行均采用岭回归。*R*² 和 RMSE 根据全部 {{t7.n}} 个留出预测计算，95% 区间来自空间格重抽样。最后五列为自西向东各城区块的 *R*²，逐块计算，每块 {{anchor.blocksize}} 张。先验评分取自训练区内相似照片的人工评分。

{{table:image}}

改用四项 VLM 评分后，*R*² 为 {{t8.vlm.ridge.r2}}，比仅用视觉指标高 {{u:d.vlm-cv.ridge}}，配对差的 95% 区间为 {{d.vlm-cv.ridge.lo}} 至 {{d.vlm-cv.ridge.hi}}。

在 VLM 评分之外加入三项视觉指标，*R*² 为 {{t8.both.ridge.r2}}。按未四舍五入的 *R*² 计算，配对差为 {{u:d.both-vlm.ridge}}（95% 区间 {{d.both-vlm.ridge.lo}} 至 {{d.both-vlm.ridge.hi}}）。区间包含零，尚不能确定加入视觉指标能改善预测。两类特征可能反映了部分相同的画面信息，例如 VLM 四维均值与绿视率的相关系数为 {{anchor.vlm-gvi}}。

![**图 14**　深圳 {{t7.n}} 张照片的岭回归预测结果。（a）图像特征与先验评分。（b）以文字描述评分为基础的各组特征。上半部分的圆点表示汇总全部留出预测计算的 *R*²，灰色短竖线表示各城区块的 *R*²。下半部分为配对差。横线表示 95% 区间，括号内为特征数。](fig09_model_comparison_zh.png){width=15.9cm}

## 6.4 先验知识的作用

加入训练区内相似照片的人工评分后，留出城区的预测有所改善（表 11 末两行）。单用先验评分时，*R*² 为 {{t8.prior.ridge.r2}}。将先验评分与四项 VLM 评分合用时，*R*² 为 {{t8.vlmprior.ridge.r2}}，比单用 VLM 评分高 {{u:d.vlmprior-vlm.ridge}}（95% 区间 {{d.vlmprior-vlm.ridge.lo}} 至 {{d.vlmprior-vlm.ridge.hi}}）。

每个训练块随机保留 {{few.n80.perblock}} 张已评分照片时，加入先验评分前后的 *R*² 中位数分别为 {{few.n80.vlm}} 和 {{few.n80.both}}，{{few.draws}} 次抽取中每次都有提高。每块仅保留 {{few.n40.perblock}} 张时，{{few.draws}} 次抽取中有 {{few.n40.helps}} 次提高。

在文字描述评分试验中，先让模型只读目标街景的描述。用所得的四项描述评分预测人工评分，*R*² 为 {{t8.text.ridge.r2}}（表 12，图 14b）。在提示词中加入 10 张相似照片的描述与人工评分后，*R*² 升至 {{t8.textprior.ridge.r2}}，配对差为 {{u:d.textprior-text.ridge}}（95% 区间 {{d.textprior-text.ridge.lo}} 至 {{d.textprior-text.ridge.hi}}）。在此基础上，回归模型另纳入四项 VLM 评分，*R*² 为 {{t8.textpriorvlm.ridge.r2}}，比表 12 第二行高 {{u:d.textpriorvlm-textprior.ridge}}（95% 区间 {{d.textpriorvlm-textprior.ridge.lo}} 至 {{d.textpriorvlm-textprior.ridge.hi}}）。

Table: **表 12**　以文字描述评分为基础的岭回归预测。前两行的区别在于提示词中是否包含相似照片的描述与人工评分。第三行在第二行的基础上增加四项图像评分。各列含义同表 11。

{{table:text}}

Ma 和 Kwan 报告的 *R*² 为 0.760，来自随机划分下带先验知识的模型 [@ma]。本项目按城区分块，检索相似照片时排除留出块，所用的模型和输入资料也有差异，因此两项研究的 *R*² 不宜直接比较。

预测表现还随位置而变。在表 11 和表 12 中，凡是使用相似照片人工评分的模型，*R*² 最低的都是最西侧的城区块。

## 6.5 米兰案例

米兰的 {{mi.n}} 张照片均取得了有效的视觉指标和 VLM 评分，每张照片在合并表中对应一行，在交互地图上对应一个点。图 15 展示了合并表和质量报告。

![**图 15**　米兰案例的运行结果。（a）合并表的前五行，每张照片一行：上为坐标、三项视觉指标和状态，下为四个 VLM 评分、四维均值和状态；（b）质量报告：{{mi.n}} 张照片的视觉指标和 VLM 评分都成功，出错数为零。截图保留软件的英文列名。](fig_run_outputs_zh.png){width=15.9cm}

在这次行车拍摄的照片中，公园边缘照片的绿视率和 VLM 四维均值整体高于周边街道。全部照片的绿视率均值为 {{mi.gvi.mean}}，围合度均值为 {{mi.enclosure.mean}}。公园边缘 {{mi.n.park}} 张照片的平均绿视率为 {{mi.park.gvi}}，街道 {{mi.n.street}} 张照片为 {{mi.street.gvi}}。两组照片的 VLM 四维均值分别为 {{mi.park.score}} 和 {{mi.street.score}}。在全部照片中，VLM 四维均值与绿视率的相关系数为 {{mi.score-gvi.r}}。

地图上较亮的点沿公园南缘分布（图 16a）。点击四维均值最高的点，弹出框显示公园边一条有行道树的街道（图 16b）。这张照片的 VLM 四维均值为 {{mi.top.score}}，绿视率为 {{mi.top.gvi}}。

![**图 16**　米兰案例的地图。（a）{{mi.n}} 张照片按 VLM 四维均值着色，虚线是公园的轮廓；色标范围是 0.30 到 0.60，按这一带的分数设定，量表本身是 0 到 1。（b）交互地图弹出框的截图，对应四维均值最高的一张照片；截图保留软件的英文界面，自上而下是照片编号、四维均值、四个维度的评分、三项视觉指标和署名。照片 © KartaView 贡献者，CC BY-SA 4.0；底图和公园轮廓 © OpenStreetMap 贡献者，底图为 Web 墨卡托投影（EPSG:3857）。](fig11_milan_demo_zh.jpg){width=15.9cm}

# 7 结论

## 7.1 主要结论

在深圳 {{sz.matched}} 张照片中，人工评分与绿视率呈弱正相关，与天空占比和围合度呈弱负相关，单用这三项指标预测人工评分时，留出城区块的 *R*² 为 {{t8.cv.ridge.r2}}。改用四项 VLM 评分后，*R*² 提高到 {{t8.vlm.ridge.r2}}，各维度与人工评分的相关系数以远离日常最高、连贯性最低。再加入训练区内相似照片的人工评分，*R*² 升至 {{t8.vlmprior.ridge.r2}}，每个训练块只保留 {{few.n80.perblock}} 张已评分照片时，重复抽取中也都观察到改善。

PyRestore 将照片、视觉指标和 VLM 评分关联到具体地点。研究者可通过地图查看分值较高或较低的街景，核对原图，再选择实地走访和问卷调查的地点。已有本地人工评分时，还可以在扩大调查范围前，利用分块检验判断相似街景的评分能否改善预测。

## 7.2 局限

1. **调查对象。**用于检验的 {{sz.matched}} 张照片来自深圳的一次调查，参与者为 122 位当地居民。市内分块检验的结果能否适用于其他城市或人群，仍需当地调查资料。
2. **模型与提示词。**各组评分分别采用固定的模型和提示词，换用其他模型或提示词后的结果未作检验。
3. **先验知识。**相似街景的检索依赖本地已有的人工评分。将这些评分写入提示词的效果只在文字描述任务中检验过。
4. **资料的可用性。**米兰照片缺少对应的人工评分，无法据此判断模型在当地的预测准确度。深圳原图目前不可用，视觉指标沿用数据包中的类别占比，VLM 评分沿用已保存的结果。

## 7.3 可持续发展目标

**目标 3　良好健康与福祉。**为帮助研究者选择调查地点，PyRestore 按 PRS-11 的四个维度估计街景的恢复性品质，并用人工评分检验这些估计（表 2，R3、R5）。表 10 显示各维度的评分偏差，表 11 和表 12 给出模型在留出街区的预测表现。公共卫生研究者可据此安排居民问卷，了解日常步行环境能否让人感到放松。

**目标 9　产业、创新和基础设施。**规划机构、高校和街景分析企业可以复用同一套照片处理与空间数据导出功能（R1、R2、R4、R8）。软件代码以 MIT 许可开放，评分规则与模型配置分开保存。{{check.tests}} 项自动测试和每次推送代码后的自动运行用于确认两个案例可以复现（4.8 节）。使用者可以先运行两个随附的 notebook 核对输出，再按附录 A 更换照片清单和配置文件。用户手册依次说明安装、两个案例的运行、自有照片的处理、输出文件、常见报错和结果的解读。

**目标 11　可持续城市和社区。**具体目标 11.7 关注人人都能使用的绿色空间和公共空间。米兰开放案例把公园边缘及周边街道的照片、视觉指标和评分标在交互地图上（R6、R7，图 16）。规划人员和社区组织可以从地图选取待踏勘的路段，将点位导入 GIS，与其他公共空间资料叠加查看。居民也可以打开同一张地图，查看所在街区各张照片的评分，在讨论街道改造时指出希望优先查看的路段。处理其他街区照片的步骤见用户手册，少量照片可以直接使用上传页面（5.7 节）。

# 参考文献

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

# 附录 A 软件获取与使用

**链接。**

- 源代码、数据和 notebook：<https://github.com/GuojialeGeographer/2026GProject>
- 项目页面，含报告、演示稿、网页版 notebook 和交互地图：<https://guojialegeographer.github.io/2026GProject/>
- [用户手册](https://github.com/GuojialeGeographer/2026GProject/blob/main/USER_MANUAL.md)（仓库中的 `USER_MANUAL.md`）
- [米兰交互地图](https://guojialegeographer.github.io/2026GProject/milan_map.html)（仓库中的 `docs/milan_map.html`）和[深圳交互地图](https://guojialegeographer.github.io/2026GProject/shenzhen_map.html)（`docs/shenzhen_map.html`）

**首次运行。**准备 Python 3.10 或更高版本及环境管理工具 uv，依次执行以下命令，安装软件并运行测试和两个案例。默认使用已保存的结果，无需密钥或独立显卡。

```
git clone https://github.com/GuojialeGeographer/2026GProject.git
cd 2026GProject
uv sync --extra dev --extra app           # includes the page test
uv run pytest                             # {{check.tests}} tests
uv run python scripts/run_notebooks.py    # both notebooks
```

**使用自己的照片。**准备照片清单和运行配置，具体设置见用户手册。

1. 写一份清单，含 `capture_id`、`site_id`、`image_path`、`lon`、`lat` 五列。
2. 将 `config/new_city.yaml` 复制为 `my_city/config.yaml`，填写模型名、服务标识、输出目录、缓存文件和数据来源说明。
3. 如需向支持图像输入的模型发送照片，将 `.env.example` 复制为 `.env` 并填入密钥。确认允许向该服务发送照片后，将 `allow_remote_images` 设为 `true`，并确认 `offline` 为 `false`。
4. 用 `uv sync --extra dev --extra app --extra cv` 安装视觉指标提取所需的依赖，或在调用时通过 `cv_features` 传入已有的视觉指标表。

准备完成后，使用以下调用处理照片。

```
from pyrestore import run_task
result = run_task("my_city/manifest.csv", "tasks/prs11.yaml", "my_city/config.yaml")
```

输出文件夹里有 `indicators.csv`、`indicators.gpkg`、视觉指标表、VLM 评分表、质量报告和运行记录。运行后先看 `quality_report.csv` 里成功和出错的数量。常见报错及处理办法见用户手册。

**上传页面。**少量照片可以在本机的网页中处理，无需另备清单和配置文件。启动后在本机浏览器中打开命令行显示的地址。仅计算视觉指标无需密钥。获取 VLM 评分时，请按用户手册 3.7 节设置密钥和模型，并勾选同意发送照片。

```
uv sync --extra dev --extra cv --extra app    # includes SegFormer dependencies
uv run streamlit run upload_app.py            # http://127.0.0.1:8501
```

**仓库目录。**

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
