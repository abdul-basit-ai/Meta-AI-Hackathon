<div align="center">

# European AI Championship · Paris 2026

**Three AI security experiments in 24 hours**  
Team **J’ai Deux Passion** · 21–22 November 2026

[![Watermark localisation, 102 development holdout images](https://img.shields.io/badge/watermarks-102%20holdout%20images-257de0?style=flat-square)](#watermark-localisation)
[![Model equality, 33 endpoints](https://img.shields.io/badge/model%20equality-33%20endpoints-7661c8?style=flat-square)](#model-equality)
[![Machine unlearning, 3,500 forget images](https://img.shields.io/badge/unlearning-3%2C500%20forget%20images-00a88f?style=flat-square)](#machine-unlearning)

[Architecture](#experiment-architecture) · [Results](#results-at-a-glance) · [Watermark localisation](#watermark-localisation) · [Model equality](#model-equality) · [Machine unlearning](#machine-unlearning) · [Reproduce](#reproduce-the-work)

</div>

**The problem.** A hidden watermark can cover a small part of an image. Two API endpoints can return different text while serving the same language model. A classifier can retain the influence of images that should be removed from its training set. Each challenge asks us to infer something the system does not show directly. [Event programme](https://luma.com/iwlbokns) · [Organiser task materials](https://huggingface.co/datasets/SprintML/hackathon)

**Why it matters.** A watermark mask can help locate a marked edit in a larger photo. Comparing responses can reveal likely shared models behind API aliases. Unlearning tests whether a model can approximate the behavior of retraining after data removal. [Unlearning background](https://arxiv.org/abs/2302.09880)

**Our approach.** Train a separate mask predictor for each watermark method, group language-model endpoints by patterns across repeated replies, and refit the vision transformer's classifier with targets derived from clean and occluded views.

## Experiment architecture

<p align="center">
  <img src="docs/figures/experiment-overview.png" width="1200" alt="Illustrated overview of three AI security experiments: a photo and hidden message become a watermark mask, replies from 33 endpoints are compared and clustered into predicted identities, and clean and occluded views of 3,500 forget images guide a classifier refit.">
</p>

<p align="center"><sub><b>Fig. 1.</b> Three experiments, from input evidence to the submitted artifact. The illustrations are schematic.</sub></p>

<details>
<summary>Methods behind the figure</summary>

- [Watermark predictors and candidate selection](watermark_localisation/scripts/step4_tune_and_predict.py)
- [Endpoint comparison and clustering](model_equality/RESULTS/report.md)
- [Teacher targets and classifier refitting](unlearning/adaptive.py)

</details>

## Results at a glance

| Challenge | Result | Evaluation |
| --- | --- | --- |
| [Watermark localisation](#watermark-localisation) | **0.6190 mean IoU** | 102-image development holdout used for candidate selection |
| [Model equality](#model-equality) | **0.20** test-set score (team-reported), **0.05** public-split score | The [archived receipt](model_equality/RESULTS/submission_attempt.json) records the public score |
| [Machine unlearning](#machine-unlearning) | **0.1766** public-split score | Submission [3905](unlearning/docs/verification_3905.json) |

## Watermark localisation

Each 512 × 512 photo came with the watermark method and its embedded message. The output was a **128 × 128 mask**. We used the known message to train dense decoders to read bits in marked regions and suppress that signal elsewhere. The final Pixel Seal model was `dense9`, TrustMark used a three-decoder ensemble, and StegaStamp used a U-Net that learned from raw pixels and high-pass detail. [Task and method guide](watermark_localisation/README.md#the-task) · [Final model choices](watermark_localisation/README.md#per-method-what-works)

![Bar chart of six watermark runs on the development holdout, from about 0.30 mean IoU for the average-mask baseline to 0.6190 for the final candidate mix.](docs/figures/watermark-holdout.svg)

**Fig. 2.** Mean intersection over union (IoU) measures mask overlap. The chart follows selected runs on 34 images per watermark method. Those images were held out of training and used to choose candidates. A separate public result of **0.5122** came from an earlier submission, #3275. [Experiment log](watermark_localisation/README.md#results) · [Holdout design](watermark_localisation/README.md#how-we-validate-folds-and-holdout)

## Model equality

Each endpoint contributed 10 replies to each of five shared prompts. We used a signed MMD² score on character bigrams to compare their reply patterns. K-means grouped the 33 endpoints into five candidate families using their pairwise score profiles. Within each family, complete-linkage clustering with a frozen cutoff produced the candidate model groups. [Frozen response data](model_equality/DATA/README.md) · [Method report](model_equality/RESULTS/report.md)

![Dot chart of 33 endpoints grouped into five predicted families. Families A through E have 22, 6, 3, 1, and 1 endpoints. Within B, model groups B1, B2, and B3 have sizes 1, 4, and 1.](docs/figures/model-equality-groups.svg)

**Fig. 3.** The submitted CSV assigns 33 endpoints to seven model groups within five families. Family A alone contains 22 endpoints. K-means was configured for five families. The labelled references came from one family and evaluate model identity only. On 36 reference endpoint pairs, the bigram method achieved **0.721 Matthews correlation coefficient (MCC)**. [Submitted predictions](model_equality/RESULTS/final_predictions.csv) · [Reference validation](model_equality/METHOD/results/bigram/validation.json)

## Machine unlearning

The task was to approximate a reference ViT-B/16 trained without **3,500 designated images** while preserving classification quality across 100 classes. We used clean, saliency-masked, and randomly masked views of the forget images to estimate how much the targeted occlusion changed the teacher's predictions. The estimate set an image-specific weight for mixing the clean and saliency-masked predictions. We used those targets to refit the classifier. [Training entry point](unlearning/adaptive.py) · [Architecture and controls report (PDF)](unlearning/docs/architecture_3905.pdf)

![Unlearning pipeline showing clean, targeted, and random masking views, adaptive targets, and classifier refitting. CPU patch recovery and the A100 rerun both produced the recorded checkpoint 3905 hash.](docs/figures/unlearning-verification.svg)

**Fig. 4.** The CPU patch and A100 rerun reproduced the SHA-256 digest of the scored checkpoint. The archived replay also recorded zero top-1 changes and zero logit error across five views of all 3,500 images. The replay compares versions of checkpoint 3905. [Verification record](unlearning/docs/verification_3905.json) · [Track guide](unlearning/README.md)

## Reproduce the work

| Track | Inputs and entry point |
| --- | --- |
| Watermark localisation | Get the organiser's dataset and starter kit. Follow the [JURECA guide](watermark_localisation/README.md#running-it-on-jureca) to generate synthetic training data, train the candidates, and run selection. See the [final training and selection job](watermark_localisation/slurm/chain_final.sh) for the recorded configuration. [Organiser task dataset](https://huggingface.co/datasets/SprintML/Hackathon_Watermark_Localisation_Task) |
| Model equality | Use Python 3.10+ and NumPy with the committed response snapshot. The [offline predictor](model_equality/README.md#reproduce-predictions-offline) writes a CSV for comparison with the [submitted predictions](model_equality/RESULTS/final_predictions.csv). |
| Machine unlearning | Use the official `model.pt`, Python 3.11+, and the Zstandard CLI for [CPU checkpoint recovery](unlearning/README.md#recover-the-exact-scored-weights-on-cpu). To refit on an A100, follow the [JURECA training guide](unlearning/README.md#reproduce-training-on-jureca) with `forget_images.npz` and the committed CPU readout. [Organiser dataset](https://huggingface.co/datasets/SprintML/unlearning) |

Run the offline model-equality replay from the repository root. Choose a fresh directory under `RESULTS/` on each run.

```sh
cd model_equality
python -m pip install "numpy>=1.24"
python -B RESULTS/run.py --output-dir RESULTS/reproduced
```
