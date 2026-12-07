<div align="center">

# European AI Championship · Paris 2026

**Three AI security experiments in 24 hours**  
Team **J’ai Deux Passion** · 21–22 November 2026

</div>

Where in a photo is a hidden watermark? Which language-model endpoints appear to run the same model? Can a classifier behave as though it never saw a particular set of images? We took on all three challenges in Paris. This repository brings together our approaches, results, and ways to reproduce them.

<div align="center">

[Watermark localisation](#watermark-localisation) · [Model equality](#model-equality) · [Machine unlearning](#machine-unlearning) · [Reproduce the work](#reproduce-the-work)

</div>

## At a glance

| Challenge | What we built | Recorded result |
| --- | --- | --- |
| [Watermark localisation](#watermark-localisation) | A segmentation system that picks a separate model for each watermark method | **0.619 mean IoU** on our 102-image development holdout |
| [Model equality](#model-equality) | An offline scorer that groups endpoints by patterns in their replies | **0.20** on the test set (team-reported). The submitted CSV covers **33 endpoints**. |
| [Machine unlearning](#machine-unlearning) | An adaptive classifier refit for a ViT-B/16 with 3,500 images to forget | **0.1766** on the public split for submission **3905** |

## Watermark localisation

The challenge supplied a photo, its watermark method, and the embedded message. We had to mark which parts of the photo contained the watermark on a **128 × 128 grid**. We chose a dense decoder for **Pixel Seal**, an ensemble for **TrustMark**, and a pixel classifier for **StegaStamp**. [Track guide](watermark_localisation/README.md)

![Watermark development holdout mean IoU rises from approximately 0.30 for the average-mask baseline to 0.619 for the final candidate mix.](docs/figures/watermark-holdout.svg)

**Selected development runs.** We held back 34 images per watermark method from fitting and used them to choose the final candidates. An earlier submission scored **0.5122** on the public split. [Experiment log and holdout design](watermark_localisation/README.md#results)

## Model equality

We compared saved replies to the same **five prompts**. Character bigrams gave us a way to measure how similarly endpoints answered. We grouped endpoints into candidate families, then looked for likely instances of the same model within each family. [Method report](model_equality/RESULTS/report.md)

![The five predicted families contain 22, 6, 3, 1, and 1 endpoints. Family B contains three predicted model groups, and each other family contains one.](docs/figures/model-equality-groups.svg)

**What the submitted CSV predicted.** The 33 endpoints were assigned to five families and seven model groups. The labelled references came from one family and yielded **0.721 MCC** on **36 model-identity pairs**. The team reports **0.20** on the test set. The archived submission receipt records **0.05** on the public split. [Submitted predictions](model_equality/RESULTS/final_predictions.csv) · [Reference validation](model_equality/METHOD/results/bigram/validation.json) · [Public receipt](model_equality/RESULTS/submission_attempt.json)

## Machine unlearning

The goal was to bring a 100-class vision transformer closer to a reference model trained without **3,500 designated images**, while preserving classification quality. We refit the classifier using image-specific teacher targets built from clean and partially occluded views. [Track guide](unlearning/README.md)

![CPU patch recovery and a fresh A100 rerun both reproduced the published SHA-256 digest for unlearning checkpoint 3905.](docs/figures/unlearning-verification.svg)

**Checkpoint 3905.** CPU recovery and the A100 rerun produced the same SHA-256 digest. The reference replay matched all top-1 predictions across five views of the 3,500 images. [Verification record](unlearning/docs/verification_3905.json) · [Architecture and controls report (PDF)](unlearning/docs/architecture_3905.pdf)

## Reproduce the work

| Track | Where to start |
| --- | --- |
| Watermark localisation | Follow the [training and selection guide](watermark_localisation/README.md#running-it-on-jureca) with the organiser dataset and starter kit. |
| Model equality | Run the [offline predictor](model_equality/README.md#reproduce-predictions-offline) with Python 3.10+ and NumPy. It uses the committed response snapshot and writes predictions to a fresh output directory. |
| Machine unlearning | Use the [CPU recovery steps](unlearning/README.md#recover-the-exact-scored-weights-on-cpu) to restore the scored checkpoint. The same guide documents an [A100 training rerun](unlearning/README.md#reproduce-training-on-jureca). |

To replay model equality from the repository root:

```sh
cd model_equality
python -B RESULTS/run.py --output-dir RESULTS/reproduced
```

[Event programme](https://luma.com/iwlbokns) · [Organiser task materials](https://huggingface.co/datasets/SprintML/hackathon) · [Unlearning dataset](https://huggingface.co/datasets/SprintML/unlearning) · [Unlearning background paper](https://arxiv.org/abs/2302.09880)
