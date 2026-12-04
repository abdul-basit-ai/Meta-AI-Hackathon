# European AI Championship · Paris 2026

**Three experiments in AI security and privacy**  
Team **J’ai Deux Passion** · 24-hour hackathon · 21–22 November 2026

> **Problem.** Can we locate an invisible watermark inside a photo, tell which language-model endpoints share an identity, and make a classifier behave more like a model that never saw certain images?
>
> **Answer.** We built a segmentation pipeline for three watermark methods, an offline scorer that groups language-model endpoints by their replies, and an adaptive unlearning method for a pretrained vision transformer. Each track keeps its own code, scoring evidence, and reproduction notes.

[Watermark localisation](#watermark-localisation) · [Model equality](#model-equality) · [Machine unlearning](#machine-unlearning) · [Replay](#replay-the-work)

```mermaid
flowchart LR
    W["Image + known watermark message"] --> WM["Method-specific segmentation"] --> WO["128 × 128 mask"]
    E["Saved replies across five prompts"] --> EM["Bigram comparison + clustering"] --> EO["Family and model labels"]
    U["Original ViT + images to forget"] --> UM["Clean and occluded teacher predictions"] --> UO["Updated classifier checkpoint"]
    classDef watermark fill:#e0f2fe,stroke:#0369a1,color:#082f49
    classDef equality fill:#fff3d4,stroke:#a16207,color:#422006
    classDef unlearning fill:#ede9fe,stroke:#6d28d9,color:#2e1065
    class W,WM,WO watermark
    class E,EM,EO equality
    class U,UM,UO unlearning
```

| Track | Recorded result | Where to check |
| --- | --- | --- |
| Watermark localisation | **0.619 mIoU** on the team's 102-image holdout. The holdout also informed final model selection. | [Experiment history](watermark_localisation/README.md#results) |
| Model equality | **0.05** on the contest public split. The saved CSV assigns 33 endpoints to five predicted families and seven model groups. | [Submission receipt](model_equality/RESULTS/submission_attempt.json) · [Predictions](model_equality/RESULTS/final_predictions.csv) |
| Machine unlearning | **0.1766** on the contest public split for submission **3905**. The published record includes a matching checkpoint digest from an A100 rerun. | [Verification record](unlearning/docs/verification_3905.json) · [Technical report](unlearning/docs/architecture_3905.pdf) |

The scores come from different tasks and evaluation sets. Official held-out standings are outside the evidence recorded here.

## Watermark localisation

Each 512 × 512 photo comes with its watermark method and embedded message. The system predicts a binary 128 × 128 mask, with each cell representing a 4 × 4 region. The final configuration uses a dense decoder for **Pixel Seal**, an ensemble of dense decoders for **TrustMark**, and a learned pixel classifier for **StegaStamp**. The task guide traces the progression from the average-mask baseline through the final configuration. [Task guide](watermark_localisation/README.md) · [Candidate selection](watermark_localisation/scripts/step4_tune_and_predict.py) · [Metric implementation](watermark_localisation/wmloc/metric.py)

The organisers supplied 510 labelled training images and 1,020 test images. The reported **0.619** uses 34 training images held out from fitting per watermark method. Those images also informed the final candidate choice, so the score describes internal development performance. An earlier submission recorded **0.5122** on the public split. [Scores and holdout design](watermark_localisation/README.md#results)

## Model equality

The pipeline compares saved replies from 33 endpoints across a shared five-prompt panel. It measures differences between character bigram distributions, clusters endpoints into five candidate families, then groups likely identical models within each family. The offline runner recreates the submitted 33-row CSV from the frozen responses and configuration. [Data snapshot](model_equality/DATA/README.md) · [Method and assumptions](model_equality/RESULTS/report.md) · [Offline validation](model_equality/RESULTS/cleanup_validation.json)

The frozen model-identity scorer recorded **0.721 MCC** on **36 labelled reference pairs**. All labelled references came from one family, so that comparison leaves the five-family rule unvalidated. The **0.05** above is the separate public contest result for the full submission. [Reference validation](model_equality/METHOD/results/bigram/validation.json) · [Public receipt](model_equality/RESULTS/submission_attempt.json)

## Machine unlearning

The task asks a 100-class ViT-B/16 to behave more like a reference model trained without **3,500 designated images** while preserving classification quality. The implementation uses clean and partially occluded views to build image-specific teacher targets, then refits the classifier to those targets. The team selected checkpoint **3905** for final testing. Its committed verification record documents exact CPU patch recovery and an A100 fit producing the same SHA-256 digest. [Adaptive fit](unlearning/adaptive.py) · [Architecture and controls](unlearning/docs/architecture_3905.pdf) · [Verification record](unlearning/docs/verification_3905.json)

## Replay the work

**Model equality** runs offline from the committed response snapshot. From the repository root, with Python 3.10+ and NumPy installed, use a fresh output directory.

```sh
cd model_equality
python -B RESULTS/run.py --output-dir RESULTS/reproduced
```

[Environment and output details](model_equality/README.md)

**Unlearning** can restore the exact scored weights on CPU using the original organiser checkpoint and the Zstandard CLI. Training uses the organiser checkpoint, the forget images, and the task's CUDA environment. [Recovery and training commands](unlearning/README.md)

**Watermark localisation** uses the organiser dataset and starter kit. The task guide maps the training, candidate selection, and JURECA batch entry points. [Pipeline and cluster setup](watermark_localisation/README.md#running-it-on-jureca)

[Event programme](https://luma.com/iwlbokns) · [Organiser task materials](https://huggingface.co/datasets/SprintML/hackathon) · [Unlearning dataset](https://huggingface.co/datasets/SprintML/unlearning) · [Unlearning background paper](https://arxiv.org/abs/2302.09880)
