# TruthLens: Lightweight AI-Generated Image Detection

A compact model that tells AI-generated images from real ones, small enough to be aimed at mobile use.

![Model pipeline](images/fig1_pipeline.png)

## Overview

TruthLens asks whether a small image model can learn from a larger one, and then be compressed without losing accuracy. A ResNet-50 teacher trains a MobileNetV3-Small student, which is then partly converted to INT8. The data is a balanced 132,000-image subset of GenImage, covering eight image generators.

## Key results

Mean and standard deviation over three training seeds, on 16,000 test images the models had not seen:

| Model | Test accuracy | File size | CPU latency |
|---|---|---|---|
| M0: baseline | 96.32% ± 0.13 | 5.84 MiB | 6.82 ms |
| M1: distilled | 96.42% ± 0.36 | 5.84 MiB | 6.83 ms |
| **M2: distilled and quantized** | **96.62% ± 0.18** | **1.87 MiB** | **6.12 ms** |

- M2 is 3.11 times smaller and 10.3% faster than M1.
- Distillation alone added only 0.10 percentage points, which is within the variation between seeds.
- Converting every layer to INT8 dropped validation accuracy to 59.76%. Keeping seven sensitive blocks in FP32 and using quantization-aware training solved this.
- Neither of the two starting hypotheses was fully supported. The paper explains why.

![Results for each seed](images/fig3_three_seed.png)

## Tools used

Python, PyTorch, torchvision, MobileNetV3-Small, ResNet-50, INT8 quantization, Google Colab

## What is in the repo

| Folder | Contents |
|---|---|
| `notebooks/` | Pilot, M0 training, M1 and M2 training, multi-seed experiments, final evaluation |
| `data/` | Train, validation and test lists, the notebook that builds the dataset, and saved M0 results |
| `reports/` | Final paper with LaTeX source, poster, and the reports for each project item |
| `images/` | Figures from the paper |

## How to run it

1. Install the libraries: `pip install -r requirements.txt`
2. Build the image subset from [GenImage](https://github.com/GenImage-Dataset/GenImage) with `data/CS4085_Dataset_Generation_Code.ipynb`. The images are not included here.
3. Open the notebooks in Google Colab with a GPU, in this order: Item 2, Item 3, Item 4 multi-seed experiments, Item 4 final evaluation. Update the file paths to match your own storage.

## Demo

[Watch the TruthLens app demo on YouTube](https://youtu.be/ipaxjiXzoPY)

## Team

Nafeesa Mahek and Najeyah Waseem. Supervised by Dr. Naila Marir.

This is a copy of the [original team repository](https://github.com/Nafeesa-Mahek/CS4085-TruthLens-TinyDL-Deep-Learning-Project).

## Course and licence

CS4085 Deep Learning, Effat University, Fall 2026. Shared for academic and portfolio use. GenImage and ImageNet images remain under their own licences.
