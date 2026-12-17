# CMELNet

**Competitive Margin and Local Evidence Learning for Imbalanced PCB Defect Classification**  
Qi Wang

This release implements the paper's TransNeXt-T model for single-label PCB defect
classification. The [Local Evidence Branch](cmelnet/model.py) selects spatial
features per class and uses a shared [KAN](cmelnet/kan.py) to refine the global
logits. [CMELoss](cmelnet/loss.py) combines gradient equalization with a
class-frequency margin computed from training counts.

## Installation

Use Python 3.11 in a fresh environment. Run from the directory containing this
README. The experiments used PyTorch 2.6.0 with CUDA 12.4. For a specific GPU
build, install the [matching PyTorch and torchvision wheels](https://pytorch.org/get-started/previous-versions/#v260)
first.

```bash
python -m pip install -r requirements.txt
```

## Data

Provide image folders prepared in advance. Each class must have the same folder
name under `train`, `val` and `test`. Images and model weights are not included.

```text
data/
  train/<class_name>/*.jpg
  val/<class_name>/*.jpg
  test/<class_name>/*.jpg
```

## Train and evaluate

```bash
python train.py --data data --output out/cmelnet
```

Training downloads the official
[TransNeXt-T ImageNet-1K weights](https://huggingface.co/DaiShiResearch/transnext-tiny-224-1k/resolve/main/transnext_tiny_224_1k.pth)
on first use. For offline training pass `--weights path/to/transnext_tiny_224_1k.pth`;
`--weights none` starts from scratch. Use a fresh output directory per run.

Training saves `best.pth` at the highest validation G-mean and evaluates that
checkpoint on the test set. `test_metrics.json` reports Macro-F1, Macro-Recall
and G-mean as fractions. G-mean floors each class recall at 1e-12. To evaluate
again without downloading weights:

```bash
python train.py --data data --eval out/cmelnet/best.pth
```

## Experiment settings

The reference run uses 224 × 224 RGB inputs, ImageNet normalization, AdamW
(learning rate 5e-5, weight decay 0.05), cosine annealing, 100 epochs and batches
of 8. The local gain is zero for epochs 1–5 and rises linearly to one at epoch 15.
The checkpoint retains this gain and the class order. Use `--seed` to repeat
with 7, 17, 27, 37 and 77 (default); report the mean and standard deviation.

| Setting | `--cm-weight` λ | `--max-margin` M | `--topk-fraction` ρ | `--local-weight` β |
| --- | ---: | ---: | ---: | ---: |
| Reference (default) | 0.2 | 0.3 | 0.10 | 1.0 |

## Citation and license

Please cite the paper above and the software version in [CITATION.cff](CITATION.cff).
Code: [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for upstream sources and changes.
