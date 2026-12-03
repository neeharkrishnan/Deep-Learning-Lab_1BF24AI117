# Deep Learning Lab observations

Accuracies are fractions in the CSVs and percentages below. Model selection uses minimum validation cross-entropy. Test metrics use the winning restored checkpoint.

## Gradient descent

Compare update frequency while holding SGD at a learning rate of 0.01.

Device cpu. Training subset 5,000, validation subset 1,000, held-out test subset 1,000.

| Configuration | Epochs | Updates | Parameters | Seconds | Train loss | Train accuracy | Val loss, first → last | Val accuracy | Accuracy gap | Best val loss (epoch) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Batch | 4 | 4 | 118,282 | 0.84 | 2.2984 | 12.84% | 2.3002 → 2.2979 | 13.50% | -0.66 pp | 2.2979 (4) |
| Stochastic | 4 | 20,000 | 118,282 | 4.75 | 0.4896 | 80.52% | 0.7055 → 0.6002 | 76.40% | +4.12 pp | 0.5573 (3) |
| Mini-batch | 4 | 316 | 118,282 | 0.88 | 1.6130 | 47.62% | 2.2329 → 1.6288 | 47.50% | +0.12 pp | 1.6288 (4) |

Stochastic SGD ended at 76.40% validation accuracy after 20,000 updates. Mini-batch reached 47.50% after 316 updates, while full-batch reached 13.50% after 4 updates.

Batch averages all training gradients before updating. Stochastic updates after every image, exposing the weights to noisier gradients. Mini-batch averages a subset. Equal epoch counts therefore give different update budgets.

**Conclusion.** Stochastic at epoch 3 had the lowest validation loss (0.5573). Its held-out test loss was 0.5450 and accuracy was 78.90%.

## Optimizers

Compare SGD (0.05), momentum SGD (0.03, momentum 0.9), Adam (0.001), and RMSprop (0.0005) at constant learning rates.

Device cpu. Training subset 5,000, validation subset 1,000, held-out test subset 1,000.

| Configuration | Epochs | Updates | Parameters | Seconds | Train loss | Train accuracy | Val loss, first → last | Val accuracy | Accuracy gap | Best val loss (epoch) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SGD | 4 | 316 | 118,282 | 0.90 | 0.8007 | 69.46% | 1.4512 → 0.8609 | 68.20% | +1.26 pp | 0.8609 (4) |
| Momentum | 4 | 316 | 118,282 | 0.91 | 0.4929 | 80.86% | 0.8699 → 0.5716 | 78.30% | +2.56 pp | 0.5716 (4) |
| Adam | 4 | 316 | 118,282 | 0.96 | 0.5135 | 82.26% | 0.8744 → 0.5619 | 82.00% | +0.26 pp | 0.5619 (4) |
| RMSprop | 4 | 316 | 118,282 | 0.97 | 0.5445 | 79.22% | 0.8893 → 0.6166 | 77.80% | +1.42 pp | 0.6166 (4) |

Relative to SGD, last-epoch validation accuracy changed by +10.10 percentage points with momentum, +13.80 with Adam and +9.60 with RMSprop.

Momentum accumulates a running update direction. Adam and RMSprop adapt step sizes using gradient statistics. The measured ranking applies to these learning rates.

**Conclusion.** Adam at epoch 4 had the lowest validation loss (0.5619). Its held-out test loss was 0.5898 and accuracy was 78.40%.

## Learning rates

Compare Adam at constant 0.001 with Adam and StepLR, starting at 0.001.

Device cpu. Training subset 5,000, validation subset 1,000, held-out test subset 1,000.

| Configuration | Epochs | Updates | Parameters | Seconds | Train loss | Train accuracy | Val loss, first → last | Val accuracy | Accuracy gap | Best val loss (epoch) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Constant | 4 | 316 | 118,282 | 0.96 | 0.5135 | 82.26% | 0.8744 → 0.5619 | 82.00% | +0.26 pp | 0.5619 (4) |
| StepLR | 4 | 316 | 118,282 | 0.95 | 0.5271 | 80.24% | 0.8744 → 0.5801 | 78.80% | +1.44 pp | 0.5801 (4) |

StepLR ended with higher validation loss (scheduled minus constant +0.0183). Validation accuracy changed by -3.20 percentage points relative to constant Adam.

StepLR multiplies the rate by 0.3 after each interval of half the epoch budget (rounded down, with a minimum interval of one epoch).

**Conclusion.** Constant at epoch 4 had the lowest validation loss (0.5619). Its held-out test loss was 0.5898 and accuracy was 78.40%.

## Regularization and early stopping

Use a small training subset and a width-512 MLP to compare the baseline, dropout (0.4), L2 (weight decay 0.001), affine augmentation, and validation-loss early stopping.

Device cpu. Training subset 256, validation subset 1,000, held-out test subset 1,000.

| Configuration | Epochs | Updates | Parameters | Seconds | Train loss | Train accuracy | Val loss, first → last | Val accuracy | Accuracy gap | Best val loss (epoch) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 40 | 160 | 669,706 | 1.36 | 0.0134 | 100.00% | 1.8767 → 1.2416 | 72.70% | +27.30 pp | 0.8260 (13) |
| Dropout | 40 | 160 | 669,706 | 1.42 | 0.1177 | 95.31% | 2.0274 → 1.2764 | 70.70% | +24.61 pp | 0.8154 (21) |
| L2 | 40 | 160 | 669,706 | 1.41 | 0.0220 | 100.00% | 1.8812 → 1.1505 | 72.00% | +28.00 pp | 0.8268 (13) |
| Augmentation | 40 | 160 | 669,706 | 1.63 | 0.4758 | 82.03% | 1.9480 → 0.8782 | 70.30% | +11.73 pp | 0.8413 (37) |
| Early stopping | 18 | 72 | 669,706 | 0.61 | 0.1979 | 93.36% | 1.8767 → 0.9452 | 71.50% | +21.86 pp | 0.8260 (13) |

Overfitting was observed when comparing baseline epoch 13 with epoch 40. Training loss moved from 0.2954 to 0.0134 and validation loss from 0.8260 to 1.2416. Early stopping triggered after 18 epochs and restored epoch 13. Final accuracy gaps are shown as training minus validation.

Dropout randomly disables activations during training. L2 penalizes large weights. Augmentation varies training inputs. Early stopping limits training once validation loss stops improving and restores the lowest-loss checkpoint.

**Conclusion.** Dropout at epoch 21 had the lowest validation loss (0.8154). Its held-out test loss was 0.8494 and accuracy was 68.80%.

## Plain and residual MLPs

Compare three two-layer plain and residual blocks using Adam at 0.001.

Device cpu. Training subset 5,000, validation subset 1,000, held-out test subset 1,000.

| Configuration | Epochs | Updates | Parameters | Seconds | Train loss | Train accuracy | Val loss, first → last | Val accuracy | Accuracy gap | Best val loss (epoch) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain | 4 | 316 | 200,842 | 1.13 | 0.7900 | 67.68% | 1.1689 → 0.8666 | 66.20% | +1.48 pp | 0.8666 (4) |
| Residual | 4 | 316 | 200,842 | 1.25 | 0.4686 | 82.52% | 0.7510 → 0.5363 | 82.10% | +0.42 pp | 0.5363 (4) |

Residual minus plain last-epoch validation accuracy was +15.90 percentage points. The validation-loss difference was -0.3304, and both models had 200,842 trainable parameters.

The shortcut adds an identity tensor before each block's output ReLU. It creates a direct path for gradient flow and adds zero trainable parameters.

**Conclusion.** Residual at epoch 4 had the lowest validation loss (0.5363). Its held-out test loss was 0.5744 and accuracy was 78.10%.

## Summary

- **Gradient descent** — Stochastic, validation loss 0.5573, test accuracy 78.90%, 6.46 s total training and validation.
- **Optimizers** — Adam, validation loss 0.5619, test accuracy 78.40%, 3.74 s total training and validation.
- **Learning rates** — Constant, validation loss 0.5619, test accuracy 78.40%, 1.91 s total training and validation.
- **Regularization and early stopping** — Dropout, validation loss 0.8154, test accuracy 68.80%, 6.41 s total training and validation.
- **Plain and residual MLPs** — Residual, validation loss 0.5363, test accuracy 78.10%, 2.38 s total training and validation.

The regularization experiment uses fewer training images. Each experiment selects its own checkpoint, so differences across experiments reflect the full training setup.
