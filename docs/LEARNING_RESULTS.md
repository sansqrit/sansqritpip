# Learning results

Sansqrit 2.0.0a28, Python 3.14.3, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0; Windows 11, 4 cores. Written by `tools/learning_report.py` in 214 s.

All circuits were simulated on this computer. No quantum computer, GPU or cloud was used, and nothing here is evidence of a quantum advantage. Times depend on what else the computer is doing: compare them within a table only.

## Summary

| data | with a circuit | held-out value | without | held-out value | measure |
|---|---|---|---|---|---|
| moons (made by formula) | circuit (VQC or VQR) | 0.992 | RBF kernel | 0.992 | auc |
| rings (made by formula) | trained kernel | 0.911 | RBF kernel | 0.904 | auc |
| linear (made by formula) | hybrid network | 0.996 | small network | 0.995 | auc |
| curve (made by formula) | fidelity kernel | 0.22 | RBF kernel | 0.232 | rmse |
| breast cancer (real data, 160 rows, 4 features) | kernel with 20 landmarks | 0.989 | nearest neighbours | 0.982 | auc |
| diabetes (real data, 160 rows, 4 features) | hybrid network | 0.839 | linear ridge regression | 0.736 | rmse |

A difference larger than the spread over the splits was in favour of a circuit on no data set, and in favour of a classical method on no data set. The rest are ties. Both sides had seven methods with two settings each. The method shown is the one that was best on the validation rows; the test rows had no part in the choice.

## One circuit, 50 parameter settings (MR-020, MR-021, GL-041)

| qubits | gates | prepare, cold ms | prepare, warm ms | value, ms per setting | new circuit each time, ms | value and all derivatives, ms | shifted circuits | circuits for differences | largest error, values | against differences |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 16 | 0.505 | 0.0958 | 0.0395 | 1.34 | 0.122 | 32 | 4 | 9e-16 | 4e-10 |
| 6 | 34 | 0.909 | 0.188 | 0.117 | 1.81 | 0.46 | 68 | 4 | 1e-15 | 9e-10 |
| 8 | 69 | 2.07 | 0.365 | 0.68 | 4.18 | 2.26 | 138 | 4 | 1e-15 | 2e-09 |

Two parameters are shared by all gates. 'New circuit each time' binds a fresh circuit and simulates it. The last column is limited by the finite differences themselves.

## What is reused, and what is not (GL-042, GL-046)

| work | reused | ms |
|---|---|---|
| the same structure 40 times | 39 | 0.272 |
| 40 random structures (negative control) | 0 | 1.34 |
| kernel of 128 rows, first time | 0 | 9.19 |
| kernel of 128 rows, again | all blocks | 3.09 |
| 32 rows added | all old blocks | 5.48 |
| kernel of 160 rows without blocks | - | 1.51 |

Random structures never repeat, so nothing is reused. For kernels calculated exactly on this computer the blocks can be slower than starting again; they pay off when each entry is measured with shots. All results are equal to the direct ones.

## Shorter circuits with the same derivatives (QML-029)

| model | gates | shifted circuits | compile, ms | derivative before, ms | after, ms | largest difference |
|---|---|---|---|---|---|---|
| data re-uploading | 40 to 30 | 56 to 40 | 4.63 | 6.66 | 5.26 | 4e-15 |
| quantum convolutional network | 88 to 80 | 188 to 188 | 16.6 | 62.6 | 55.9 | 5e-15 |
| quantum recurrent network | 85 to 83 | 170 to 166 | 4.69 | 9.68 | 9.6 | 1e-14 |
| quantum graph network | 40 to 40 | 80 to 80 | 1.83 | 6.88 | 6.84 | 0e+00 |

Derivatives for 32 rows; both models were timed in turns. The saving matters most on hardware, where each shifted circuit is a run.

## Which simulator: learned choice on new circuits (GL-060, QML-028)

| choice | seconds for all circuits | within 10% of the best |
|---|---|---|
| learned | 0.114 | 97% |
| usual rule | 0.114 | 97% |
| best possible | 0.11 | 100% |

The learned choice was about as fast as the usual rule. Trained on 175 runs, tested on 36 new circuits of 4 to 14 qubits. The predicted time is wrong by a factor of 1.1 in the median. Memory is not predicted but calculated, and routes above the limit are never offered. The model belongs to the computer it was trained on.

## Order of tensor contractions on new networks (GL-061)

| tensors | greedy | learned alone | cheaper of both | greedy, worst | learned, worst | cheaper of both, worst |
|---|---|---|---|---|---|---|
| 8 | 1.32 | 1.11 | 1.07 | 6.58 | 1.74 | 1.46 |
| 10 | 1.24 | 1.19 | 1.09 | 2.52 | 2.36 | 1.57 |
| 12 | 1.24 | 1.14 | 1.08 | 3.65 | 1.72 | 1.62 |

Multiplications divided by those of the best order (1 is perfect; geometric mean). Trained on the best orders of networks with 6 to 9 tensors. The costs are formulas, so the package compares both orders before it starts and takes the cheaper one.

## What a cache keeps, on new request lists (GL-062)

| requests | keep the latest (LRU) | seconds per byte (greedy dual) | learned | with knowledge of the future |
|---|---|---|---|---|
| half of the requests never return | 27.9% | 33.0% | 35.4% | 50.9% |
| a loop longer than the cache | 0.0% | 55.3% | 77.4% | 79.8% |

Share of the building time that was saved, with room for about 10 entries. The request lists are made by formula. The last column is a yardstick and exact only for entries of equal size and cost.

## Agreement of derivatives (GL-052, GL-053, GL-054)

| model | weights | shifted circuits per row | reverse pass against shift rule | reverse pass against differences | with noise, against differences |
|---|---|---|---|---|---|
| data re-uploading | 26 | 28 | 5e-16 | 4e-10 | 5e-10 |
| quantum convolutional network | 15 | 76 | 8e-16 | 4e-10 | 2e-10 |
| quantum recurrent network | 15 | 86 | 7e-16 | 6e-10 | 9e-10 |
| quantum graph network | 8 | 36 | 6e-16 | 3e-10 | 8e-10 |

Largest difference over 4 rows and all weights. Differences with a step of 1e-6 are themselves only right to about 1e-9. PyTorch and JAX are compared in the tests.

## Held-out comparison: moons (made by formula)

| method | auc | spread over seeds | accuracy | f1 | calibration error |
|---|---|---|---|---|---|
| circuit (VQC or VQR) | 0.992 | 0.00612 | 0.94 | 0.94 | 0.0767 |
| hybrid network | 0.956 | 0.0214 | 0.87 | 0.876 | 0.116 |
| fidelity kernel | 0.982 | 0.0122 | 0.925 | 0.926 | 0.106 |
| projected kernel | 0.995 | 0.0057 | 0.945 | 0.946 | 0.0803 |
| trained kernel | 0.957 | 0.0302 | 0.865 | 0.866 | 0.0941 |
| kernel from 200 shots, repaired | 0.941 | 0.066 | 0.89 | 0.892 | 0.125 |
| kernel with 20 landmarks | 0.982 | 0.0122 | 0.925 | 0.926 | 0.106 |
| logistic regression | 0.962 | 0.0188 | 0.885 | 0.884 | 0.132 |
| RBF kernel | 0.992 | 0.00779 | 0.945 | 0.946 | 0.0828 |
| small network | 0.97 | 0.0211 | 0.9 | 0.899 | 0.118 |
| nearest neighbours | 0.986 | 0.0123 | 0.94 | 0.939 | 0.0972 |
| Laplace kernel | 0.986 | 0.0122 | 0.94 | 0.94 | 0.0919 |
| tensor network (classical) | 0.946 | 0.0296 | 0.86 | 0.859 | 0.102 |
| larger network | 0.991 | 0.00647 | 0.94 | 0.94 | 0.0704 |

160 rows, 2 features, 5 splits, two settings per method chosen on validation rows. Best on validation rows with a circuit: circuit (VQC or VQR); without: RBF kernel.

## Held-out comparison: rings (made by formula)

| method | auc | spread over seeds | accuracy | f1 | calibration error |
|---|---|---|---|---|---|
| circuit (VQC or VQR) | 0.922 | 0.0271 | 0.82 | 0.818 | 0.12 |
| hybrid network | 0.888 | 0.066 | 0.83 | 0.826 | 0.148 |
| fidelity kernel | 0.892 | 0.00795 | 0.83 | 0.83 | 0.139 |
| projected kernel | 0.903 | 0.0307 | 0.81 | 0.794 | 0.155 |
| trained kernel | 0.911 | 0.0282 | 0.845 | 0.842 | 0.127 |
| kernel from 200 shots, repaired | 0.83 | 0.0472 | 0.745 | 0.729 | 0.172 |
| kernel with 20 landmarks | 0.892 | 0.00795 | 0.83 | 0.83 | 0.139 |
| logistic regression | 0.535 | 0.0978 | 0.53 | 0.507 | 0.156 |
| RBF kernel | 0.904 | 0.00659 | 0.835 | 0.824 | 0.117 |
| small network | 0.916 | 0.0327 | 0.845 | 0.839 | 0.157 |
| nearest neighbours | 0.875 | 0.0482 | 0.8 | 0.775 | 0.141 |
| Laplace kernel | 0.88 | 0.0349 | 0.815 | 0.8 | 0.191 |
| tensor network (classical) | 0.927 | 0.0234 | 0.855 | 0.84 | 0.119 |
| larger network | 0.918 | 0.0183 | 0.845 | 0.838 | 0.133 |

160 rows, 2 features, 5 splits, two settings per method chosen on validation rows. Best on validation rows with a circuit: trained kernel; without: RBF kernel.

## Held-out comparison: linear (made by formula)

| method | auc | spread over seeds | accuracy | f1 | calibration error |
|---|---|---|---|---|---|
| circuit (VQC or VQR) | 0.973 | 0.0259 | 0.91 | 0.908 | 0.0927 |
| hybrid network | 0.996 | 0.00518 | 0.955 | 0.954 | 0.0495 |
| fidelity kernel | 0.946 | 0.0377 | 0.905 | 0.904 | 0.107 |
| projected kernel | 0.923 | 0.0409 | 0.83 | 0.82 | 0.125 |
| trained kernel | 0.98 | 0.0151 | 0.9 | 0.897 | 0.114 |
| kernel from 200 shots, repaired | 0.906 | 0.0704 | 0.84 | 0.838 | 0.143 |
| kernel with 20 landmarks | 0.955 | 0.0315 | 0.895 | 0.891 | 0.108 |
| logistic regression | 0.993 | 0.00779 | 0.94 | 0.939 | 0.132 |
| RBF kernel | 0.943 | 0.0667 | 0.87 | 0.865 | 0.12 |
| small network | 0.995 | 0.00637 | 0.955 | 0.953 | 0.0445 |
| nearest neighbours | 0.948 | 0.0276 | 0.875 | 0.868 | 0.0811 |
| Laplace kernel | 0.979 | 0.0138 | 0.905 | 0.901 | 0.126 |
| tensor network (classical) | 0.927 | 0.0302 | 0.885 | 0.881 | 0.131 |
| larger network | 0.991 | 0.00783 | 0.945 | 0.943 | 0.0492 |

160 rows, 3 features, 5 splits, two settings per method chosen on validation rows. Best on validation rows with a circuit: hybrid network; without: small network.

## Held-out comparison: curve (made by formula)

| method | rmse | spread over seeds | r2 |
|---|---|---|---|
| circuit (VQC or VQR) | 0.274 | 0.0482 | 0.627 |
| hybrid network | 0.284 | 0.0484 | 0.605 |
| fidelity kernel | 0.22 | 0.0202 | 0.765 |
| projected kernel | 0.253 | 0.0358 | 0.689 |
| trained kernel | 0.245 | 0.0294 | 0.704 |
| kernel from 200 shots, repaired | 0.279 | 0.0375 | 0.616 |
| kernel with 20 landmarks | 0.22 | 0.0202 | 0.765 |
| linear ridge regression | 0.454 | 0.0407 | -0.000692 |
| RBF kernel | 0.232 | 0.0145 | 0.737 |
| small network | 0.228 | 0.0252 | 0.747 |
| nearest neighbours | 0.278 | 0.0253 | 0.624 |
| Laplace kernel | 0.275 | 0.0261 | 0.631 |
| tensor network (classical) | 0.313 | 0.0221 | 0.523 |
| larger network | 0.228 | 0.0224 | 0.744 |

160 rows, 2 features, 5 splits, two settings per method chosen on validation rows. Best on validation rows with a circuit: fidelity kernel; without: RBF kernel.

## Held-out comparison: breast cancer (real data, 160 rows, 4 features)

| method | auc | spread over seeds | accuracy | f1 | calibration error |
|---|---|---|---|---|---|
| circuit (VQC or VQR) | 0.975 | 0.00614 | 0.93 | 0.943 | 0.0718 |
| hybrid network | 0.941 | 0.0562 | 0.915 | 0.928 | 0.0789 |
| fidelity kernel | 0.982 | 0.014 | 0.94 | 0.951 | 0.0939 |
| projected kernel | 0.973 | 0.0111 | 0.92 | 0.936 | 0.115 |
| trained kernel | 0.973 | 0.0225 | 0.925 | 0.938 | 0.095 |
| kernel from 200 shots, repaired | 0.97 | 0.0237 | 0.92 | 0.937 | 0.101 |
| kernel with 20 landmarks | 0.989 | 0.0126 | 0.945 | 0.957 | 0.101 |
| logistic regression | 0.987 | 0.0118 | 0.93 | 0.945 | 0.145 |
| RBF kernel | 0.982 | 0.0109 | 0.94 | 0.952 | 0.0854 |
| small network | 0.984 | 0.0126 | 0.93 | 0.942 | 0.0608 |
| nearest neighbours | 0.982 | 0.0264 | 0.95 | 0.961 | 0.0678 |
| Laplace kernel | 0.984 | 0.0125 | 0.93 | 0.944 | 0.101 |
| tensor network (classical) | 0.94 | 0.0194 | 0.895 | 0.918 | 0.0973 |
| larger network | 0.986 | 0.0129 | 0.94 | 0.95 | 0.0641 |

160 rows, 4 features, 5 splits, two settings per method chosen on validation rows. Best on validation rows with a circuit: kernel with 20 landmarks; without: nearest neighbours.

## Held-out comparison: diabetes (real data, 160 rows, 4 features)

| method | rmse | spread over seeds | r2 |
|---|---|---|---|
| circuit (VQC or VQR) | 0.867 | 0.0926 | 0.14 |
| hybrid network | 0.839 | 0.101 | 0.211 |
| fidelity kernel | 0.854 | 0.116 | 0.179 |
| projected kernel | 0.877 | 0.117 | 0.132 |
| trained kernel | 0.822 | 0.0896 | 0.24 |
| kernel from 200 shots, repaired | 0.947 | 0.111 | -0.0161 |
| kernel with 20 landmarks | 0.855 | 0.115 | 0.176 |
| linear ridge regression | 0.736 | 0.105 | 0.39 |
| RBF kernel | 0.914 | 0.163 | 0.0385 |
| small network | 0.856 | 0.103 | 0.172 |
| nearest neighbours | 0.803 | 0.0966 | 0.272 |
| Laplace kernel | 0.837 | 0.087 | 0.218 |
| tensor network (classical) | 0.884 | 0.139 | 0.106 |
| larger network | 0.847 | 0.145 | 0.167 |

160 rows, 4 features, 5 splits, two settings per method chosen on validation rows. Best on validation rows with a circuit: hybrid network; without: linear ridge regression.

## Shots that grow with the noise of the derivative (GL-056)

| shots in total | adaptive, median loss | 20 shots fixed, median loss | linear regression |
|---|---|---|---|
| 100,000 | 0.00183 | 0.00238 | 3.87e-05 |
| 400,000 | 0.000885 | 0.00152 | 3.87e-05 |
| 1,600,000 | 0.000406 | 0.00355 | 3.87e-05 |

Loss calculated exactly after training; the target can be reached by the circuit, so 0 is possible.

## Natural gradient (GL-057)

| method | training error half way | training error | held-out error | circuits per step and row |
|---|---|---|---|---|
| plain | 0.192 | 0.183 | 0.186 | 21 |
| natural | 0.13 | 0.0808 | 0.0892 | 705 |
| adam | 0.108 | 0.03 | 0.0577 | 21 |
| linear regression | - | 0.183 | 0.211 | - |
| RBF kernel | - | 0.0311 | 0.171 | - |

Mean squared errors. The natural gradient needs the metric of the states, which costs a device many more circuits per step.

## Vanishing derivatives (GL-055)

| circuit | 2 qubits | 4 qubits | 6 qubits | 8 qubits | factor per qubit | classical network, factor |
|---|---|---|---|---|---|---|
| 4 layers | 0.13 | 0.0692 | 0.0638 | 0.0688 | 0.905 | 0.83 |
| as deep as wide, all qubits read | 0.0617 | 0.00692 | 0.00121 | 0.000343 | 0.421 | 0.788 |

Variance of one derivative over 100 random starts. A factor near 0.5 or below means that training soon needs an exponential number of shots.

## Fewer kernel entries (QML-033, GL-048)

| landmarks | chosen by | relative error | best possible | pairs | pairs of the full kernel | numbers stored | stored in full |
|---|---|---|---|---|---|---|---|
| 5 | pivoted | 0.0665 | 0.0296 | 800 | 12720 | 825 | 25600 |
| 5 | random | 0.14 | 0.0296 | 800 | 12720 | 825 | 25600 |
| 10 | pivoted | 0.00275 | 0.00037 | 1600 | 12720 | 1700 | 25600 |
| 10 | random | 0.0102 | 0.00037 | 1600 | 12720 | 1700 | 25600 |
| 20 | pivoted | 3.89e-15 | 5.63e-16 | 3200 | 12720 | 2436 | 25600 |
| 20 | random | 7.63e-15 | 5.63e-16 | 3200 | 12720 | 2520 | 25600 |
| 40 | pivoted | 3.89e-15 | 2.86e-16 | 6400 | 12720 | 2436 | 25600 |
| 40 | random | 1.15e-15 | 2.86e-16 | 6400 | 12720 | 2800 | 25600 |

160 rows. Accuracy with 20 landmarks is in the held-out comparisons.

## Search for an embedding (QML-011, GL-044, GL-045)

| method | auc | spread over seeds |
|---|---|---|
| embedding | 1 | 0 |
| RBF kernel | 0.999 | 0.00311 |

Chosen on validation rows: angle, ridge 0.01. Cost of loading one row: angle: 2 qubits, 0 two-qubit gates; two layers: 2 qubits, 2 two-qubit gates; two layers on half the qubits: 1 qubits, 0 two-qubit gates; amplitude: 1 qubits, 0 two-qubit gates.

## Fewer features, and what training would cost on a device (QML-005, QML-006, GL-066)

| features and qubits | auc | spread over seeds | change |
|---|---|---|---|
| 6 | 0.902 | 0.0645 | 0 |
| 4 | 0.9 | 0.0681 | -0.00167 |
| 2 | 0.857 | 0.0229 | -0.0442 |

Training and predicting with 1,000 shots per circuit would take 2.9e+08 shots with 6 qubits and 1e+08 with 2. Logistic regression on the same rows takes about 57,840 arithmetic operations.

## Starting points and growing layers (QML-024)

| method | final loss | variance of the derivative at the start |
|---|---|---|
| random start | 0.0784 | 0.0109 |
| small start | 0.0754 | 0.00529 |
| layer by layer | 0.0747 | 0.00276 |
| linear | 0.197 | - |
| network of equal size | 0.0296 | - |

Every circuit had 3,920 circuit runs per row; 24 weights.

## Ensembles with equal total work (QML-017)

| method | auc | spread over seeds | training steps in total |
|---|---|---|---|
| ensemble | 0.919 | 0.0521 | 80 |
| one long training | 0.947 | 0.0328 | 80 |
| one member | 0.915 | 0.0385 | 20 |
| classical ensemble | 0.961 | 0.0297 | 80 |

Classical ensemble better on this data.

## Training with noise in the loss (QML-026)

| trained | noisy loss | ideal loss | noisy accuracy from shots | classical accuracy |
|---|---|---|---|---|
| ideal | 0.393 ± 0.068 | 0.333 ± 0.089 | 0.917 ± 0.048 | 0.903 ± 0.037 |
| noisy | 0.350 ± 0.060 | 0.285 ± 0.087 | 0.944 ± 0.056 | 0.903 ± 0.037 |

Calibration: invented rates, 2026-12-23; error rates {'one': 0.01, 'two': 0.05, 'readout': 0.03}. Held-out rows, mean and standard error over seeds.

## Transfer from 360 rows to 40 (QML-040)

| method | auc | spread over seeds |
|---|---|---|
| circuit head | 0.883 | 0.217 |
| classical head | 1 | 0 |
| circuit head, untrained body | 0.583 | 0.238 |
| classical head, untrained body | 0.358 | 0.353 |
| network from scratch | 0.892 | 0.0913 |

No clear difference. Trained numbers of the heads: {'circuit head': 10, 'classical head': 9, 'network from scratch': 17}.

## Convolutional networks (QML-014)

| method | auc | spread over seeds | trained numbers |
|---|---|---|---|
| quantum convolutional network | 0.94 | 0.104 | 24 |
| convolutional network | 1 | 0 | 16 |
| logistic regression | 0.41 | 0.137 | - |

No clear difference. Per added qubit the variance of the derivative changes by a factor of 0.82 for the convolutional circuit and 0.73 for layers on all qubits, up to 8 qubits.

## Forecasts, tested forward in time (QML-015)

| method | rmse | spread over seeds | trained numbers |
|---|---|---|---|
| quantum recurrent network | 0.399 | 0.132 | 17 |
| quantum reservoir | 0.251 | 0.0466 | - |
| recurrent network | 0.223 | 0.0693 | 29 |
| echo-state network | 0.195 | 0.0272 | - |
| linear | 0.175 | 0.0352 | - |

No clear difference. Repeating the last value gives 0.345. Every test part is later than everything used for training and choice.

## Graphs with 5 nodes: is there a triangle? (QML-016)

| method | auc | spread over seeds | trained numbers |
|---|---|---|---|
| quantum graph network | 0.949 | 0.0709 | 10 |
| graph neural network | 0.956 | 0.0645 | 85 |
| Weisfeiler-Lehman kernel | 0.934 | 0.0809 | - |

No clear difference.

## Tensor networks (GL-058, QML-045)

| method | auc | spread over seeds |
|---|---|---|
| tensor network | 1 | 0 |
| neural network | 0.979 | 0.0361 |
| RBF kernel | 1 | 0 |
| linear | 0.662 | 0.136 |

No clear difference. Trained numbers: tensor network with bond 2 (classical) 19, tensor network with bond 4 (classical) 69, network with 4 hidden units 17, network with 17 hidden units 69. Calculation: classical; no circuit is run or simulated.

## Unusual rows (QML-037)

| method | average precision | false reports at 90% recall |
|---|---|---|
| quantum kernel | 0.971 | 0.0125 |
| RBF kernel | 0.968 | 0.02 |
| isolation forest | 0.336 | 0.412 |
| autoencoder | 0.514 | 0.19 |

Normal rows on a ring, strange ones inside. Guessing gives 0.20.

## Groups without labels (QML-038)

| method | stability | silhouette | agreement with truth | kernel entries |
|---|---|---|---|---|
| quantum kernel | 0.764 | 0.55 | 0.811 | 8100 |
| RBF kernel | 0.649 | 0.445 | 0.63 | 8100 |
| k-means | 0.784 | 0.554 | 0.835 | 8100 |

Stability is the agreement between seeds that each leave out a tenth of the rows.

## A network as wave function (GL-059)

| spins | field | exact energy | network | measured on new samples | circuit of similar size | best product state | error of the derivative |
|---|---|---|---|---|---|---|---|
| 4 | 0.5 | -3.42703 | -3.38088 | -3.3846 ± 0.0040 | -3.38081 | -3.33333 | 7e-10 |
| 6 | 1 | -7.29623 | -7.29564 | -7.2949 ± 0.0016 | -7.10698 | -6.80000 | 1e-09 |
| 8 | 1 | -9.83795 | -9.83619 | -9.8387 ± 0.0029 | -9.62824 | -9.28571 | 2e-09 |

Ising chain in a transverse field. The exact value is known here, so the error is visible.

## Drawing bit strings (QML-042, QML-044, GL-068)

| training | method | distance to held-out data | spread over seeds | diversity, bits |
|---|---|---|---|---|
| adversarial | circuit | 0.0993 | 0.0409 | 1.76 |
| adversarial | independent bits | 0.573 | 0.0196 | 2.98 |
| adversarial | autoregressive | 0.137 | 0.015 | 2.26 |
| adversarial | classical Boltzmann machine | 0.0823 | 0.0224 | 1.75 |
| adversarial | the training data | 0.078 | 0.0223 | 1.76 |
| born | circuit | 0.0823 | 0.0224 | 1.73 |
| born | independent bits | 0.573 | 0.0196 | 2.98 |
| born | autoregressive | 0.137 | 0.015 | 2.26 |
| born | classical Boltzmann machine | 0.0823 | 0.0224 | 1.75 |
| born | the training data | 0.078 | 0.0223 | 1.76 |
| boltzmann | circuit | 0.0827 | 0.0225 | 1.76 |
| boltzmann | independent bits | 0.573 | 0.0196 | 2.98 |
| boltzmann | autoregressive | 0.137 | 0.015 | 2.26 |
| boltzmann | classical Boltzmann machine | 0.0823 | 0.0224 | 1.75 |
| boltzmann | the training data | 0.078 | 0.0223 | 1.76 |

Experimental, without noise. Distance is the total variation distance, also for the training data itself. The tempered classical sampler was 0.009 away from a known distribution over 16 states.

## Decisions (QML-039)

| method | value after 100 episodes | value after 400 episodes | value after 1200 episodes | variance over seeds, last | episodes to 90% of the way |
|---|---|---|---|---|---|
| circuit | 1.42 | 1.49 | 1.5 | 3.16e-05 | not reached |
| table policy | 1.93 | 5.19 | 7.06 | 0.000192 | 1200 |
| Q-learning | 7.29 | 7.29 | 7.29 | 0 | 100 |

A walk over 4 places. Best possible value 7.29, random choice 1.06.

## Compressing states (QML-043)

| qubits kept of 3 | circuit, fidelity | spread over seeds | classical projection, fidelity | circuit runs for training | real numbers per state: projection |
|---|---|---|---|---|---|
| 1 | 0.883 | 0.0226 | 0.971 | 270,900 | 4 |
| 2 | 0.882 | 0.0032 | 0.981 | 270,900 | 8 |

The projection is the best one possible for the training states but needs the full state as numbers; the circuit keeps qubits and needs no such readout.
