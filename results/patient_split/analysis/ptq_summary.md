# PTQ study — protocol RQ1/RQ2/RQ4a (generated; do not edit)

## efficientnet_b0 (5 folds)

| Variant | Test AUC | Test ECE | Spec @deployed | Sens @deployed | ΔAUC | ΔECE | ΔSpec | Equivalent | RQ4a ECE (T-scaled) | RQ4a Spec (re-selected) |
|---|---|---|---|---|---|---|---|---|---|---|
| FP32 | 0.9719 ± 0.0019 | 0.0237 ± 0.0096 | 0.8658 ± 0.0495 | 0.9687 ± 0.0098 | — | — | — | — | — | — |
| PTQ-default | 0.4176 ± 0.1591 | 0.3298 ± 0.0142 | 0.0009 ± 0.0019 | 0.9938 ± 0.0138 | -0.5543 | +0.3061 | -0.8650 | no (collapsed) | 0.1307 ± 0.0326 | 0.0197 ± 0.0211 |
| PTQ-perchannel | 0.9386 ± 0.0253 | 0.1022 ± 0.0741 | 0.5795 ± 0.3339 | 0.9764 ± 0.0309 | -0.0334 | +0.0786 | -0.2863 | no | 0.1257 ± 0.0569 | 0.7333 ± 0.1076 |
| QAT | 0.9685 ± 0.0055 | 0.0329 ± 0.0097 | 0.8256 ± 0.1055 | 0.9687 ± 0.0166 | -0.0034 | +0.0092 | -0.0402 | yes | 0.0339 ± 0.0107 | 0.8179 ± 0.0508 |

Best INT8 variant by validation: **QAT**

## resnet18 (5 folds)

| Variant | Test AUC | Test ECE | Spec @deployed | Sens @deployed | ΔAUC | ΔECE | ΔSpec | Equivalent | RQ4a ECE (T-scaled) | RQ4a Spec (re-selected) |
|---|---|---|---|---|---|---|---|---|---|---|
| FP32 | 0.9648 ± 0.0131 | 0.0349 ± 0.0124 | 0.8479 ± 0.0083 | 0.9738 ± 0.0082 | — | — | — | — | — | — |
| PTQ-default | 0.9652 ± 0.0146 | 0.0445 ± 0.0354 | 0.8966 ± 0.0543 | 0.8944 ± 0.1181 | +0.0004 | +0.0096 | +0.0487 | yes | 0.0371 ± 0.0117 | 0.7769 ± 0.0719 |
| PTQ-perchannel | 0.9641 ± 0.0141 | 0.0324 ± 0.0187 | 0.8419 ± 0.0285 | 0.9738 ± 0.0078 | -0.0007 | -0.0025 | -0.0060 | yes | 0.0461 ± 0.0227 | 0.8496 ± 0.0115 |

Best INT8 variant by validation: **PTQ-perchannel**

## mobilenetv3_small (5 folds)

| Variant | Test AUC | Test ECE | Spec @deployed | Sens @deployed | ΔAUC | ΔECE | ΔSpec | Equivalent | RQ4a ECE (T-scaled) | RQ4a Spec (re-selected) |
|---|---|---|---|---|---|---|---|---|---|---|
| FP32 | 0.9720 ± 0.0080 | 0.0456 ± 0.0105 | 0.8453 ± 0.0212 | 0.9703 ± 0.0039 | — | — | — | — | — | — |
| PTQ-default | 0.5521 ± 0.1763 | 0.3487 ± 0.0168 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 | -0.4199 | +0.3031 | -0.8453 | no (collapsed) | 0.1177 ± 0.0069 | 0.0889 ± 0.0805 |
| PTQ-perchannel | 0.5764 ± 0.1241 | 0.3515 ± 0.0149 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 | -0.3956 | +0.3059 | -0.8453 | no (collapsed) | 0.1198 ± 0.0053 | 0.0932 ± 0.0996 |
| QAT | 0.7517 ± 0.0886 | 0.3521 ± 0.0102 | 0.0120 ± 0.0199 | 1.0000 ± 0.0000 | -0.2202 | +0.3066 | -0.8333 | no (collapsed) | 0.1621 ± 0.0290 | 0.3427 ± 0.1075 |

Best INT8 variant by validation: **None**

## RQ2 ranking — FP32

| Rank | Model | Variant | AUC | Spec | ECE | Size MB | RAM MB | Note |
|---|---|---|---|---|---|---|---|---|
| 1 | efficientnet_b0 | FP32 | 0.9719 | 0.8658 | 0.0237 | 17.058 | 1216.3 |  |
| 2 | resnet18 | FP32 | 0.9648 | 0.8479 | 0.0349 | 43.285 | 706.9 |  |
| 3 | mobilenetv3_small | FP32 | 0.9720 | 0.8453 | 0.0456 | 4.42 | 356.0 |  |

## RQ2 ranking — INT8

| Rank | Model | Variant | AUC | Spec | ECE | Size MB | RAM MB | Note |
|---|---|---|---|---|---|---|---|---|
| 1 | resnet18 | PTQ-perchannel | 0.9641 | 0.8419 | 0.0324 | 10.953 | 434.9 |  |
| 2 | efficientnet_b0 | QAT | 0.9685 | 0.8256 | 0.0329 | 4.976 | 654.0 |  |
| — | mobilenetv3_small | None | nan | nan | nan | None | None | no deployable INT8 variant |
