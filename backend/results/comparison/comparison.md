| Model | Params (M) | Acc | Precision | Recall | F1 (95% CI) | AUC (95% CI) | Sens. | Spec. | ECE | ms/img |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN (scratch) | 3.4 | 0.896 | 0.888 | 0.890 | 0.886 (0.860-0.911) | 0.968 (0.957-0.979) | 0.992 | 0.842 | 0.057 | 2.8 |
| DenseNet-121 | 7.0 | 0.889 | 0.880 | 0.879 | 0.878 (0.849-0.904) | 0.960 (0.945-0.974) | 0.990 | 0.872 | 0.024 | 16.2 |
| EfficientNet-B0 | 4.0 | 0.869 | 0.859 | 0.864 | 0.859 (0.832-0.887) | 0.966 (0.955-0.976) | 0.979 | 0.850 | 0.051 | 8.6 |
| ResNet-50 | 23.5 | 0.869 | 0.863 | 0.867 | 0.858 (0.831-0.887) | 0.953 (0.938-0.967) | 0.992 | 0.791 | 0.035 | 9.1 |

Precision / recall / F1 / AUC are macro-averaged over the 3 classes. Sens./Spec. are for pneumonia (any) vs normal. CIs from 1000 bootstrap resamples of the test set.

Per-class F1:

| Model | Normal | Bacterial Pneumonia | Viral Pneumonia |
|---|---:|---:|---:|
| Custom CNN (scratch) | 0.908 | 0.934 | 0.817 |
| DenseNet-121 | 0.923 | 0.918 | 0.792 |
| EfficientNet-B0 | 0.902 | 0.901 | 0.773 |
| ResNet-50 | 0.877 | 0.927 | 0.771 |

McNemar test vs. best model (Custom CNN (scratch)):

| Other model | best right / other wrong | best wrong / other right | p-value |
|---|---:|---:|---:|
| ResNet-50 | 31 | 14 | 0.0171 |
| EfficientNet-B0 | 37 | 20 | 0.0341 |
| DenseNet-121 | 25 | 21 | 0.6583 |
