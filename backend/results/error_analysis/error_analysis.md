# Error analysis: simple_cnn (test set)

65 of 624 images misclassified (10.4% error rate).

## 1. Which classes get confused

| True | Predicted as | Count | % of true class | % of all errors |
|---|---|---:|---:|---:|
| Normal | Viral Pneumonia | 32 | 13.7% | 49.2% |
| Viral Pneumonia | Bacterial Pneumonia | 21 | 14.2% | 32.3% |
| Normal | Bacterial Pneumonia | 5 | 2.1% | 7.7% |
| Bacterial Pneumonia | Viral Pneumonia | 4 | 1.7% | 6.2% |
| Bacterial Pneumonia | Normal | 3 | 1.2% | 4.6% |

- Bacterial <-> viral confusions: **25** (38% of errors). Subtype confusion is not the main failure mode here; look at the pneumonia/normal errors first.
- Errors that change the pneumonia/normal decision: **40** (missed pneumonia: 3, false alarms: 37). Missed pneumonia is the clinically costly kind.

## 2. How confident are the mistakes

- Median confidence: correct **0.89**, wrong **0.67**.
- High-confidence errors (>= 90%): **6**. These are the dangerous ones: a user would trust them.
- Borderline errors (top-2 margin < 0.15): **8**. These could be caught by flagging low-margin predictions for review.
- If predictions below 60% confidence were referred to a human: coverage 92%, accuracy on the rest 91.8% (vs 89.6% overall).
- If predictions below 70% confidence were referred to a human: coverage 81%, accuracy on the rest 94.2% (vs 89.6% overall).
- If predictions below 80% confidence were referred to a human: coverage 70%, accuracy on the rest 95.9% (vs 89.6% overall).

![confidence](confidence_hist.png) ![reliability](reliability.png)

## 3. Do errors correlate with image properties

| Property | Correct (median) | Wrong (median) | Mann-Whitney p |
|---|---:|---:|---:|
| brightness | 0.475 | 0.477 | 0.245 |
| contrast | 0.223 | 0.228 | 0.404 |
| dark_frac | 0.099 | 0.110 | 0.596 |
| width | 415.000 | 439.000 | 0.038 |
| height | 288.000 | 288.000 | 0.496 |
| aspect | 1.441 | 1.524 | 0.038 |

- Significant differences (p < 0.05): **width, aspect**. Check the galleries for over/under-exposed or low-resolution films; consider histogram equalisation (CLAHE) or more brightness/contrast augmentation.

![image stats](image_stats.png)

## 4. Are errors concentrated in a few patients

- Errors span **58** patients; **2** patients account for 9 errors (more than one wrong image each).

- Most affected: person1 (7), person8 (2)

## 5. Where does the model look (Grad-CAM)

`cam_focus` = share of Grad-CAM mass inside the central 76% of the image. Low values mean attention on borders, text markers or devices, a known shortcut in chest X-ray models.

- Mean focus: correct **0.786** (sample of 150), wrong **0.779** (p = 0.418).
- Errors with focus < 0.7 (likely looking outside the lungs): **7**.

## 6. Galleries

Each row: original | Grad-CAM for the predicted class | Grad-CAM for the true class. Highest-confidence errors first.

### Normal -> Viral Pneumonia

![gallery_normal_as_viral.jpg](gallery_normal_as_viral.jpg)

### Viral Pneumonia -> Bacterial Pneumonia

![gallery_viral_as_bacterial.jpg](gallery_viral_as_bacterial.jpg)

### Normal -> Bacterial Pneumonia

![gallery_normal_as_bacterial.jpg](gallery_normal_as_bacterial.jpg)

### Bacterial Pneumonia -> Viral Pneumonia

![gallery_bacterial_as_viral.jpg](gallery_bacterial_as_viral.jpg)

### Bacterial Pneumonia -> Normal

![gallery_bacterial_as_normal.jpg](gallery_bacterial_as_normal.jpg)

## Suggested next steps

- 6 high-confidence errors: review them with a clinician for label noise (Kermany labels are known to contain some), and consider temperature scaling for calibration.
- Some errors attend outside the lungs: try lung-field cropping/segmentation or masking text markers.
- Errors differ in width, aspect: add CLAHE preprocessing or stronger exposure augmentation.
- Use a confidence threshold (section 2) to route uncertain cases to human review.
