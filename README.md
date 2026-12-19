# Rice Leaf Disease Detection

Image classification of three major rice leaf diseases (**Bacterial leaf blight**, **Brown spot** and **Leaf smut**) using classical machine learning, CNNs trained from scratch and transfer learning (MobileNetV2, EfficientNetB0).

Capstone project **PRCP-1001** of the DataMites Certified Data Scientist program.

**Best model:** MobileNetV2 with augmentation and two-phase fine-tuning: **93.2% (±6.5) accuracy in 5-fold cross-validation**, 21.8 MB, about 56 ms per image on a laptop CPU.

---

## Project tasks

| Task | Where in the notebook |
|---|---|
| Task 1: complete data analysis report | Steps 4 to 9 (class balance, image properties, colour analysis, data quality, duplicates) |
| Task 2: model to classify the three diseases | Steps 13 to 17 (baselines, CNN from scratch, MobileNetV2, EfficientNetB0) |
| Task 3: data augmentation analysis | Step 15 (four controlled experiments) |
| Model comparison report | Step 18 (all models, production metrics, recommendation) |
| Report on challenges faced | Final section (10 challenges with technique and reason) |

Everything is in one notebook: [`Rice_Leaf_Disease_Detection(1).ipynb`](Rice_Leaf_Disease_Detection(1).ipynb).

## Dataset

- Rice leaf images in three classes, supplied by DataMites as part of the capstone brief. **The dataset is not included in this repository.**
- The problem statement mentions 120 images (40 per class); the supplied data contains **119** (Leaf smut has 39). One near-duplicate pair was removed, leaving **118 images** (Bacterial leaf blight 40, Brown spot 40, Leaf smut 38).
- Image sizes range from about 250 px to 3081 px wide, with aspect ratios up to 5.3:1.

## Approach

1. **Data analysis:** class balance, image sizes, colour and brightness statistics, corrupt-file and duplicate checks (exact MD5 and perceptual hashes, with visual inspection).
2. **Preprocessing:** stratified 70/15/15 split on class *and* image group (large vs small images), fixed seed, resize to **128 x 384** (keeps the strip shape of the leaf; a square resize distorted lesions).
3. **Baselines:** Logistic Regression, Random Forest and SVM on colour-histogram features.
4. **CNN from scratch** with four augmentation setups (none, geometric, colour, geometric + colour).
5. **Transfer learning:** MobileNetV2 and EfficientNetB0 (ImageNet weights, head training, then fine-tuning of the top 30 layers with frozen BatchNorm).
6. **Evaluation:** 5-fold stratified cross-validation, paired comparison with a McNemar test, error analysis, Grad-CAM.

## Results

| Model | 5-fold CV accuracy | Test accuracy (18 images) |
|---|---|---|
| Logistic Regression | 77.9% | 83.3% |
| Random Forest | 88.1% | 77.8% |
| SVM (RBF) | 80.4% | 88.9% |
| CNN from scratch (4 augmentation setups) | not run | 72.2% to 77.8% |
| **MobileNetV2 + augmentation** | **93.2% (±6.5)** | **100% (18/18)** |
| EfficientNetB0 + augmentation | not run | 94.4% (17/18) |

**How to read these numbers**

- The test split has only 18 images, so one image is worth 5.6 percentage points. **Cross-validation is the more reliable figure.**
- MobileNetV2 beat the best baseline in cross-validation (93.2% vs 88.1%), but a paired McNemar test gives p = 0.18, so the advantage is **likely but not statistically proven** with 118 images.
- Data augmentation made training more stable but did not improve test accuracy for the small CNN. The big gain came from transfer learning.

## Key findings

- **Possible shortcut:** all Bacterial leaf blight images are 3081 px wide with one plain background, while small images appear only in the other two classes. The split was stratified on image group, accuracy was checked on large and small images separately, and Grad-CAM showed the model mostly attends to the leaf and lesions. The shortcut risk cannot be fully excluded.
- **Hardest cases:** Brown spot vs Leaf smut, and large images with tiny or faint lesions that shrink after resizing. Higher input resolution or tiling is the main improvement to try.
- **Debugging example:** the first CNN trained to 95% accuracy but predicted a single class at evaluation time, caused by unconverged BatchNorm statistics on a tiny dataset. Fixed with a lower BatchNorm momentum and smaller batches.

## Limitations

- Small dataset (118 images) from probably few plants and photo sessions; accuracy on new fields, cameras and lighting is untested.
- Tiny test split; EfficientNetB0 and the scratch CNNs were not cross-validated (CPU-only training).
- This is an academic capstone, not a validated diagnostic tool.

## Repository structure

```
.
├── Rice_Leaf_Disease_Detection.ipynb   # full analysis, models, reports
├── rice_mobilenetv2.keras              # trained best model (21.8 MB)
├── class_names.json                    # class order used by the model
├── split.csv                           # fixed train/validation/test split
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run

1. Clone the repository and install the requirements (Python 3.10 or newer; developed with Python 3.13 and TensorFlow 2.22 on CPU):
   ```bash
   pip install -r requirements.txt
   ```
2. Get the dataset from DataMites and put the three class zip files (Bacterial leaf blight, Brown spot, Leaf smut) in the same folder as the notebook. The notebook extracts them into `rice_data/`.
3. Open `Rice_Leaf_Disease_Detection.ipynb` in Jupyter. Running all cells takes about 1.5 hours on a CPU, mostly because of the 5-fold cross-validation of MobileNetV2.

### Using the trained model

```python
import json
import numpy as np
import tensorflow as tf
from PIL import Image

model = tf.keras.models.load_model("rice_mobilenetv2.keras")
class_names = json.load(open("class_names.json"))

img = Image.open("leaf.jpg").convert("RGB").resize((384, 128))   # width 384, height 128
probs = model.predict(np.asarray(img)[None], verbose=0)[0]
print(class_names[int(probs.argmax())], round(float(probs.max()), 2))
```

Predictions with low confidence should be reviewed by an expert.

## Tech stack

Python, NumPy, Pandas, scikit-learn, TensorFlow / Keras, Matplotlib, Seaborn, SciPy, Pillow, Jupyter.

## Author

**Kajjam Gyanadeepthika**
B.Tech in Artificial Intelligence and Machine Learning | Data Science with Generative AI (DataMites)

[LinkedIn](https://www.linkedin.com/in/kajjam-gyanadeepthika)

## Acknowledgements

Project brief and dataset provided by DataMites (capstone PRCP-1001).

## License

The code is released under the [MIT License](LICENSE). The dataset belongs to its original provider and is not covered by this license.
