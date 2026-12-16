# SASAF: Maize Leaf Disease Classifier

A transfer-learning image classifier (MobileNetV2, TensorFlow/Keras) that identifies four maize leaf conditions from a photo:

| Class | Description |
|---|---|
| `Blight` | Northern corn leaf blight |
| `Common_Rust` | Common rust |
| `Gray_Leaf_Spot` | Gray leaf spot |
| `Healthy` | No visible disease |

The notebook trains a baseline and a class-weighted model, compares them, analyses the Blight vs Gray Leaf Spot confusions, and exports the class-weighted model.

## Dataset

[Corn or Maize Leaf Disease Dataset](https://www.kaggle.com/datasets/smaranjitghose/corn-or-maize-leaf-disease-dataset) by Smaranjit Ghose (Kaggle). It is not included in this repository.

## Run on Kaggle (recommended)

1. Sign in at [kaggle.com](https://www.kaggle.com) and click **Create → New Notebook**.
2. Click **File → Import Notebook** and upload `SASAF_maize_disease_classifier.ipynb` from this repo.
3. In the right-hand sidebar, click **Add Input**, search for **Corn or Maize Leaf Disease Dataset** (author `smaranjitghose`) and add it.
4. In **Session options**, turn **Internet** on. It is needed once to download the pretrained ImageNet weights for MobileNetV2.
5. Optional: set **Accelerator** to a GPU for faster training. CPU also works.
6. Click **Run All**.
7. When it finishes, download the results from the **Output** tab (`/kaggle/working`):
   - `sasaf_maize_disease_model.keras`
   - `class_names.txt`
   - `SASAF_maize_model.zip` (both of the above)

If your dataset path differs from the default, edit `DATASET_PATH` in the first code cell. It must point to the folder that contains one sub-folder per class. In the Kaggle sidebar, use **Copy file path** on that folder.

## Run locally

```bash
git clone https://github.com/mudirizabradshaw-glitch/SASAF.git
cd SASAF
pip install -r requirements.txt
```

Download the dataset from Kaggle, then set `DATASET_PATH` in the first code cell of the notebook to the unzipped class folder. Outputs are written to the current directory when not running on Kaggle. Then run:

```bash
jupyter notebook SASAF_maize_disease_classifier.ipynb
```

## Using the trained model

The exported model includes its own preprocessing, so it takes **raw 0-255 RGB images at 224x224**. Do not normalise them yourself.

```python
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("sasaf_maize_disease_model.keras")
class_names = [line.strip() for line in open("class_names.txt") if line.strip()]

image = tf.keras.utils.load_img("leaf.jpg", target_size=(224, 224))
batch = tf.expand_dims(tf.keras.utils.img_to_array(image), axis=0)

probs = model.predict(batch, verbose=0)[0]
best = int(np.argmax(probs))
print(f"{class_names[best]} ({probs[best]:.1%})")
```

## Model details

- Backbone: MobileNetV2 (ImageNet weights, frozen)
- Head: global average pooling, dropout (0.2), softmax dense layer
- Augmentation: random horizontal flip, random rotation (0.1)
- Training: Adam (lr 1e-3), 5 epochs, batch size 32, balanced class weights
- Split: 80% train / 20% validation, seed 42

## Limitations

- Scores are measured on the validation split, which is also used to monitor training. There is no separate held-out test set, so treat them as optimistic.
- The dataset is largely clean leaf images. Accuracy on field photos with different lighting, backgrounds or multiple leaves is untested.
- Blight and Gray Leaf Spot are the most commonly confused pair. See the error-analysis section of the notebook.
- This is a decision-support tool, not a replacement for an agronomist's diagnosis.

## Repository contents

| File | Purpose |
|---|---|
| `SASAF_maize_disease_classifier.ipynb` | Training, evaluation, export and inference |
| `requirements.txt` | Python dependencies for local runs |
| `README.md` | This file |
| `LICENSE` | MIT License for the code |

## License

The code in this repository is released under the [MIT License](LICENSE).

The MIT License covers the code only. The training images belong to the [Corn or Maize Leaf Disease Dataset](https://www.kaggle.com/datasets/smaranjitghose/corn-or-maize-leaf-disease-dataset) and are subject to that dataset's own terms, which are listed on its Kaggle page. A model trained on that data may be subject to those terms too, so check them before using or redistributing the trained model, especially for commercial use.
