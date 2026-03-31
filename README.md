# 👁️ Computer Vision — AIML Module Project

> A three-part Computer Vision project for the entertainment industry: **Face Segmentation** using a MobileNet + U-Net hybrid with a custom Dice Loss, **Face Detection & Metadata Extraction** using Haar Cascades, and **Face Recognition** on the Pinterest PINS dataset using VGGFace embeddings + PCA + SVM.

---

## 📁 Project Structure

```
face-recognition-vggface-pca-svm/
│
├── computer_vision_jesmine.ipynb       # Main Jupyter Notebook
├── computer_vision_jesmine.html        # HTML export of the notebook
│
├── images.npy                          # Labelled face images + masks  (Part A)
│
├── training_images.zip                 # Profile face images for detection (Part B)
│   └── training_images/                # Extracted folder of face JPGs
│
├── PINS.zip                            # Pinterest face dataset — 10,770 images, 100 people (Part C)
│   └── PINS/                           # Extracted: one subfolder per person
│
├── vgg_face_weights.h5                 # Pre-trained VGGFace weights (Part C)
├── haarcascade_frontalface_default.xml # OpenCV Haar Cascade (Part B)
│
├── training_images.csv                 # Output: face metadata CSV (Part B output)
├── pins_data.csv                       # Output: VGGFace embedding vectors (Part C intermediate)
│
└── README.md
```

---

## 🗂️ Project Overview

| Part | Domain | Task | Technique | Marks |
|------|--------|------|-----------|-------|
| Part A | Entertainment | Face Segmentation / Mask Detection | MobileNet + U-Net + Dice Loss | 20 |
| Part B | Entertainment | Face Detection + Metadata Extraction | OpenCV Haar Cascade | 10 |
| Part C | Face Recognition | Face Identification (100 people) | VGGFace + PCA + SVM | 30 |
| **Total** | | | | **60** |

---

## 🎬 Part A — Face Segmentation with MobileNet + U-Net (20 Marks)

**Domain:** Entertainment  
**Context:** Movie streaming app Company X wants to automate cast information display — when a user pauses on a scene, the app shows details of the actor. The CV team needs to detect and segment faces from movie screenshots. Labels (face masks) are pre-annotated.  
**Objective:** Build a face mask segmentation model using transfer learning (MobileNet encoder) with U-Net-style upsampling decoder.

---

### Dataset: `images.npy`

- **Format:** NumPy array — each element is `[image_array, mask_coordinates]`
- **Image size:** Unified to **224 × 224 × 3** (RGB, MobileNet input)
- **Mask:** Binary mask array of shape **(N, 224, 224)** — pixels within face area set to `1`
- **Split:** Train = first 400 samples, Test = remaining 9 samples (`[400:9]`)

---

### Model Architecture

```
Input (224×224×3)
  ↓
MobileNet Encoder (pre-trained ImageNet weights)
  ├── Skip connection: conv_pw_1_relu  (block0)
  ├── Skip connection: conv_pw_3_relu  (block1)
  ├── Skip connection: conv_pw_5_relu  (block2)
  └── Skip connection: conv_pw_11_relu (block3)
  ↓
Bottleneck: conv_pw_13_relu
  ↓
UpSampling2D + Conv2D + Concatenate (skip connections) × 4   [U-Net decoder]
  ↓
Conv2D(1, sigmoid)   → Binary mask output (224×224×1)
```

### Custom Loss & Metric

```python
# Dice Coefficient (overlap metric)
def dice_coefficient(y_true, y_pred):
    numerator = 2 * tf.reduce_sum(y_true * y_pred)
    denominator = tf.reduce_sum(y_true + y_pred)
    return numerator / denominator

# Combined Loss = Binary Crossentropy − log(Dice Coefficient)
def loss(y_true, y_pred):
    return binary_crossentropy(y_true, y_pred) - log(dice_coefficient + epsilon)
```

### Training Configuration
- **Optimiser:** Adam
- **Loss:** Custom (Binary Crossentropy + Dice)
- **Metric:** Dice Coefficient
- **Epochs:** 5 | **Batch size:** 1 | **Validation split:** 10%
- **Callbacks:** `ModelCheckpoint` (save best), `EarlyStopping` (patience=5), `ReduceLROnPlateau`

### Steps & Tasks
1. Load `images.npy` → split into `X` (images) and `Y` (mask coordinates)
2. Unify all images to `(224, 224, 3)`; set masked pixels to `1`
3. Train/test split: `[0:400]` train, `[400:]` test
4. Display a random training image alongside its ground-truth mask
5. Build MobileNet + U-Net model; design Dice Coefficient and custom loss
6. Train with callbacks; evaluate performance
7. Predict mask on test image (index 3) and visualise predicted mask overlaid on original image

---

## 📷 Part B — Face Detection & Metadata Extraction (10 Marks)

**Domain:** Entertainment  
**Context:** Same movie app use case — the CV team needs to build an image dataset with face bounding box metadata for downstream classifier training.  
**Objective:** Detect faces in all profile images using OpenCV Haar Cascade and export bounding box metadata to CSV.

---

### Dataset: `training_images/` (from zip)

- **Format:** Folder of JPEG face images
- **Content:** Profile photos — mostly 1 face per image

### Output DataFrame: `training_images.csv`

| Column | Description |
|--------|-------------|
| `Image Name` | Filename of the image |
| `Total_Faces` | Number of faces detected |
| `x` | Bounding box x-coordinate |
| `y` | Bounding box y-coordinate |
| `w` | Bounding box width |
| `h` | Bounding box height |

> **Sample output:**
> ```
> x     y    w    h   Total_Faces   Image_Name
> 94   144  390  390      1         real_00251.jpg
> 65    87  459  459      1         real_00537.jpg
> ```

> ⚠️ **Finding from data:** One image in the dataset has **2 faces detected** — all others have exactly 1.

### Steps & Tasks
1. Read/import all images from `training_images/` folder
2. Iterate through all images using OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`) to detect faces
3. Extract bounding box metadata (`x`, `y`, `w`, `h`, `Total_Faces`, `Image_Name`) into a DataFrame
4. Save DataFrame to `training_images.csv`

---

## 🧑 Part C — Face Recognition with VGGFace + PCA + SVM (30 Marks)

**Domain:** Face Recognition  
**Context:** Company X wants to build a face identification system to recognise specific individuals from images.  
**Objective:** Generate VGGFace embedding vectors for all images, reduce dimensionality with PCA, and train an SVM to identify which of 100 people appears in a given photo.

---

### Dataset: PINS — Pinterest Aligned Face Dataset

- **Source:** `PINS.zip` → extracted to `PINS/` folder (one subfolder per person)
- **Total images:** 10,770 images
- **People:** 100 individuals
- **Image size:** Standardised to **224 × 224 × 3** for VGGFace
- **Alignment:** Pre-aligned using `dlib` library

### Pipeline

```
PINS images (10,770)
  ↓
IdentityMetadata class → load_metadata() loop
  ↓ (file path, person name, image name per record)
VGGFace Embedding (vgg_face_weights.h5)
  ↓ (2622-dim vector per image → embeddings matrix: 10770 × 2622)
Save to pins_data.csv
  ↓
Distance Metric: Euclidean distance(emb1, emb2) = Σ(emb1 − emb2)²
  ↓ (low distance = same person, high distance = different person)
Train/Test split: every 9th image → test (idx % 9 == 0)
  ↓
StandardScaler → PCA(n_components=400) → select 125 components (≥90% variance)
  ↓
SVM(kernel='rbf', C=1, gamma=0.001, class_weight='balanced')
  ↓
Predict: Benedict Cumberbatch9.jpg, Dwayne Johnson4.jpg
```

### Key Parameters

| Step | Detail |
|------|--------|
| VGGFace embedding size | **2,622 dimensions** per image |
| PCA initial components | 400 |
| PCA final components | **125** (explains ≥90% variance) |
| SVM kernel | RBF |
| SVM `C` | 1 |
| SVM `gamma` | 0.001 |
| `class_weight` | `'balanced'` (handles per-person imbalance) |
| Test split | Every 9th image (`idx % 9 == 0`) |
| Test images | `Benedict Cumberbatch9.jpg`, `Dwayne Johnson4.jpg` |

### Steps & Tasks
1. Unzip and load `PINS.zip`
2. `IdentityMetadata` class + `load_metadata()` — build metadata for all 10,770 images
3. Iterate all images → generate **2,622-dim VGGFace embedding** per image
4. Build Euclidean distance metric → `show_pair()` to visualise same vs. different person distances
5. Standardise features → PCA(400) → select 125 components (≥90% variance)
6. Train `SVC(rbf)` on PCA-reduced embeddings
7. Display test images (`Benedict Cumberbatch9.jpg`, `Dwayne Johnson4.jpg`)
8. Generate embeddings for test images → PCA transform → predict identity

---

## 🛠️ Tech Stack

```
numpy              # Array operations, image loading (.npy)
pandas             # Metadata DataFrames, CSV export
matplotlib         # Image display, mask overlay, PCA plots
opencv-python      # Haar Cascade face detection, image reading
scikit-learn       # PCA, StandardScaler, SVM (SVC), LabelEncoder, accuracy_score
tensorflow / keras # MobileNet, Sequential, Conv2D, UpSampling2D, VGGFace model
gensim             # (imported, Part A environment)
Pillow             # Image loading for test images (Part C)
```

---

## ⚙️ Setup & Usage

```bash
# Clone the repository
git clone https://github.com/<your-username>/computer-vision-aiml-project.git
cd computer-vision-aiml-project

# Install dependencies
pip install numpy pandas matplotlib opencv-python scikit-learn tensorflow pillow jupyter

# Launch the notebook
jupyter notebook computer_vision_jesmine.ipynb
```

> **Google Colab users:** Update the `path` / `%cd` cells to point to your Google Drive folder. The notebook uses `drive.mount('/content/drive')`.

---

## 📈 Key Findings (Summary)

**Part A — Face Segmentation:**
- MobileNet (ImageNet pre-trained, non-trainable) acts as encoder; U-Net-style UpSampling + skip connections reconstruct the segmentation mask
- Custom loss combining Binary Crossentropy and Dice Coefficient outperforms standard BCE alone for pixel-level mask prediction
- `EarlyStopping` + `ReduceLROnPlateau` prevent overfitting on the small 400-sample training set

**Part B — Face Detection:**
- Haar Cascade efficiently detects faces across the training image set; nearly all images contain exactly 1 face
- One image in the dataset was found to contain **2 detected faces** — surfaced through `Total_Faces` value counts
- Output CSV provides structured bounding box metadata ready for downstream classifier training

**Part C — Face Recognition:**
- VGGFace generates **2,622-dimensional** embeddings that capture rich facial identity features
- Euclidean distance between same-person embeddings is consistently lower than between different-person pairs (visualised via `show_pair()`)
- PCA reduces 2,622 dimensions to **125 components** while retaining ≥90% variance — significantly reducing SVM training complexity
- SVM (RBF kernel) trained on PCA-reduced embeddings successfully identifies both test images (`Benedict Cumberbatch` and `Dwayne Johnson`)

---

## 📋 Submission Checklist

- [x] `.ipynb` notebook with all code, outputs, and markdown explanations
- [x] `.html` export of the notebook
- [x] All code cells have visible outputs
- [x] Insights documented after every analysis step
- [x] `training_images.csv` generated (Part B output)
- [x] No plagiarism

---

## 📄 License

This project was completed as part of the **Great Learning AIML Programme** coursework.  
Educational use only.

---

*Made with 👁️ and Python*
