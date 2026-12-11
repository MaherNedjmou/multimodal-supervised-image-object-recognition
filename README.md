
# Multimodal-Supervised Image Object Recognition

A multi-label image object recognition project that uses natural-language captions as semantic supervision to train a visual recognition model.

The project explores how textual descriptions associated with images can be transformed into multi-label targets, allowing a deep learning model to recognize multiple object categories directly from images.

<p align="center">
  <img src="assets/late_fusion.png" width="40%" alt="Image and text pipelines aligned through shared object labels">
</p>

## Project Overview

Real-world images often contain multiple objects, making single-label classification insufficient to represent their visual content.

This project addresses multi-label image classification using the **Flickr8k dataset**, which provides five natural-language captions for each image.

Instead of manually annotating objects, the captions are processed using NLP techniques to extract object-related nouns. These extracted objects are then converted into multi-hot label vectors and used to supervise a ResNet-50-based image classification model.

The project uses two modalities during the training pipeline:

- **Text modality:** Captions provide semantic information and are used to construct object labels.
- **Visual modality:** Images are processed by a pretrained ResNet-50 backbone to learn visual representations.

The final model performs image-only inference, predicting multiple object categories from an input image without requiring captions.

## Project Resources

- **Kaggle Notebook:** [Multimodal-Supervised Image Object Recognition](https://www.kaggle.com/code/mahernedjmou/multimodal-supervised-image-object-recognition)
- **Dataset:** [Flickr8k Dataset](https://www.kaggle.com/datasets/adityajn105/flickr8k)

## Dataset

The project uses the Flickr8k dataset, containing approximately 8,000 images, each associated with five descriptive captions.

Each image is paired with its captions, which provide contextual information about the objects and scenes it contains.

### Label Construction

The text-processing pipeline follows these steps:

1. Group the five captions belonging to each image.
2. Apply NLP preprocessing using spaCy.
3. Extract nouns and their lemmas.
4. Build an object vocabulary using a minimum frequency threshold.
5. Convert the extracted objects into multi-hot encoded label vectors.

<p align="center">
  <img src="assets/text_pipeline.png" width="100%" alt="Caption processing and multi-hot label construction pipeline">
</p>

The resulting vocabulary contains **145 object classes**.

Each image is represented by a multi-label vector:

- `1` indicates that an object category is present in the extracted captions.
- `0` indicates that the category is not present in the extracted captions.

## Methodology

### 1. Text Processing Pipeline

The text pipeline transforms image captions into semantic supervision:

- Caption aggregation per image.
- Tokenization and noun extraction using spaCy.
- Lemmatization to reduce duplicate word forms.
- Frequency-based vocabulary construction.
- Multi-label target generation.

### 2. Image Processing Pipeline

Images are preprocessed before being passed to the visual model:

- Resize images to `224 × 224` pixels.
- Normalize using ImageNet mean and standard deviation.
- Convert images into tensors.

### 3. Model Architecture

The visual recognition model uses a pretrained **ResNet-50** backbone with a custom classification head.

<p align="center">
  <img src="assets/image_pipeline.png" width="50%" alt="Image preprocessing and ResNet-50 classification pipeline">
</p>

**Transfer Learning**

- Pretrained ResNet-50 weights.
- Earlier backbone layers are frozen.
- The final ResNet block (`layer4`) is fine-tuned.

**Custom Classification Head**

| Layer | Configuration |
|---|---|
| Linear | 2048 → 1024 |
| Activation | ReLU |
| Regularization | Dropout (0.4) |
| Output | Linear (1024 → 145) |

The model produces one logit for each object category. A sigmoid activation converts these logits into independent class probabilities.

### 4. Training Configuration

| Parameter | Configuration |
|---|---|
| Loss Function | `BCEWithLogitsLoss` |
| Class Imbalance Handling | Positive class weighting |
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Maximum Epochs | 10 |
| Early Stopping | Enabled |
| Batch Input Size | 224 × 224 images |
| Number of Classes | 145 |

**Dataset Split**

- 70% Training
- 15% Validation
- 15% Testing

### 5. Threshold Optimization

For multi-label classification, the default probability threshold of `0.5` may not provide the best results, particularly when the classes are imbalanced.

Therefore, the project searches for an optimal classification threshold using the validation set.

The selected threshold maximizes the sample-averaged F1-score and is then kept fixed during final test evaluation.

## Results

The final model was evaluated on the held-out test set.

| Metric | Result |
|---|---:|
| Test F1-score (samples average) | **0.4614** |
| Classification Threshold | **0.20** |
| Number of Object Classes | **145** |

The threshold was selected using validation data, without using the test set for threshold optimization.

## Inference

After training, the model can be used to recognize objects in previously unseen images.

The inference process is entirely image-based:

1. Load and preprocess the input image.
2. Extract visual features using ResNet-50.
3. Generate class logits.
4. Apply sigmoid to obtain class probabilities.
5. Apply the optimized classification threshold.
6. Return the predicted object categories.

### Prediction Examples

The following examples demonstrate the model's predictions on images outside the training pipeline.

<p align="center">
  <img src="assets/inference_examples.png" width="100%" alt="Object recognition predictions on unseen images">
</p>

## Understanding the Multimodal Approach

Although the project uses both textual and visual information, the two modalities are not combined through joint feature-level fusion in the final model.

Instead:

- Captions are processed to construct semantic multi-label supervision.
- Images are used to train the ResNet-50 visual classifier.
- Both modalities are aligned through a shared object vocabulary.
- During inference, only the image is required.

This makes the approach a **multimodal-supervised learning strategy**, where textual information guides visual learning without being required at prediction time.

## Author

**Maher Nedjem Eddine Saad Azzem**

[GitHub](https://github.com/mahernedjmou) · [Kaggle](https://www.kaggle.com/mahernedjmou)
