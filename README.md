
# Multimodal-Supervised Image Object Recognition

A multi-label image object recognition project leveraging textual descriptions (captions) and visual features to train an image classification model using the Flickr8k dataset.

The project explores how natural-language captions can provide semantic supervision for recognizing multiple objects in images.

## Project Overview

Images often contain multiple objects, making single-label classification insufficient for representing their visual content.

This project uses captions associated with images to extract object-related information and construct multi-label targets. These targets are then used to train a ResNet-50-based image recognition model.

The approach combines two modalities during the training pipeline:

- **Text:** Natural-language captions provide semantic supervision through object noun extraction.
- **Images:** Visual features are learned using a pretrained ResNet-50 backbone.

The resulting model predicts multiple object categories directly from an input image.

## Project Resources

- **Original Kaggle Notebook:** [Multimodal-Supervised Image Object Recognition](https://www.kaggle.com/code/mahernedjmou/multimodal-supervised-image-object-recognition)
- **Dataset:** [Flickr8k Dataset](https://www.kaggle.com/datasets/adityajn105/flickr8k)

## Dataset

The project uses the Flickr8k dataset, which contains images paired with five natural-language captions per image.

Captions are grouped by image and processed using spaCy to extract noun lemmas.

These nouns are used to construct multi-hot label vectors representing the objects associated with each image.

### Label Construction

1. Group the five captions belonging to each image.
2. Process captions using spaCy.
3. Extract and lemmatize nouns.
4. Select object categories based on a minimum frequency threshold.
5. Convert the extracted objects into multi-hot encoded labels.

The resulting vocabulary contains **145 object classes**.

Each image is represented by a multi-label vector where:
- `1` indicates the presence of an object label.
- `0` indicates its absence.

## Methodology

### 1. Text Processing

- Caption aggregation per image.
- Tokenization and noun extraction using spaCy.
- Lemmatization to reduce duplicate word forms.
- Multi-label target construction.

### 2. Image Preprocessing

- Resize images to 224 × 224 pixels.
- Normalize using ImageNet mean and standard deviation.
- Convert images into tensors.

### 3. Model Architecture

The visual recognition model uses a pretrained ResNet-50 backbone with a custom classification head.

**Transfer Learning:**
- Pretrained ResNet-50 weights.
- Frozen earlier backbone layers.
- Final ResNet block (`layer4`) fine-tuned.

**Classification Head:**

- Linear: 2048 → 1024
- ReLU activation
- Dropout: 0.4
- Linear: 1024 → 145

### 4. Training Configuration

- Loss Function: Binary Cross-Entropy with Logits (`BCEWithLogitsLoss`)
- Class Imbalance Handling: Positive class weighting
- Optimizer: Adam
- Learning Rate: 0.0001
- Maximum Epochs: 10
- Early Stopping: Enabled
- Dataset Split:
  - 70% Training
  - 15% Validation
  - 15% Testing

### 5. Threshold Optimization

Instead of using the default classification threshold of 0.5, the project searches for an optimal threshold using validation data.

The threshold is selected to maximize the sample-averaged F1-score.

## Results

The final model was evaluated on the held-out test set.

| Metric | Result |
|---|---:|
| Test F1-score (samples average) | 0.4614 |
| Classification threshold | 0.20 |
| Number of object classes | 145 |

The classification threshold was selected using validation data and kept fixed during final test evaluation.

## Inference

The trained model performs image-only inference.

Given a new image:

1. Load and preprocess the image.
2. Extract visual features using ResNet-50.
3. Generate class logits.
4. Apply sigmoid to obtain probabilities.
5. Apply the optimized classification threshold.
6. Return the detected object categories.

## Important Note on the Multimodal Approach

Text and image modalities contribute to different stages of this project.

Captions are used to construct semantic multi-label supervision, while the final ResNet-50 model learns to predict those labels from images.

The experimental text-encoding components in the notebook are not integrated into the final prediction model. Therefore, the approach is multimodal-supervised rather than a jointly trained image-text feature-fusion architecture.

## Limitations

- Caption-derived labels are weak supervision and may not perfectly represent all objects visually present in an image.
- Objects not mentioned in captions may be missing from the generated labels.
- The minimum frequency threshold excludes rare object categories.
- The model's performance depends on the quality of the extracted labels and the selected classification threshold.
- The final inference model relies on visual information only.

## Future Improvements

- Explore actual image-text feature fusion architectures.
- Experiment with alternative pretrained vision backbones.
- Improve caption-based object extraction and label quality.
- Investigate more advanced multi-label classification strategies.
- Improve performance on rare object categories.

## Technologies

- Python
- PyTorch
- Torchvision
- ResNet-50
- spaCy
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Flickr8k

## Author

**Maher Nedjem Eddine Saad Azzem**

[GitHub](https://github.com/mahernedjmou) · [Kaggle](https://www.kaggle.com/mahernedjmou)