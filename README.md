# Architectural Scene Classification Using kNN

*Pixels to Worlds · Project 01*

## Objective

Implement a k-nearest neighbors (kNN) classifier from scratch using NumPy.

Investigate how image representation affects architectural scene classification using pixel-space similarity.

## Dataset

55 architectural renderings across three classes: interior, exterior and aerial.

See [Dataset Documentation](data/README.md) for class definitions, annotation rules and dataset splits.

## Image Representation

Convert each image into a normalized RGB feature vector.

| Property | Value |
|---|---|
| Initial resolution | 64 × 64 |
| Color channels | 3 |
| Pixel range | [0, 1] |
| Feature dimensions | 12,288 |

### Expected Tensor Shapes

| Variable | Shape | Description |
|---|---|---|
| X | (55, 12288) | Image feature vectors |
| y | (55,) | Ground-truth labels |
| X_train | (33, 12288) | Training features |
| X_val | (11, 12288) | Validation features |
| X_test | (11, 12288) | Test features |

Split dimensions are provisional.

## Method

1. Load images and ground-truth labels.
2. Resize, normalize and flatten images into feature vectors.
3. Compute L1 or L2 distances between feature vectors.
4. Select the k nearest training examples.
5. Predict the class by majority vote.
6. Compare predicted labels with ground-truth labels.

## Experiments

| Variable | Configurations |
|---|---|
| Image resolution | 16, 32, 64, 128 px |
| Distance metric | L1, L2 |
| Neighborhood size | k = 1, 3, 5, 7, 9 |
| Color representation | RGB, grayscale |
| Implementation | Two loops, one loop, vectorized |

## Evaluation

Measure classification accuracy, balanced accuracy and computation time.

Use the validation set to select parameters. Use the test set for final evaluation.

### Baselines

| Baseline | Metric | Value |
|---|---|---:|
| Uniform random guessing | Expected accuracy | 33.3% |
| Majority-class prediction | Full-dataset accuracy | 58.2% |
| Majority-class prediction | Balanced accuracy | 33.3% |

## Results

Pending implementation.

## Limitations

- Small sample size.
- Uneven class distribution.
- Correlation between related architectural views.
- Sensitivity of pixel-space distances to viewpoint, lighting and composition.