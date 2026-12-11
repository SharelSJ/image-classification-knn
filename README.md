# Architectural Scene Classification Using kNN

*Pixels to Worlds · 01*

**How does image representation affect architectural scene classification?**

A vectorized k-nearest neighbors (kNN) classifier implemented from scratch in NumPy, using 60 of my own architectural renderings.

## Dataset

| Class | Images |
|---|---:|
| Interior | 14 |
| Exterior | 32 |
| Aerial | 14 |
| **Total** | **60** |

![Dataset](results/figures/01_dataset.webp)

## Method

Images are resized, normalized and flattened into feature vectors. 

kNN classifies each query by comparing it against stored training observations.

```mermaid
flowchart LR
    A(Query) --> C(Distances)
    B(Training data) --> C
    C --> D(Rank)
    D --> E(Vote)

    classDef default fill:#EAF0F5,stroke:#8199AE,stroke-width:1.5px,color:#202020
    classDef data fill:#F1F2F5,stroke:#929BAA,color:#202020
    class A,B data
    linkStyle default stroke:#888888,stroke-width:1.5px
```

1. **Store** training observations and labels.
2. **Compute** pairwise L1 or L2 distances.
3. **Sort** and select the k nearest neighbors.
4. **Vote** to predict the scene class.

Distance computation and majority voting are vectorized. L2 distance uses matrix multiplication to reduce intermediate memory allocation.

## What the Classifier Sees

![Pixel-space classification](results/figures/pixel_comparison_k3_query0.webp)

The classifier compares pixel intensities, without explicit knowledge of geometry, perspective or spatial enclosure.

## Experiments

| Variable | Search space |
|---|---|
| Resolution | 16, 32, 64, 128 px |
| Color | RGB, grayscale |
| Distance | L1, L2 |
| Neighborhood size | k |

Two evaluation protocols compare image-level and project-level generalization.

![Experimental performance](results/figures/05_accuracy_vs_k.webp)

## Results

| Evaluation | Accuracy | Balanced accuracy |
|---|---:|---:|
| Random baseline (expected) | 33.33% | 33.33% |
| Stratified split | 66.67% | 66.67% |
| Group-aware split | 65.00% | 71.30% |

Both test evaluations use 16 × 16 RGB, L2 distance and k = 1, selected during the initial image-level experiment.

The preferred neighborhood size increased from k = 1 to k = 8–9 under group-aware validation.

**Key observation:** Numerical similarity does not necessarily correspond to semantic similarity. The results are exploratory, limited by dataset size, class imbalance and single-split evaluation. 

![More results](results/figures/04_nearest_neighbors.webp)

## Project Architecture
```mermaid
flowchart TD
    A["data/raw/<br/>60 images"] --> B["dataset.py<br/>Load and preprocess"]
    B --> C["X, y<br/>Features and labels"]
    C --> D["knn.py<br/>Compute predictions"]
    D --> E["evaluate.py<br/>Measure performance"]
    E --> F["results/"]

    N["notebooks/<br/>Inspect and experiment"] -.- B
    N -.- D
    N -.- E

    T["tests/<br/>Verify correctness"] -.- D
    T -.- E

    class B,D,E blue
    class T green
```

## Usage

```bash
pip install -r requirements.txt
python -m pytest
```

The source code, numerical tests, experimental results and notebooks are provided. The original architectural dataset and metadata remain private.

## Pixels to Worlds

An independent study of how machines learn representations of the physical world.