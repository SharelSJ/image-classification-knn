# Dataset v0.1

55 original architectural renderings in WebP and PNG formats.

## Classification Taxonomy

Each image has one ground-truth label based on spatial context and camera viewpoint.

| Label | Class | Definition |
|---|---|---|
| 0 | Interior | Views of enclosed architectural spaces, regardless of camera orientation or material transparency. |
| 1 | Exterior | Outdoor views of facades, entrances, courtyards, canopies or streetscapes, excluding aerial views. |
| 2 | Aerial | Elevated outdoor views that show the spatial organization of buildings, rooftops or sites. |

## Annotation Protocol

Assign labels manually according to the decision tree. Give priority to physical enclosure and spatial context over camera orientation.

```mermaid
flowchart TD
    A[Architectural rendering] --> B{Depicts an enclosed interior?}
    B -->|Yes| C[0: Interior]
    B -->|No| D{Elevated overview of buildings or sites?}
    D -->|Yes| E[2: Aerial]
    D -->|No| F[1: Exterior]
```

### Exclusion Criteria

- Hand drawings, plans, sections and technical diagrams.
- Duplicate images and minor image variants.
- Close-up views with insufficient spatial context.
- Images with ambiguous class labels.

Retain distinct camera views of the same space.

## Class Distribution and Split

| Label | Class | Train | Val | Test | Total | Distribution |
|---|---|---:|---:|---:|---:|---:|
| 0 | Interior | 5 | 2 | 2 | 9 | 16.4% |
| 1 | Exterior | 20 | 6 | 6 | 32 | 58.2% |
| 2 | Aerial | 8 | 3 | 3 | 14 | 25.5% |
| | **Total** | **33** | **11** | **11** | **55** | **100%** |

Target split: 60% training, 20% validation, 20% test.

Keep related views of the same physical space in the same set to reduce data leakage. Adjust the target counts as necessary.

## Data Organization

```text
data/
├── raw/
│   ├── interior/
│   ├── exterior/
│   └── aerial/
├── samples/
└── README.md
```

Preserve original filenames, formats and resolutions. Derive class labels from directory names. Perform image preprocessing programmatically.

## Dataset Availability

The full dataset is private. Selected sample images and experimental results may be published. The implementation supports other labeled image datasets.