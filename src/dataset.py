# Import libraries
from pathlib import Path          # Navigate files and directories
from PIL import Image             # Decode and process images
import numpy as np                # Numerical operations

# X(N,D), y(N,), image_paths_all
def load_dataset(data_dir, image_size=64):

    # Define class-to-label mapping
    class_to_label = {
        "interior": 0,
        "exterior": 1,
        "aerial": 2
    }

    # From data_dir dataset, load image file paths to image_paths_all
    image_paths_all = sorted([
        path for path in Path(data_dir).rglob("*")
        if path.is_file()
        and path.suffix.lower() in {
            ".webp",
            ".png",
            ".jpg"
        }
    ])
    
    X_list = []
    y_list = []
    
    # Associate each image path with label
    for path in image_paths_all:
        class_name = path.parent.name
        label = class_to_label[class_name]
        
        vec = preprocess_image(path,image_size=image_size)
        
        X_list.append(vec)
        y_list.append(label)

    X = np.array(X_list)
    y = np.array(y_list)
    
    return X, y, image_paths_all

# PIL Image object -> (D,)
def preprocess_image(image_path, image_size=64):
    # convert image path into PIL Image object
    image = Image.open(image_path)
    
    # Standardize, resize
    image = image.convert("RGB").resize((image_size,image_size))
    
    # Convert to NumPy, flatten
    image_array = np.array(image).astype(np.float32) / 255.0 # (64,64,3)
    
    # Context manager to close image file after reading
    with Image.open(image_path) as image:
        image = image.convert("RGB").resize(
            (image_size, image_size)
        )
        image_array = np.array(image).astype(np.float32) / 255.0

    image_vector = image_array.flatten()

    return image_vector

# y labels -> observation indices
def stratified_split(y, holdout_fraction=0.2, seed=88):
    # Initialize split containers
    train_indices = []
    val_indices = []
    test_indices = []
    
    # Create seeded random number generator
    rng = np.random.default_rng(seed)
    
    # For each category: 0 1 2
    for cls in np.unique(y):
        # retrieve indices for clas
        class_indices = np.where (y == cls)[0]
        
        # shuffle indices within class
        class_indices = rng.permutation(class_indices)
        
        # calc number of observations
        n = len(class_indices)
        
        # calc train/val/test counts
        n_val = round(n * holdout_fraction)
        n_test = round(n * holdout_fraction)
        n_train = n - n_val - n_test
        
        # slice indices
        train_indices.extend(class_indices[:n_train]) # [:8]
        val_indices.extend(class_indices[n_train:n_train+n_val]) # [8:11]
        test_indices.extend(class_indices[n_train+n_val:]) # [11:]
        
    return train_indices, val_indices, test_indices