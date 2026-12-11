# kNN learning algorithm

import numpy as np

class KNearestNeighbor:
    
    def train(self, X, y):
        # Store training features
        self.X_train = X
        # Store training labels
        self.y_train = y
    
    # who gets to vote
    # vectorized
    def compute_distances(self, X, metric="l2"):

        if metric == "l1":
            # 1. Compute pairwise differences using broadcasting
            # X(M,D) (12,D) validation set
            # X_train(N,D) (36,D) training set
            # dist = X(M,1,D) - X_train(1,N,D)
            dists = X[:,None,:] - self.X_train[None,:,:] # (M,N,D)
            # Compute absolute values using np.abs()
            dists = np.abs(dists)             # (M,N,D)
            
            # Sum along the feature dimension using np.sum()
            dists = np.sum(dists, axis=2)     # (M,N)
        
        # broadcasting    
        # elif metric == "l2":
        #     dist = dist ** 2
        #     dist = np.sum(dist, axis=2)
        #     dist = np.sqrt(dist)
        
        # optimized L2 using matrix multiplication                
        elif metric == "l2":
            dists = (
                np.sum(X**2, axis=1, keepdims=True)  # (M, 1)
                - 2 * (X @ self.X_train.T)           # (M, N)
                + np.sum(self.X_train**2, axis=1, keepdims=True).T  # (1, N)
            )
            # numeric stability
            dists = np.sqrt(np.maximum(dists, 0))      # (M, N)    
        
        else:
            raise ValueError(f"Unsupported metric: {metric}")
        
        return dists                         # pairwise distances (M,N)

    # which class wins
    def predict_labels(self, dists, k=1):
        if not isinstance(k, (int, np.integer)):
            raise ValueError("k must be an integer")

        if not 1 <= k <= len(self.y_train):
            raise ValueError(
                "k must be between 1 and the number of training observations"
            )
            
        # 1. Sort training indices by distance
        nearest_indices = np.argsort(dists, axis=1)  # (M,N)

        # 2. Select k nearest neighbors
        nearest_indices = nearest_indices[:, :k]    # (M,k)

        # 3. Retrieve ground-truth labels
        nearest_labels = self.y_train[nearest_indices]  # (M,k)

        # 4. Get distinct classes
        classes = np.unique(self.y_train)  # (C,)

        # 5. Compare each neighbor label with every class
        matches = nearest_labels[:, :, None] == classes[None, None, :]
        # (M,k,C)

        # 6. Count votes per class
        votes = np.sum(matches, axis=1)  # (M,C)

        # 7. Select winning class
        y_pred = classes[np.argmax(votes, axis=1)]  # (M,)

        return y_pred

    def predict(self, X, k=1, metric="l2"):
        dists = self.compute_distances(X, metric=metric)
        y_pred = self.predict_labels(dists,k=k)
        
        return y_pred
    