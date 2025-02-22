import numpy as np
from scipy.linalg import orthogonal_procrustes
from sklearn.base import BaseEstimator, TransformerMixin


class ProcrustesTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.R_ = None
        self.s_ = None
        self.disparity_ = None

    def fit(self, X, Y):
        """
        Fit the model to the data.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            The first dataset.
        Y : array-like, shape (n_samples, n_features)
            The second dataset.

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        X = np.array(X, dtype=np.double, copy=True)
        Y = np.array(Y, dtype=np.double, copy=True)

        if X.ndim != 2 or Y.ndim != 2:
            raise ValueError("Input matrices must be two-dimensional")
        if X.shape != Y.shape:
            raise ValueError("Input matrices must be of same shape")
        if X.size == 0:
            raise ValueError("Input matrices must be >0 rows and >0 cols")

        # Translate all the data to the origin
        X -= np.mean(X, 0)
        Y -= np.mean(Y, 0)

        norm1 = np.linalg.norm(X)
        norm2 = np.linalg.norm(Y)

        if norm1 == 0 or norm2 == 0:
            raise ValueError("Input matrices must contain >1 unique points")

        # Change scaling of data (in rows) such that trace(X*X') = 1
        X /= norm1
        Y /= norm2

        # Transform Y to minimize disparity
        self.R_, self.s_ = orthogonal_procrustes(X, Y)
        Y_transformed = np.dot(Y, self.R_.T) * self.s_

        # Measure the dissimilarity between the two datasets
        self.disparity_ = np.sum(np.square(X - Y_transformed))

        return self

    def transform(self, Y):
        """
        Transform the second dataset to align with the first dataset.

        Parameters
        ----------
        Y : array-like, shape (n_samples, n_features)
            The second dataset.

        Returns
        -------
        Y_transformed : array-like, shape (n_samples, n_features)
            The transformed second dataset.
        """
        if self.R_ is None or self.s_ is None:
            raise ValueError("The model has not been fitted yet.")

        Y = np.array(Y, dtype=np.double, copy=True)
        Y -= np.mean(Y, 0)
        Y /= np.linalg.norm(Y)
        Y_transformed = np.dot(Y, self.R_.T) * self.s_

        return Y_transformed
