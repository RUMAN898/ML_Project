from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (KMEANS_CLUSTERS, KNN_METRIC, KNN_WEIGHTS,
                    PCA_COMPONENTS, RANDOM_STATE)


def build_logreg(C):
    """StandardScaler -> PCA(150) -> Logistic Regression."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_STATE)),
        ("clf", LogisticRegression(C=C, max_iter=1000,
                                   random_state=RANDOM_STATE)),
    ])


def build_knn(k):
    """StandardScaler -> KNN with cosine distance.

    No PCA here: the 150 PCA components threw away the fine detail that
    cosine distance uses, and accuracy dropped by about 8 points with it.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=k, metric=KNN_METRIC,
                                     weights=KNN_WEIGHTS)),
    ])


def build_kmeans():
    """StandardScaler -> PCA(150) -> K-Means (no labels are used)."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_STATE)),
        ("clf", KMeans(n_clusters=KMEANS_CLUSTERS, n_init=10,
                       random_state=RANDOM_STATE)),
    ])