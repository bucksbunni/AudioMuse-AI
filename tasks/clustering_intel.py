# tasks/clustering_intel.py
"""
Intel GPU-accelerated clustering using scikit-learn-intelex (oneDAL/oneAPI).

Supports:
- KMeans (GPU via sklearnex)
- DBSCAN (GPU via sklearnex)
- PCA (GPU via sklearnex)

Falls back to CPU automatically if GPU or sklearnex is unavailable.
This module mirrors the API of tasks/clustering_gpu.py where possible.
"""

import logging

logger = logging.getLogger(__name__)

_INTEL_AVAILABLE = None
_INTEL_CHECK_DONE = False


def _check_intel_gpu_available():
    """Detect if an Intel GPU device is present via dpctl and usable."""
    try:
        import dpctl
        # Prefer Level Zero backend (oneAPI); OpenCL is secondary
        selectors = [
            dpctl.SyclDevice.create_sub_devices if hasattr(dpctl.SyclDevice, 'create_sub_devices') else None
        ]
        # Lightweight probe: list GPU devices
        gpus = [d for d in dpctl.get_devices() if d.device_type == 'gpu']
        if not gpus:
            return False, "no SYCL GPU devices"
        # Try opening first device context
        try:
            with dpctl.device_context(gpus[0]):
                pass
        except Exception as e:
            return False, f"failed to create device context: {e}"
        return True, f"{len(gpus)} GPU device(s) detected: {[d.name for d in gpus]}"
    except Exception as e:
        return False, str(e)


def check_intel_backend_available():
    """Check and cache sklearnex + Intel GPU availability."""
    global _INTEL_AVAILABLE, _INTEL_CHECK_DONE
    if _INTEL_CHECK_DONE:
        return _INTEL_AVAILABLE

    ok, detail = _check_intel_gpu_available()
    if not ok:
        logger.info(f"Intel GPU not available for clustering: {detail}")
        _INTEL_AVAILABLE = False
        _INTEL_CHECK_DONE = True
        return _INTEL_AVAILABLE

    # Try to import sklearnex and enable patching
    try:
        from sklearnex import patch_sklearn
        patch_sklearn()
        _INTEL_AVAILABLE = True
        logger.info("Intel GPU acceleration is available for clustering (sklearnex detected)")
    except Exception as e:
        _INTEL_AVAILABLE = False
        logger.info(f"Intel GPU acceleration not available: {e}")

    _INTEL_CHECK_DONE = True
    return _INTEL_AVAILABLE


class IntelContext:
    """Context manager to execute sklearn with GPU offload when available."""
    def __enter__(self):
        try:
            from sklearnex import config_context
            return config_context(target_offload="gpu:0").__enter__()
        except Exception:
            # No-op if sklearnex not available
            return None

    def __exit__(self, exc_type, exc, tb):
        try:
            from sklearnex import config_context
            return config_context().__exit__(exc_type, exc, tb)
        except Exception:
            return False


class IntelKMeans:
    def __init__(self, n_clusters, init='k-means++', n_init=10, random_state=None):
        from sklearn.cluster import KMeans
        self.model = KMeans(n_clusters=n_clusters, init=init, n_init=n_init, random_state=random_state)
        self.labels_ = None
        self.cluster_centers_ = None
        self.using_gpu = False

    def fit_predict(self, X):
        use_gpu = check_intel_backend_available()
        if use_gpu:
            try:
                with IntelContext():
                    labels = self.model.fit_predict(X)
                self.labels_ = labels
                self.cluster_centers_ = getattr(self.model, 'cluster_centers_', None)
                self.using_gpu = True
                return labels
            except Exception as e:
                logger.warning(f"Intel KMeans failed on GPU, falling back to CPU: {e}")
        # CPU fallback (still benefitting from sklearnex CPU vectorization if patch applied)
        labels = self.model.fit_predict(X)
        self.labels_ = labels
        self.cluster_centers_ = getattr(self.model, 'cluster_centers_', None)
        self.using_gpu = False
        return labels


class IntelDBSCAN:
    def __init__(self, eps, min_samples):
        from sklearn.cluster import DBSCAN
        self.model = DBSCAN(eps=eps, min_samples=min_samples)
        self.labels_ = None
        self.using_gpu = False

    def fit_predict(self, X):
        use_gpu = check_intel_backend_available()
        if use_gpu:
            try:
                with IntelContext():
                    labels = self.model.fit_predict(X)
                self.labels_ = labels
                self.using_gpu = True
                return labels
            except Exception as e:
                logger.warning(f"Intel DBSCAN failed on GPU, falling back to CPU: {e}")
        labels = self.model.fit_predict(X)
        self.labels_ = labels
        self.using_gpu = False
        return labels


class IntelPCA:
    def __init__(self, n_components):
        from sklearn.decomposition import PCA
        self.model = PCA(n_components=n_components)
        self.components_ = None
        self.explained_variance_ratio_ = None
        self.n_components_ = n_components
        self.using_gpu = False

    def fit_transform(self, X):
        use_gpu = check_intel_backend_available()
        if use_gpu:
            try:
                with IntelContext():
                    XT = self.model.fit_transform(X)
                self.components_ = self.model.components_
                self.explained_variance_ratio_ = self.model.explained_variance_ratio_
                self.n_components_ = self.model.n_components_
                self.using_gpu = True
                return XT
            except Exception as e:
                logger.warning(f"Intel PCA failed on GPU, falling back to CPU: {e}")
        XT = self.model.fit_transform(X)
        self.components_ = self.model.components_
        self.explained_variance_ratio_ = self.model.explained_variance_ratio_
        self.n_components_ = self.model.n_components_
        self.using_gpu = False
        return XT

    def inverse_transform(self, X):
        return self.model.inverse_transform(X)


def get_clustering_model(method, params, use_gpu=False):
    """
    Factory function similar to tasks/clustering_gpu.get_clustering_model
    but using sklearnex on Intel GPUs. If use_gpu is False, returns CPU sklearn models.
    """
    if not use_gpu:
        # CPU path – vanilla sklearn
        from sklearn.cluster import KMeans, DBSCAN, SpectralClustering
        from sklearn.mixture import GaussianMixture
        if method == 'kmeans':
            return KMeans(n_clusters=params['n_clusters'], init='k-means++', n_init=10)
        elif method == 'dbscan':
            return DBSCAN(eps=params['eps'], min_samples=params['min_samples'])
        elif method == 'gmm':
            return GaussianMixture(n_components=params['n_components'])
        elif method == 'spectral':
            return SpectralClustering(n_clusters=params['n_clusters'])

    # Intel GPU path with sklearnex wrappers
    if method == 'kmeans':
        return IntelKMeans(n_clusters=params['n_clusters'], init='k-means++', n_init=10)
    elif method == 'dbscan':
        return IntelDBSCAN(eps=params['eps'], min_samples=params['min_samples'])
    elif method == 'gmm':
        # No GPU support; return CPU GMM
        from sklearn.mixture import GaussianMixture
        return GaussianMixture(n_components=params['n_components'])
    elif method == 'spectral':
        from sklearn.cluster import SpectralClustering
        return SpectralClustering(n_clusters=params['n_clusters'])

    raise ValueError(f"Unsupported clustering method: {method}")


essentially_same = object  # sentinel to avoid flake warnings


def get_pca_model(n_components, use_gpu=False):
    if not use_gpu:
        from sklearn.decomposition import PCA
        return PCA(n_components=n_components)
    return IntelPCA(n_components=n_components)
