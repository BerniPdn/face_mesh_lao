import numpy as np
from scipy.signal import hilbert
from sklearn.feature_selection import mutual_info_regression
from joblib import Parallel, delayed  # Import for parallel processing

from src.utils import logger

class ConnectivityMarkers:
    def __init__(self):
        pass

    def get_connectivity_features(self, X: np.ndarray, n_jobs: int = -1):
        """
        Computes:
          - Correlation-based features
          - Mutual information-based features
          - Phase-locking value (PLV) features

        Parameters
        ----------
        X : np.ndarray
            Shape = (n_epochs, n_components, n_samples)
        n_jobs : int, optional
            Number of parallel jobs to run. Default is -1 (use all available cores).

        Returns
        -------
        dict
            A dictionary containing correlation, MI, and PLV statistics.
        """
        # ------------------------------------
        # 1) Correlation
        # ------------------------------------
        logger.info('Computing correlation-based features')
        def compute_correlation_for_component(signal1, signal2):
            """
            Compute correlation for a pair of signals.
            """
            return np.corrcoef(signal1, signal2)[0, 1]

        def compute_correlation_for_epoch(epoch_data):
            """
            Compute correlation-based features for a single epoch.
            """
            n_components = epoch_data.shape[0]
            corr_values = Parallel(n_jobs=n_jobs)(
                delayed(compute_correlation_for_component)(epoch_data[c1], epoch_data[c2])
                for c1 in range(n_components) for c2 in range(c1 + 1, n_components)
            )
            corr_values = np.array(corr_values)
            return corr_values.mean(), corr_values.std()

        # Use joblib to parallelize the correlation computation over components
        results = [compute_correlation_for_epoch(X[i]) for i in range(X.shape[0])]
        corr_means, corr_stds = zip(*results)

        corr_res = {
            'corr__mean_mean': np.mean(corr_means),
            'corr__mean_std': np.std(corr_means),
            'corr__std_mean': np.mean(corr_stds),
            'corr__std_std': np.std(corr_stds)
        }

        # ------------------------------------
        # 2) Mutual Information
        # ------------------------------------
        logger.info('Computing mutual information-based features')
        mi_means = []
        mi_stds = []
        for i in range(X.shape[0]):
            # mi shape: (n_components, n_components)
            mi = np.array([
                mutual_info_regression(X[i].T, X[i, j, :],
                                       discrete_features=False,
                                       n_jobs=n_jobs)
                for j in range(X.shape[1])
            ])
            # Lower triangular as vector (excluding diagonal)
            mi_lt = mi[np.tril_indices(mi.shape[0], k=1)]
            mi_means.append(mi_lt.mean())
            mi_stds.append(mi_lt.std())

        mi_res = {
            'mi__mean_mean': np.mean(mi_means),
            'mi__mean_std': np.std(mi_means),
            'mi__std_mean': np.mean(mi_stds),
            'mi__std_std': np.std(mi_stds)
        }

        # ------------------------------------
        # 3) Phase-Locking Value (PLV)
        # ------------------------------------
        logger.info('Computing phase-locking value features')
        def compute_plv_for_component_pair(phase1, phase2):
            """
            Compute PLV for a pair of component phases.
            """
            phase_diff = phase1 - phase2
            return np.abs(np.mean(np.exp(1j * phase_diff)))

        plv_means = []
        plv_stds = []
        for i in range(X.shape[0]):
            n_components = X[i].shape[0]

            # Convert all signals for this epoch to analytic form and get phases
            phases = np.angle(hilbert(X[i], axis=1))

            # Compute PLV for each pair of components in parallel
            plv_values = Parallel(n_jobs=n_jobs)(
                delayed(compute_plv_for_component_pair)(phases[c1, :], phases[c2, :])
                for c1 in range(n_components)
                for c2 in range(c1 + 1, n_components)
            )
            plv_values = np.array(plv_values)
            plv_means.append(plv_values.mean())
            plv_stds.append(plv_values.std())

        plv_res = {
            'plv__mean_mean': np.mean(plv_means),
            'plv__mean_std': np.std(plv_means),
            'plv__std_mean': np.mean(plv_stds),
            'plv__std_std': np.std(plv_stds)
        }

        # ------------------------------------
        # Return all connectivity measures
        # ------------------------------------
        return {
            **corr_res,
            **mi_res,
            **plv_res
        }