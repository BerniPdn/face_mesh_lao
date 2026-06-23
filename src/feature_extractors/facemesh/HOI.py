from typing import List
from thoi.heuristics.greedy import greedy
from thoi.measures.gaussian_copula_hot_encoded import nplets_measures_hot_encoded

import numpy as np
from tqdm import trange

from src.utils import logger

class HOI():

    def __init__(self):
        pass

    def get_hoi_measures(self, X: np.ndarray, max_order: int, metrics: List[str], n_samples: int, max_iter: int, repeat: int):
        features = {}

        # X = |n_frames| x |n_components|
        X = X.transpose(1, 0)

        for metric in metrics:
            # solutions = |repeat| x |max_order|
            # scores = |repeat| x |max_order|
            scores = greedy(X, order=max_order, repeat=repeat, metric=metric, batch_size=10000, largest=True)[1]
            
            for order in range(3, max_order+1):
                features[f'greedy__maximization__{metric}__order_{order}__mean'] = scores[:, order-3].mean().item()
                features[f'greedy__maximization__{metric}__order_{order}__std'] = scores[:, order-3].std().item()

            scores = greedy(X, order=max_order, repeat=repeat, metric=metric, batch_size=10000, largest=False)[1]
            
            for order in range(3, max_order+1):
                features[f'greedy__minimization__{metric}__order_{order}__mean'] = scores[:, order-3].mean().item()
                features[f'greedy__minimization__{metric}__order_{order}__std'] = scores[:, order-3].std().item()
        
        N = X.shape[1]
        for _ in trange(max_iter):
            nplets = np.random.randint(2, size=(n_samples, N))
            nplets = np.unique(nplets, axis=0)
            n_nplets = nplets.shape[0]

            if n_nplets == n_samples:
                break
            
            nplets = np.vstack([
                nplets,
                np.random.randint(2, size=(n_samples-n_nplets, N))
            ])
        
        if n_nplets < n_samples:
            logger.warning(f"Could not generate {n_samples} unique n-plets. Generated {n_nplets}")
        
        # |batch_size| x |D| x |4 = (tc, dtc, o, s)|
        scores = nplets_measures_hot_encoded(X, nplets)

        for i, metric in enumerate(metrics):
            features[f'random_sampling__{metric}__mean'] = scores[:,:,i].mean().item()
            features[f'random_sampling__{metric}__std'] = scores[:,:,i].std().item()

        return features