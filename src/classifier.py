from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from src.utils import logger


class SingleModality(BaseEstimator, ClassifierMixin):
    def __init__(self, pca=False):
        """
        SingleModality classifier for unimodal data.
        """

        self.pca = pca

    def create_pipeline(self):
        steps = [
            ('scaler', StandardScaler()),
            ('clf', RandomForestClassifier())
        ]
        
        # if self.pca: add PCA to the pipeline between the scaler and the classifier
        if self.pca:
            logger.debug('Adding PCA to the pipeline')
            steps.insert(1, ('pca', PCA(n_components=0.95, svd_solver='full')))

        return Pipeline(steps)

    def fit(self, X, y):
        logger.debug(f'Fitting model to {len(X)} samples')
        self.estimator = self.create_pipeline()
        return self.estimator.fit(X, y)

    def predict(self, X):
        logger.debug(f'Predicting {len(X)} samples')
        return self.estimator.predict(X)

    def predict_proba(self, X):
        logger.debug(f'Predicting probabilities for {len(X)} samples')
        return self.estimator.predict_proba(X)

    def get_params(self, deep=True):
        params = {
            'pca': self.pca,
            'estimator_params': {
                step_name: step.get_params(deep) if hasattr(step, 'get_params') else {}
                for step_name, step in self.estimator.named_steps.items()
            }
        }
        
        if self.pca:
            params['hyperparameter_optimization'] = {
                'pca': {
                    'n_components_': self.estimator.named_steps['pca'].n_components_,
                    'n_samples_': self.estimator.named_steps['pca'].n_samples_,
                    'noise_variance_': self.estimator.named_steps['pca'].noise_variance_,
                    'n_features_in_': self.estimator.named_steps['pca'].n_features_in_    
                }
            }
        return params
