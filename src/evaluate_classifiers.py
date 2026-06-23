import joblib
import importlib
import numpy as np
from tqdm import tqdm
import json

from src.utils import save_config, logger, NpEncoder
from src.classifier import SingleModality


def import_model(class_name):

    module_name = '.'.join(class_name.split('.')[:-1])
    module = importlib.import_module(module_name)

    class_name = class_name.split('.')[-1]
    return getattr(module, class_name)


def train_model(model, X, y):
    model.fit(X, y)
    return model


def test_model(model, X):
    return model.predict_proba(X), model.predict(X)


def train_and_test(params, dataset, folds):

    experiment_path = params['experiment_path']
    experiment_path.mkdir(parents=True, exist_ok=True)

    model_params = params['classifier'].copy()

    dataset = dataset.copy()
    dataset.set_index('participant_id', inplace=True)

    for fold, fold_splits in enumerate(tqdm(folds, total=len(folds), desc='Fold:', leave=False)):
        test = fold_splits['test']
        train = fold_splits['train']
        # Check not duplicated if not crossgender (crossgender is sampled with replacement)
        if params['splitter']['name'] != 'crossgender':
            assert len(set(test)) == len(test), f'Fold {fold} has duplicated subjects in test set'
            assert len(set(train)) == len(train), f'Fold {fold} has duplicated subjects in train set'

        # Get test dataset
        df_test = dataset.loc[test]
        X_test = np.stack(df_test['feature_values'].to_numpy())
        y_test = df_test['diagnostic'].to_numpy()
        y_test_gender = df_test['gender'].to_numpy()

        # Get train dataset
        df_train = dataset.loc[train]
        X_train = np.stack(df_train['feature_values'].to_numpy())
        y_train = df_train['diagnostic'].to_numpy()
        y_train_gender = df_train['gender'].to_numpy()

        # delete the dataset to free memory
        del df_test
        del df_train

        # Get and evaluate model
        model = SingleModality(**model_params)
        model = train_model(model, X_train, y_train)
        y_train_prob, y_train_pred = test_model(model, X_train)
        y_prob, y_pred = test_model(model, X_test)

        # Save results
        scores = np.concatenate([
            np.column_stack((['test']*len(test), test, y_test, y_prob, y_pred, y_test_gender)),
            np.column_stack((['train']*len(train), train, y_train, y_train_prob, y_train_pred, y_train_gender))
        ])
        joblib.dump(scores, experiment_path / f'fold-{fold}_results.pkl')

        # Save trained model hyperparameters
        json.dump(model.get_params(deep=True), 
                  open(experiment_path / f'fold-{fold}_params.json', 'w'), 
                  indent=4,
                  cls=NpEncoder)
        


def evaluate_classifiers(params, dataset, repeats):

    # add a tag to the experiment restul if there is a tag in the params
    tag = params.get('tag', '')
    if tag != '':
        tag = f'_{tag}'

    all_groups = dataset.groupby(['trigger', 'feature_modality', 'feature_name'])
    for (trigger, modality, feature_name), group_dataset in all_groups:

        base_experiment_path = params['base_path'] / f'results{tag}' / f'unimodal__{modality}__{feature_name}__{trigger}'

        if base_experiment_path.exists():
            logger.info(f'Skipping (modality={modality}, feautures={feature_name} trigger={trigger} tag={tag}) already exists.')
            continue

        logger.info(f'Running (modality={modality}, feautures={feature_name} trigger={trigger} tag={tag}).')

        local_params = params.copy()
        local_params['trigger'] = trigger
        local_params['modality'] = modality
        local_params['feature_name'] = feature_name

        for i, repeat in enumerate(tqdm(repeats, total=len(repeats), desc='Repeat:', leave=False)):
            local_params['seed'] = i
            local_params['repeat'] = i
            local_params['experiment_path'] = base_experiment_path / f'repeat_{i}'
            local_params['experiment_path'].mkdir(parents=True, exist_ok=True)

            save_config(local_params)
            train_and_test(local_params, group_dataset, repeat)