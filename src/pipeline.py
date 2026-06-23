import random
from pathlib import Path

from src.aggregate_features import aggregate_features
from src.extract_features import extract_features, load_extracted_features
from src.kfolds import split_kfolds
from src.evaluate_classifiers import evaluate_classifiers
from src.utils import config_logger

'''
root:
    dataset:
        videos:
            ...videos...
        audios:
            ...audios...
        trimmed_audios:
            ...videos...
        trimmed_audios:
            ...audios...
        automatic_transcriptions:
            ...txt...
        baremo.tsv
        metadata.tsv
        dataset.tsv
        trimmed_dataset.tsv
    
    extracted_features:
        audio:
            opensmile_eFeMAPSv02_Functionals.pkl
        video:
            ...features...
        text:
            embedding_lang-es_features.pkl
            language_lang-es_features.pkl

    results:
        hash:
            config.json

'''


def run_pipeline(params, log_file, log_level):
    logger = config_logger(log_file, level=log_level)

    logger.info('Start Pipeline')
    params['seed'] = params.get('seed', 42)
    params['base_path'] = Path(params.get('base_path', 'experiments/'))

    # Set random seed
    logger.info(f'Setting random seed {params["seed"]}')
    random.seed(params['seed'])

    # Create base path
    params['base_path'].mkdir(parents=True, exist_ok=True)

    # NOTE: becauase raw data can't be publicly release due to sensitive content.
    # we removed this step and directly load the extracted features that is an
    # anonymized version of the data. User can plug here their custom data loaders
    # to use the pipeline with their datasets.
    # dataset = ...

    # NOTE: extract features is commented since features are not calculated from
    # raw data but loaded from pre computed data that is publicly available.
    # users can create their one dataloader and un comment the feature extraction 
    # function to run the pipeline with their own datasets.
    #logger.info('Extracting features')
    #dataset = extract_features(params, dataset)

    # NOTE: is using custom data, the precomputed feature loader (load_extracted_features)
    # should be commented.
    logger.info('Loading precomputed features')
    dataset = load_extracted_features(params)

    logger.info('Aggregating features')
    dataset = aggregate_features(dataset)

    logger.info('Splitting dataset in repeated folds')
    repeats = split_kfolds(dataset, params)

    logger.info('Training one clasifier per modality')
    evaluate_classifiers(params, dataset, repeats)
