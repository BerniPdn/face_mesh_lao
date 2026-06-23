from typing import Optional, List
from src.utils import logger
import pandas as pd

valid_language_features = ['coherence', 'fluence', 'sentiment', 'speechgraph']

def extract_language_features(text: str, language: str, feature_set: Optional[List[str]] = None):
    from src.feature_extractors.text.Coherence import Coherence
    from src.feature_extractors.text.Fluence import Fluence 
    from src.feature_extractors.text.Sentiment import Sentiment 
    from src.feature_extractors.text.SpeechGraph import SpeechGraph 
    from src.feature_extractors.text.utils import flatten_dict

    # Check and get feature set 
    feature_set = feature_set or valid_language_features
    if any([x not in valid_language_features for x in feature_set]):
        message = 'Invalid feature set. Please select at least one of: ' + ', '.join(valid_language_features)
        logger.error(message)
        raise ValueError(message)

    # Coherence
    word_coherence = {}
    if 'coherence' in feature_set:
        logger.info('Calculating Coherence features')
        coherence = Coherence(language)
        word_coherence = coherence.get_coherence(text, 2, 'word')
        word_coherence = flatten_dict(word_coherence)

    # Fluence
    fluence_features = {}
    if 'fluence' in feature_set:
        logger.info('Calculating Fluence features')
        fluence_features = Fluence(language).get_fluence(text)
        fluence_features = flatten_dict(fluence_features)

    # Sentiment
    sentiment_features = {}
    if 'sentiment' in feature_set:
        logger.info('Calculating Sentiment features')
        sentiment_features = Sentiment(language).get_sentiment(text)
        sentiment_features = flatten_dict(sentiment_features)

    # Speech Graph
    speech_graph_fetures = {}
    if 'speechgraph' in feature_set:
        logger.info('Calculating Speech Graph features')
        speech_graph_fetures = SpeechGraph(language).get_peech_graph(text)
        speech_graph_fetures = flatten_dict(speech_graph_fetures)

    return {
        **word_coherence,
        **fluence_features,
        **sentiment_features,
        **speech_graph_fetures
    }

def get__language__filename(params):

    set_name = '+'.join(params.get('feature_set', valid_language_features))

    return f'language_lang-{params["language"]}_set-{set_name}_features'

def get__language__features(df_dataset, language, feature_set=None, **kwargs):
    '''
    Brief: Extract language features from text files
    
    Note: This function calculates the features concatenating all text chunks, 
    thus, it's worht noting that the features will have the same value for all chunks.
    '''

    feature_set = feature_set or valid_language_features

    for i, row in df_dataset.iterrows():
        text_path = row['text_path']
        participant_id = row['participant_id']
        trigger = row['trigger']
        chunk_index = row['chunk_index']
        logger.info(f'Processing text: {text_path}')
        logger.info(f'text correspond to: Participant_id = {participant_id}, Trigger ={trigger}, Chunk_index = {chunk_index}')

        # Extract transcript
        text = pd.read_csv(text_path, sep='\t')
        text = '. '.join([t.strip('. ') for t in text['text']]) # Concatenate all text chunks

        language_features = extract_language_features(text, language, feature_set)
        logger.info(f'Number of extracted text.language features: {len(language_features)}')

        # Sort and store features
        language_features = [(k,v) for k,v in language_features.items()]
        language_features.sort(key=lambda x: x[0])  # Sort features by key
        language_features_value = [v for k,v in language_features]
        language_features_names = [k for k,v in language_features]

        df_dataset.at[i, 'feature_values'] = language_features_value
        df_dataset.at[i, 'feature_names'] = language_features_names

    return df_dataset
