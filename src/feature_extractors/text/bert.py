from src.utils import logger
import pandas as pd

def calculate_embedding_features(text: str, language: str):
    from src.feature_extractors.text.DocumentEmbedding import DocumentEmbedding
    from src.feature_extractors.text.utils import flatten_dict
    
    # Bert Embedding
    bert_embedding = DocumentEmbedding(language).get_embedding(text)
    bert_embedding = flatten_dict(bert_embedding)

    return bert_embedding

def get__bert__filename(params):
    return f'bert_lang-{params["language"]}_features'

def get__bert__features(df_dataset, language, **kwargs):
    '''
    Brief: Extract embedding features from text files
    
    Note: This function calculates the features concatenating all text chunks,
    thus, it's worht noting that the features will have the same value for all chunks
    '''

    for i, row in df_dataset.iterrows():
        text_path = row['text_path']
        participant_id = row['participant_id']
        trigger = row['trigger']
        chunk_index = row['chunk_index']
        logger.info(f'Processing text: {text_path}')
        logger.info(f'Text correspond to: Participant_id = {participant_id}, Trigger ={trigger}, Chunk_index = {chunk_index}')
    
        # Extract transcript
        text = pd.read_csv(text_path, sep='\t')
        text = '. '.join([t.strip('. ') for t in text['text']]) # Concatenate all text chunks

        language_features = calculate_embedding_features(text, language)
        logger.info(f'Number of extracted text.embedding features: {len(language_features)}')

        feature_names, feature_values = zip(*language_features.items())

        df_dataset.at[i, 'feature_values'] = list(feature_values)
        df_dataset.at[i, 'feature_names'] = list(feature_names)

    return df_dataset
