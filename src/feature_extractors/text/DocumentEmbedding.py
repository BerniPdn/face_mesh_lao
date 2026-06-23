from flair.data import Sentence
from flair.embeddings import TransformerDocumentEmbeddings

MODELS = {
    'es': 'dccuchile/bert-base-spanish-wwm-uncased',
    'en': 'bert-base-uncased'
}


class DocumentEmbedding():

    def __init__(self, lang: str) -> None:
        # init embedding

        assert lang in MODELS.keys(), f'Language {lang} not supported. Please, check the documentation.'

        self.lang = lang
        self.embedding = TransformerDocumentEmbeddings(MODELS[self.lang])

    def get_embedding(self, text: str) -> Sentence:
        # Create a sentence
        sentence = Sentence(text)

        # Embed the sentence
        self.embedding.embed(sentence)

        # Return the sentence embedding
        embedding = sentence.get_embedding().cpu().detach().numpy()
        return {
            'bert-embedding': {
                f'embedding_{i}': embedding[i] for i in range(len(embedding))
            }
        }
