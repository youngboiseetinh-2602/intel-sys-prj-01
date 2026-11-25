from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
ROOT=Path(__file__).resolve().parents[1]
def load_or_fit(docs):
    path=ROOT/'knowledge_base/vector_store/rag_tfidf.joblib'
    if path.exists():
        bundle=joblib.load(path)
        if bundle['documents']==docs:
            return bundle['vectorizer'],bundle['matrix']
    encoder=TfidfVectorizer(ngram_range=(1,2))
    return encoder,encoder.fit_transform([d['text'] for d in docs])
