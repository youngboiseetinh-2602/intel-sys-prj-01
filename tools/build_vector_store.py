"""Run from project root: python -m tools.build_vector_store"""
import json, joblib, numpy as np
from rag.retriever import ROOT
from sklearn.feature_extraction.text import TfidfVectorizer
def main():
    docs=json.loads((ROOT/'knowledge_base/processed/chunks.json').read_text(encoding='utf-8'))
    dest=ROOT/'knowledge_base/vector_store'; dest.mkdir(exist_ok=True)
    v=TfidfVectorizer(ngram_range=(1,2)); matrix=v.fit_transform([d['text'] for d in docs])
    joblib.dump({'vectorizer':v,'matrix':matrix,'documents':docs},dest/'rag_tfidf.joblib')
    joblib.dump(v,dest/'vectorizer.pkl')
    try: import faiss
    except ImportError:
        print('TF-IDF ready; install faiss-cpu to export index.faiss'); return
    x=np.ascontiguousarray(matrix.toarray(),dtype=np.float32); faiss.normalize_L2(x)
    idx=faiss.IndexFlatIP(x.shape[1]); idx.add(x); faiss.write_index(idx,str(dest/'index.faiss'))
    print('FAISS index exported')
if __name__=='__main__': main()
