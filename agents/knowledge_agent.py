from agents.common import *

class KGRAGAgent:
    def __init__(self,mode='tfidf',knowledge=ROOT/'knowledge_base'/'processed'/'chunks.json'):
        self.docs=json.loads(Path(knowledge).read_text(encoding='utf-8')); self.mode=mode
        texts=[d['text'] for d in self.docs]
        if mode=='dense':
            from sentence_transformers import SentenceTransformer
            self.encoder=SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
            self.vectors=self.encoder.encode(texts,normalize_embeddings=True)
        elif mode in ('tfidf','faiss'):
            from rag.retriever import load_or_fit
            self.encoder,self.vectors=load_or_fit(self.docs)
            if mode=='faiss':
                import faiss
                matrix=np.ascontiguousarray(self.vectors.toarray(),dtype=np.float32)
                faiss.normalize_L2(matrix)
                self.index=faiss.IndexFlatIP(matrix.shape[1]); self.index.add(matrix)
        else: raise ValueError('mode phải là dense, faiss hoặc tfidf')
    def graph(self,ids):
        if not os.getenv('NEO4J_URI'): return [],'not_configured'
        try:
            from neo4j import GraphDatabase
            with GraphDatabase.driver(os.environ['NEO4J_URI'],auth=(os.getenv('NEO4J_USER','neo4j'),os.environ['NEO4J_PASSWORD'])) as driver:
                with driver.session(database=os.getenv('NEO4J_DATABASE','neo4j')) as s:
                    rows=s.run('MATCH (a:MASDemoConcept)-[r:MAS_EVIDENCE]->(b:MASDemoConcept) WHERE r.evidence_id IN $ids RETURN a.name AS subject, r.kind AS relation, b.name AS object, r.source AS source, r.evidence_id AS id',ids=ids)
                    result=[dict(r) for r in rows]
            return result,'ok' if result else 'no_matching_graph_evidence'
        except Exception as exc: return [],f'error:{type(exc).__name__}'
    def run(self,request_id,question,k=3):
        if self.mode=='dense':
            q=self.encoder.encode([question],normalize_embeddings=True); scores=(self.vectors@q.T).ravel(); cutoff=.30
        elif self.mode=='faiss':
            import faiss
            q=np.ascontiguousarray(self.encoder.transform([question]).toarray(),dtype=np.float32)
            faiss.normalize_L2(q); dist,ids=self.index.search(q,len(self.docs))
            scores=np.zeros(len(self.docs)); scores[ids[0]]=dist[0]; cutoff=.10
        else:
            q=self.encoder.transform([question]); scores=cosine_similarity(q,self.vectors).ravel(); cutoff=.10
        order=np.argsort(-scores)[:k]
        docs=[{**self.docs[i],'similarity':float(scores[i])} for i in order if scores[i]>=cutoff]
        graph,status=self.graph([d['id'] for d in docs]); payload={'retrieval_mode':self.mode,'graph_status':status,'graph':graph}
        return Message(request_id,'KGRAGAgent','ok' if status=='ok' and docs else 'partial',payload,docs)
