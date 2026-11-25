import json, os
from pathlib import Path
from neo4j import GraphDatabase
ROOT=Path(__file__).resolve().parent
QUERY='''MERGE (a:MASDemoConcept {name:$subject})
MERGE (b:MASDemoConcept {name:$object})
MERGE (a)-[r:MAS_EVIDENCE {evidence_id:$id}]->(b)
SET r.kind=$relation, r.source=$source, r.text=$text'''
def seed():
    docs=json.loads((ROOT/'knowledge_base/processed/chunks.json').read_text(encoding='utf-8'))
    with GraphDatabase.driver(os.environ['NEO4J_URI'],auth=(os.getenv('NEO4J_USER','neo4j'),os.environ['NEO4J_PASSWORD'])) as driver:
        driver.verify_connectivity()
        with driver.session(database=os.getenv('NEO4J_DATABASE','neo4j')) as s:
            for d in docs: s.run(QUERY,**d).consume()
            print(s.run('MATCH (:MASDemoConcept)-[r:MAS_EVIDENCE]->(:MASDemoConcept) RETURN count(r) AS total').single()['total'],'relationships')
if __name__=='__main__': seed()
