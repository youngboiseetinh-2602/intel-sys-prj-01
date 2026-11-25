from agents.common import *

class MonitoringAgent:
    def __init__(self,path=ROOT/'artifacts'/'audit.jsonl'): self.path=Path(path)
    def run(self,request_id,trace):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        record={'request_id':request_id,'time_utc':datetime.now(timezone.utc).isoformat(),'trace':trace}
        with self.path.open('a',encoding='utf-8') as f: f.write(json.dumps(record,ensure_ascii=False)+'\n')
        return Message(request_id,'MonitoringAgent','ok',record,[])
