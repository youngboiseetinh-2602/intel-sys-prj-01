from agents.common import *
from agents.patient_data_agent import PatientDataAgent
from agents.prediction_agent import DLPredictionAgent
from agents.rule_agent import RuleBasedAgent
from agents.knowledge_agent import KGRAGAgent
from agents.explanation_agent import ExplanationAgent
from agents.monitoring_agent import MonitoringAgent

class CoordinatorAgent:
    def __init__(self,artifacts=ROOT/'artifacts',mode='tfidf'):
        self.data=PatientDataAgent(); self.dl=DLPredictionAgent(artifacts); self.rule=RuleBasedAgent(self.dl.meta)
        self.kg=KGRAGAgent(mode); self.exp=ExplanationAgent(); self.monitor=MonitoringAgent(Path(artifacts)/'audit.jsonl')
    def run(self,features=None,question='Tiểu đường có những yếu tố nguy cơ nào?'):
        rid=uuid.uuid4().hex; trace=[]; messages=[]; start=time.perf_counter()
        def call(agent,*args):
            t=time.perf_counter()
            try: msg=agent.run(rid,*args)
            except Exception as exc: msg=Message(rid,type(agent).__name__,'error',{'error_type':type(exc).__name__},[])
            trace.append({'agent':msg.agent,'status':msg.status,'version':msg.version,'duration_ms':round((time.perf_counter()-t)*1000,2)})
            messages.append(asdict(msg)); return msg
        def finish(status,report):
            audit=call(self.monitor,list(trace))
            if audit.status!='ok' and status=='ok': status='partial'
            return {'request_id':rid,'status':status,'report':report,'trace':trace,'messages':messages,'latency_ms':round((time.perf_counter()-start)*1000,2),'limitations':DISCLAIMER}
        if not isinstance(question,str) or len(question)>1000: return finish('error',{'errors':['Câu hỏi phải là chuỗi, tối đa 1000 ký tự']})
        pred={}; rules={}
        if features is not None:
            data=call(self.data,features)
            if data.status!='ok': return finish('error',data.payload)
            p=call(self.dl,data.payload)
            if p.status!='ok': return finish('error',p.payload)
            pred=p.payload; r=call(self.rule,data.payload,pred); rules=r.payload
        else: rules={'note':'Chế độ hỏi tri thức, không chạy model vì không có features'}
        kg=call(self.kg,question or 'Tiểu đường yếu tố nguy cơ'); exp=call(self.exp,pred,rules,kg,question)
        report={**exp.payload,'sources':kg.evidence,'graph':kg.payload,'prediction_available':bool(pred)}
        status='ok' if all(m['status']=='ok' for m in messages) else 'partial'
        return finish(status,report)
