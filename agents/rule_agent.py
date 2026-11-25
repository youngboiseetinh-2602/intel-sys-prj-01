from agents.common import *

class RuleBasedAgent:
    def __init__(self,meta): self.meta=meta
    def run(self,request_id,data,pred):
        flags=[]
        if data['imputed_fields']: flags.append({'id':'R01','reason':'Có giá trị được điền theo median train','fields':data['imputed_fields']})
        for key,v in data['features'].items():
            if key not in self.meta['train_ranges'] or key in data['imputed_fields']: continue
            lo,hi=self.meta['train_ranges'][key]
            if not lo<=v<=hi: flags.append({'id':'R02','reason':'Ngoài khoảng quan sát của tập train','field':key})
        if abs(pred['score']-pred['threshold'])<.05: flags.append({'id':'R03','reason':'Điểm gần ngưỡng phân lớp kỹ thuật'})
        return Message(request_id,'RuleBasedAgent','ok',{'flags':flags,'review_required':bool(flags),'rule_scope':'data/model quality only'},[])
