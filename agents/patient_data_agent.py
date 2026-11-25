from agents.common import *

class PatientDataAgent:
    def run(self,request_id,raw):
        errors=[]; values={}; missing=[]
        if not isinstance(raw,dict):
            return Message(request_id,'PatientDataAgent','error',{'errors':['features phải là object']},[])
        for key in FEATURES:
            v=raw.get(key)
            if v is None or v=='':
                errors.append(f'Thiếu {key}'); continue
            try:
                if key in CATEGORICAL:
                    if not isinstance(v,str) or v not in CATEGORIES[key]: raise ValueError()
                    values[key]=v; continue
                if isinstance(v,bool): raise ValueError()
                v=float(v)
                if not math.isfinite(v) or v<0: raise ValueError()
                if key in ('hypertension','heart_disease') and v not in (0,1): raise ValueError()
                values[key]=v
            except (ValueError,TypeError): errors.append(f'{key} không hợp lệ')
        if errors: return Message(request_id,'PatientDataAgent','error',{'errors':errors},[])
        return Message(request_id,'PatientDataAgent','ok',{'features':values,'imputed_fields':missing},[])
