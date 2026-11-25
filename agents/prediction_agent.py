from agents.common import *

class DLPredictionAgent:
    def __init__(self,artifacts=ROOT/'artifacts'):
        artifacts=Path(artifacts)
        self.meta=json.loads((artifacts/'metadata.json').read_text(encoding='utf-8'))
        if self.meta['features']!=FEATURES: raise ValueError('Feature schema mismatch')
        self.prep=joblib.load(artifacts/'preprocessor.joblib') # chỉ load artifact tin cậy do mình train
        self.model=DiabetesNet(self.meta['input_dim']); self.model.load_state_dict(torch.load(artifacts/'diabetes_model.pt',map_location='cpu',weights_only=True)); self.model.eval()
    def run(self,request_id,data):
        frame=clean(pd.DataFrame([data['features']]))
        x=torch.tensor(self.prep.transform(frame),dtype=torch.float32)
        with torch.no_grad(): score=float(torch.sigmoid(self.model(x)).item())
        return Message(request_id,'DLPredictionAgent','ok',{'prediction':int(score>=self.meta['threshold']),
                       'score':score,'threshold':self.meta['threshold'],'calibrated':False},[],self.meta['model_version'])
