from pathlib import Path
import json, copy, hashlib
import numpy as np
import pandas as pd
import joblib
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import sklearn
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, average_precision_score)

ROOT = Path(__file__).resolve().parent
FEATURES = ['gender','age','hypertension','heart_disease','smoking_history','bmi','HbA1c_level','blood_glucose_level']
NUMERIC = ['age','hypertension','heart_disease','bmi','HbA1c_level','blood_glucose_level']
CATEGORICAL = ['gender','smoking_history']
CATEGORIES = {'gender':['Female','Male','Other'], 'smoking_history':['No Info','current','ever','former','never','not current']}
TARGET = 'diabetes'
ZERO_MISSING = []

def clean(frame):
    x = frame[FEATURES].copy()
    for key in NUMERIC:
        x[key] = pd.to_numeric(x[key],errors='raise').astype(float)
    if not np.isfinite(x[NUMERIC].to_numpy()).all() or (x[NUMERIC]<0).any().any():
        raise ValueError('Numeric features must be finite and nonnegative')
    for key in ['hypertension','heart_disease']:
        if not x[key].isin([0,1]).all(): raise ValueError(f'{key} must be 0 or 1')
    for key in CATEGORICAL:
        if not x[key].isin(CATEGORIES[key]).all(): raise ValueError(f'Unknown category: {key}')
    return x

class DiabetesNet(nn.Module):
    def __init__(self,input_dim=15):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_dim,64), nn.ReLU(), nn.Dropout(.2),
                                    nn.Linear(64,32), nn.ReLU(), nn.Dropout(.2),
                                    nn.Linear(32,16), nn.ReLU(), nn.Linear(16,1))
    def forward(self,x):
        return self.layers(x).squeeze(-1)

def train(csv_path=ROOT/'diabetes.csv', out=ROOT/'artifacts', epochs=40, patience=8, seed=42):
    csv_path, out = Path(csv_path), Path(out)
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(1)
    df = pd.read_csv(csv_path); df.columns = df.columns.str.strip()
    missing = set(FEATURES+[TARGET])-set(df.columns)
    if missing: raise ValueError(f'Thiếu cột: {sorted(missing)}. Kiểm tra schema CSV trước khi sửa.')
    raw_count=len(df)
    df = df[FEATURES+[TARGET]].drop_duplicates().reset_index(drop=True)
    if not df[TARGET].isin([0,1]).all(): raise ValueError('diabetes must be 0 or 1')
    x, y = clean(df), df[TARGET].astype(int)
    groups=x.groupby(FEATURES,sort=False,dropna=False).ngroup()
    strata=y.groupby(groups).max()
    g_train,g_tmp=train_test_split(strata.index.to_numpy(),test_size=.30,stratify=strata,random_state=seed)
    g_val,g_test=train_test_split(g_tmp,test_size=.5,stratify=strata.loc[g_tmp],random_state=seed)
    assert not(set(g_train)&set(g_val) or set(g_train)&set(g_test) or set(g_val)&set(g_test))
    tr,va,te=groups.isin(g_train),groups.isin(g_val),groups.isin(g_test)
    x_train,x_val,x_test=x[tr],x[va],x[te]
    y_train,y_val,y_test=y[tr],y[va],y[te]
    prep=ColumnTransformer([('num',StandardScaler(),NUMERIC),('cat',OneHotEncoder(categories=[CATEGORIES[k] for k in CATEGORICAL],handle_unknown='error',sparse_output=False),CATEGORICAL)])
    a=prep.fit_transform(x_train); b=prep.transform(x_val); c=prep.transform(x_test)
    def tensor(a): return torch.tensor(np.asarray(a),dtype=torch.float32)
    loader=DataLoader(TensorDataset(tensor(a),tensor(y_train)),batch_size=512,shuffle=True,
                      generator=torch.Generator().manual_seed(seed))
    model=DiabetesNet(a.shape[1]); loss_fn=nn.BCEWithLogitsLoss(); opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-4)
    vb,vy=tensor(b),tensor(y_val)
    history=[]; best_loss=float('inf'); best_state=None; stale=0
    for epoch in range(1,epochs+1):
        model.train(); total=0.0
        for xb,yb in loader:
            opt.zero_grad(); loss=loss_fn(model(xb),yb); loss.backward(); opt.step(); total+=loss.item()*len(xb)
        model.eval()
        with torch.no_grad(): val_loss=loss_fn(model(vb),vy).item()
        history.append({'epoch':epoch,'train_loss':total/len(a),'val_loss':val_loss})
        print(f'Epoch {epoch}: train={total/len(a):.5f} val={val_loss:.5f}',flush=True)
        if val_loss < best_loss-1e-6:
            best_loss=val_loss; best_state=copy.deepcopy(model.state_dict()); stale=0; best_epoch=epoch
        else:
            stale+=1
            if stale>=patience: break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad(): scores=torch.sigmoid(model(tensor(c))).numpy()
    threshold=.5; pred=(scores>=threshold).astype(int)
    metrics={'accuracy':accuracy_score(y_test,pred),'precision':precision_score(y_test,pred,zero_division=0),
             'recall':recall_score(y_test,pred,zero_division=0),'f1':f1_score(y_test,pred,zero_division=0),
             'roc_auc':roc_auc_score(y_test,scores),'average_precision':average_precision_score(y_test,scores),
             'confusion_matrix':confusion_matrix(y_test,pred,labels=[0,1]).tolist()}
    meta={'model_version':'diabetes_mlp_csv_v3','features':FEATURES,'target':TARGET,'architecture':[int(a.shape[1]),64,32,16,1],'input_dim':int(a.shape[1]),'encoded_features':prep.get_feature_names_out().tolist(),
          'threshold':threshold,'threshold_note':'Ngưỡng phân lớp kỹ thuật, không phải ngưỡng chẩn đoán',
          'dataset':csv_path.name,'sha256':hashlib.sha256(csv_path.read_bytes()).hexdigest(),'seed':seed,
          'split':{'train':len(a),'validation':len(b),'test':len(c)},'class_counts':{str(k):int(v) for k,v in y.value_counts().items()},
          'best_epoch':best_epoch,'metrics':metrics,'train_ranges':{k:[float(x_train[k].min()),float(x_train[k].max())] for k in NUMERIC},
          'preprocessing':'StandardScaler for numeric + OneHotEncoder for categorical, fit on train only; No Info is a category',
          'calibrated':False,'raw_rows':raw_count,'deduplicated_rows':len(df),'conflicting_feature_groups':int((y.groupby(groups).nunique()>1).sum()),'split_class_counts':{name:{str(k):int(v) for k,v in yy.value_counts().items()} for name,yy in [('train',y_train),('validation',y_val),('test',y_test)]},'batch_size':512,'epochs_run':len(history),'sklearn_version':sklearn.__version__,'torch_version':str(torch.__version__),'majority_baseline_accuracy':float((y_test==0).mean())}
    torch.save(model.state_dict(),out/'diabetes_model.pt'); joblib.dump(prep,out/'preprocessor.joblib')
    (out/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(history).to_csv(out/'history.csv',index=False)
    pd.DataFrame({'true':y_test.to_numpy(),'score':scores,'prediction':pred}).to_csv(out/'test_predictions.csv',index=False)
    return meta

if __name__=='__main__': print(json.dumps(train(),ensure_ascii=False,indent=2))
