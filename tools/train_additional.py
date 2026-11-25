from pathlib import Path
import sys, json, shutil, hashlib
import numpy as np
import pandas as pd
import joblib, torch, sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits
from train_model import FEATURES, TARGET, clean, DiabetesNet
from rl_simulation import train_q_learning

def run(csv, original, out):
    out.mkdir(parents=True, exist_ok=True)
    meta=json.loads((original/'metadata.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(csv.read_bytes()).hexdigest()==meta['sha256']
    df=pd.read_csv(csv)[FEATURES+[TARGET]].drop_duplicates().reset_index(drop=True)
    x,y=clean(df),df[TARGET].astype(int)
    groups=x.groupby(FEATURES,sort=False,dropna=False).ngroup(); strata=y.groupby(groups).max()
    gt,gtemp=train_test_split(strata.index.to_numpy(),test_size=.30,stratify=strata,random_state=42)
    gv,ge=train_test_split(gtemp,test_size=.5,stratify=strata.loc[gtemp],random_state=42)
    tr,te=groups.isin(gt),groups.isin(ge)
    prep=joblib.load(original/'preprocessor.joblib'); a=prep.transform(x[tr]); c=prep.transform(x[te]); yt=y[te]
    assert len(a)==meta['split']['train'] and len(c)==meta['split']['test']
    def metrics(scores):
        p=(scores>=.5).astype(int)
        return dict(accuracy=accuracy_score(yt,p),precision=precision_score(yt,p,zero_division=0),recall=recall_score(yt,p,zero_division=0),f1=f1_score(yt,p,zero_division=0),roc_auc=roc_auc_score(yt,scores),confusion_matrix=confusion_matrix(yt,p,labels=[0,1]).tolist())
    torch.set_num_threads(1); m=DiabetesNet(meta['input_dim']); m.load_state_dict(torch.load(original/'diabetes_model.pt',weights_only=True,map_location='cpu')); m.eval()
    with torch.no_grad(): scores=torch.sigmoid(m(torch.tensor(c,dtype=torch.float32))).numpy()
    results={'MLP':metrics(scores)}
    for key,model in [('logistic_regression',LogisticRegression(max_iter=1000,random_state=42)),('gradient_boosting',HistGradientBoostingClassifier(max_iter=150,learning_rate=.08,max_leaf_nodes=15,random_state=42))]:
        with threadpool_limits(limits=2):
            model.fit(a,y[tr]); scores=model.predict_proba(c)[:,1]
        results[key]=metrics(scores)
        joblib.dump(model,out/(key+'.joblib'))
        reloaded=joblib.load(out/(key+'.joblib')); assert np.allclose(reloaded.predict_proba(c[:5])[:,1],scores[:5])
        print(key,results[key],flush=True)
    for f in ['diabetes_model.pt','preprocessor.joblib','metadata.json','history.csv','training_summary.md']:
        shutil.copy2(original/f,out/f)
    rl=train_q_learning(episodes=1500,seed=42)
    (out/'rl_q_table.json').write_text(json.dumps(rl,ensure_ascii=False,indent=2),encoding='utf-8')
    np.save(out/'rl_q_table.npy',np.array(rl['q_table']))
    docs=json.loads((original.parent/'knowledge.json').read_text(encoding='utf-8'))
    vectorizer=TfidfVectorizer(ngram_range=(1,2)); matrix=vectorizer.fit_transform([d['text'] for d in docs]); joblib.dump({'vectorizer':vectorizer,'matrix':matrix,'documents':docs},out/'rag_tfidf.joblib')
    (out/'model_comparison.json').write_text(json.dumps({'threshold':.5,'test_size':len(c),'sklearn_version':sklearn.__version__,'models':results},indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2)); print('RL',rl,'TFIDF',matrix.shape,flush=True)

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
