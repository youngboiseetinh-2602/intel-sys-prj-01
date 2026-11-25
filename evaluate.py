from mas import CoordinatorAgent
from train_model import ROOT
from statistics import mean
import json

def evaluate(coordinator):
    cases=[('Tiền sử gia đình là yếu tố nguy cơ của tiểu đường type 2?',{'E1'}),
           ('Tiền tiểu đường làm tăng nguy cơ gì?',{'E2'}),
           ('Xét nghiệm máu để chẩn đoán tiểu đường?',{'E4'}),
           ('Tiểu đường type 2 có thể dẫn đến bệnh thận?',{'E5'})]
    result=[]
    for q,expected in cases:
        r=coordinator.run(None,q); retrieved={x['id'] for x in r['report'].get('sources',[])}
        result.append({'question':q,'expected':sorted(expected),'retrieved':sorted(retrieved),
            'hit_at_3':bool(expected&retrieved),'recall_at_3':len(expected&retrieved)/len(expected),
            'precision_at_3':len(expected&retrieved)/3,'status':r['status'],'latency_ms':r['latency_ms']})
    bad=coordinator.run({'Age':-1},'demo validation')
    stages=[x['agent'] for x in bad['trace']]
    summary={'retrieval_cases':result,'hit_rate_at_3':mean(x['hit_at_3'] for x in result),
        'mean_recall_at_3':mean(x['recall_at_3'] for x in result), 'mean_precision_at_3':mean(x['precision_at_3'] for x in result),
        'mean_latency_ms':mean(x['latency_ms'] for x in result),
        'validation_stops_prediction':bad['status']=='error' and 'DLPredictionAgent' not in stages,
        'limitations':'4 câu tự xây dựng trên corpus demo; cần test độc lập, chuyên gia đánh giá đúng/sai câu sinh và kiểm tra nguồn.'}
    return summary
