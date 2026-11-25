import os
from functools import lru_cache
from typing import Literal
from uuid import uuid4
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from mas import DLPredictionAgent, PatientDataAgent, RuleBasedAgent, CoordinatorAgent, DISCLAIMER

app = FastAPI(title='Diabetes MAS — educational API', version='3.0')
origins = os.getenv('CORS_ORIGINS', 'http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173').split(',')
app.add_middleware(CORSMiddleware, allow_origins=[x.strip() for x in origins if x.strip()], allow_methods=['GET','POST'], allow_headers=['Content-Type'])

class Features(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    gender: Literal['Female','Male','Other']
    age: float = Field(ge=0, le=120)
    hypertension: Literal[0,1]
    heart_disease: Literal[0,1]
    smoking_history: Literal['No Info','current','ever','former','never','not current']
    bmi: float = Field(gt=0)
    HbA1c_level: float = Field(gt=0)
    blood_glucose_level: float = Field(gt=0)

class AnalyzeRequest(BaseModel):
    features: Features | None = None
    question: str = Field(default='Tiểu đường có những yếu tố nguy cơ nào?', max_length=1000)

@lru_cache(maxsize=1)
def predictor():
    return DLPredictionAgent()

@lru_cache(maxsize=1)
def coordinator():
    return CoordinatorAgent(mode=os.getenv('RAG_MODE','tfidf'))

@app.get('/health')
def health():
    p = predictor()
    return {'status':'ok','model_loaded':True,'model_version':p.meta['model_version']}

@app.get('/model-info')
def model_info():
    p = predictor()
    return {k:p.meta[k] for k in ['model_version','features','architecture','threshold','metrics','train_ranges','calibrated']}

@app.post('/predict')
def predict(features: Features):
    rid = uuid4().hex
    data = PatientDataAgent().run(rid, features.model_dump())
    if data.status != 'ok':
        raise HTTPException(status_code=422, detail=data.payload)
    model = predictor()
    pred = model.run(rid, data.payload)
    rules = RuleBasedAgent(model.meta).run(rid, data.payload, pred.payload)
    return {'request_id':rid, **pred.payload,'model_version':pred.version,'rule_results':rules.payload,'limitations':DISCLAIMER}

@app.post('/analyze')
def analyze(req: AnalyzeRequest):
    result = coordinator().run(req.features.model_dump() if req.features else None, req.question)
    if result['status'] == 'error':
        raise HTTPException(status_code=422 if 'errors' in result['report'] else 500, detail=result['report'])
    # Trả báo cáo và trace, bỏ thông điệp nội bộ chứa dữ liệu đầu vào.
    result.pop('messages',None)
    return result

from pathlib import Path
from fastapi.responses import FileResponse
app.mount('/static', StaticFiles(directory=Path(__file__).resolve().parent/'diabetes-ai-site'), name='static')
@app.get("/", include_in_schema=False)
def demo():
    return FileResponse(Path(__file__).resolve().parent/"diabetes-ai-site/index.html")
