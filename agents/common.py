from pathlib import Path
from dataclasses import dataclass, asdict
import json, os, uuid, time, math, re, urllib.request
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from train_model import ROOT, FEATURES, NUMERIC, CATEGORICAL, CATEGORIES, ZERO_MISSING, DiabetesNet, clean

DISCLAIMER='Nguyên mẫu học tập; điểm mô hình chưa hiệu chuẩn, không phải chẩn đoán hay chỉ định điều trị.'

@dataclass
class Message:
    request_id: str
    agent: str
    status: str
    payload: dict
    evidence: list
    version: str='v2'
