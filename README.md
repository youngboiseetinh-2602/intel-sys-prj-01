# Đường An — Diabetes Research Web

Website tiếng Việt được xây từ `BT_web_ready.zip`, tích hợp trực tiếp FastAPI, model PyTorch và hệ thống agent trong gói. Giao diện tương thích điện thoại, hiển thị điểm và nhãn mô hình, nguồn tri thức, tiến trình agent, tải báo cáo JSON và tra cứu không cần nhập hồ sơ. Không lưu hồ sơ trên trình duyệt.

## Chạy website

```sh
docker build -t duong-an .
docker run --rm -p 8000:8000 duong-an
```

Mở **http://localhost:8000**. Hoặc dùng Python 3.11:

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-runtime.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Chạy từ thư mục gốc repo. Không cần train lại. TF-IDF hoạt động offline; Neo4j và Ollama là tùy chọn. `.env.example` chỉ minh họa biến môi trường; ứng dụng đọc biến từ tiến trình, không tự tải file `.env`.

## Deploy giao diện lên Vercel

Repo có `vercel.json` để xuất giao diện từ `diabetes-ai-site/` vào `dist/`, giữ đúng các URL `/static/styles.css` và `/static/app.js`. Không xuất dữ liệu huấn luyện hoặc mã Python ra website tĩnh.

Trong Vercel → Project → Settings → Build and Deployment:

- Root Directory: để trống (gốc repository).
- Framework Preset: Other.
- Build Command: `node tools/build-vercel.mjs` (đã khai báo trong `vercel.json`).
- Output Directory: `dist` (đã khai báo trong `vercel.json`).

Sau đó deploy lại commit mới nhất của nhánh `main`. Kiểm tra URL Production trong mục Domains; URL chứa `-git-main-` có thể yêu cầu đăng nhập do Deployment Protection.

Cấu hình này chỉ deploy giao diện. Các chức năng `/health`, `/model-info`, `/predict`, `/analyze` và `/docs` vẫn cần backend FastAPI. Muốn chạy toàn bộ ứng dụng, deploy Docker theo hướng dẫn ở trên trên dịch vụ hỗ trợ container, rồi cấu hình proxy API từ Vercel tới backend. Chưa có URL backend trong repo nên chưa thiết lập proxy; giao diện sẽ báo backend chưa sẵn sàng khi chỉ deploy tĩnh.

Kiểm tra build giao diện tại máy:

```sh
node tools/build-vercel.mjs
```

## Kiểm tra

```sh
python -m pip install 'httpx>=0.27,<1'
python -m unittest discover -s tests -v
node --check diabetes-ai-site/app.js
```

Kiểm tra dùng model thật: API, tài nguyên tĩnh, so sánh điểm PyTorch với pipeline scikit-learn, truy xuất tri thức, câu hỏi không có chứng cứ và từ chối dữ liệu sai. GitHub Actions chạy lại trên Linux bằng dependency đã ghim. Docker cần Docker Engine đang hoạt động. Giao diện dùng Google Fonts và có font hệ thống dự phòng khi offline.

Xác minh tại máy phát triển: 7 kiểm tra tích hợp đều qua; Chrome desktop 1440px và mobile 390px chạy được suy luận, tra cứu và tải JSON, không tràn ngang hoặc có lỗi JavaScript. Môi trường kiểm tra có Torch 2.15.0+cpu và scikit-learn 1.8.0; Docker ghim Torch 2.10.0+cpu theo gói gốc và chưa build trên máy này vì Docker Engine không hoạt động. Neo4j/Ollama chưa được kiểm tra; hệ thống trả trạng thái `partial` trung thực khi các thành phần này chưa cấu hình.

Repo chứa cả frontend và backend Python; GitHub Pages chỉ phục vụ file tĩnh nên không chạy được model này. Muốn có URL công khai cần triển khai container trên dịch vụ hỗ trợ Python/Docker. Việc push mã nguồn lên GitHub không tự triển khai website.

Backend chỉ ghi mã request, trạng thái tác tử và thời gian vào `artifacts/audit.jsonl` (được bỏ qua bởi Git); không ghi hồ sơ đầu vào. Đây là bản học tập, chưa có xác thực người dùng. Điểm mô hình chưa hiệu chuẩn và không dùng cho chẩn đoán hay điều trị.

## Tài liệu gói mô hình gốc

Bộ project học tập đã gộp model được huấn luyện trên diabetes.csv, mã nguồn Agent, corpus mẫu, truy xuất TF-IDF, FastAPI và trang demo HTML. Không phải công cụ chẩn đoán hoặc điều trị. Không nhập thông tin bệnh nhân thật.

## 1. Chạy trên Windows / Anaconda Prompt

Giải nén vào thư mục mới (không ghi đè BT cũ), mở Anaconda Prompt và cd vào thư mục BT_web_ready:

```bat
conda create -n diabetes-web python=3.11 -y
conda activate diabetes-web
python -m pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Mở http://127.0.0.1:8000 để chạy trang demo; http://127.0.0.1:8000/docs để thử Swagger. Không cần train lại. API sử dụng PyTorch model và preprocessor trong artifacts/. File diabetes_model.pkl là pipeline scikit-learn tương đương, dùng độc lập với backend nếu cần, chỉ load file tin cậy.

## 2. JupyterLab

Trong Anaconda Prompt khác, kích hoạt cùng môi trường, cd vào thư mục project rồi chạy `jupyter lab`. Mở `01_diabetes_mas.ipynb`, mặc định RETRAIN=False. Nếu huấn luyện lại, phải xuất lại pipeline .pkl, các model đối chứng và báo cáo đánh giá để giữ đồng bộ; không nên dùng chúng như kết quả của lần train mới.

## 3. Tích hợp frontend riêng

- GET /health: kiểm tra model
- GET /model-info: schema, kiến trúc, chỉ số test
- POST /predict: body đúng 8 trường như example_request.json; trả prediction, score, threshold, rule_results, limitations.
- POST /analyze: body {"features": <8 trường hoặc null>, "question": "..."}; trả report, sources, trace, status, latency_ms. `partial` là trạng thái hợp lệ khi thiếu Neo4j hoặc LLM, hoặc thiếu chứng cứ.

Ví dụ JavaScript:

```js
const response = await fetch('http://127.0.0.1:8000/analyze', {
  method: 'POST',
  headers: {'Content-Type':'application/json'},
  body: JSON.stringify({features: formData, question: 'Tiểu đường có yếu tố nguy cơ nào?'})
});
const result = await response.json();
if (!response.ok) throw new Error(JSON.stringify(result));
console.log(result.report, result.trace);
```

Các cổng frontend 3000/5173 trên localhost hoặc 127.0.0.1 đã được phép CORS. Nếu dùng cổng khác, đặt biến CORS_ORIGINS. Trang demo là HTML mới, không phải website cũ (chưa nhận source code cũ). Đây là local demo, chưa có xác thực và bảo mật production.

## 4. Neo4j và RAG

Corpus minh họa 6 đoạn có ID và URL tại knowledge_base/processed/chunks.json. File DB_diabet.cypher và seed_neo4j.py tạo đồ thị mẫu, không phải file Cypher gốc của giảng viên. Dùng database Neo4j riêng. Tại Anaconda Prompt (CMD), sau khi khởi động Neo4j:

```bat
set NEO4J_URI=bolt://localhost:7687
set NEO4J_USER=neo4j
set NEO4J_PASSWORD=YOUR_LOCAL_PASSWORD
set NEO4J_DATABASE=neo4j
python seed_neo4j.py
```

Mặc định truy xuất TF-IDF chạy offline, dùng vector store đã lưu. Nếu cập nhật corpus, chạy `python -m tools.build_vector_store`, và seed lại đồ thị phù hợp. File knowledge.json gốc được giữ để tương thích script huấn luyện đối chứng, không phải corpus chính của API.

Tùy chọn FAISS (chưa kiểm thử thực tế vì môi trường tạo gói không có FAISS):

```bat
python -m pip install -r requirements-faiss.txt
python -m tools.build_vector_store
set RAG_MODE=faiss
```

Tùy chọn dense embeddings: cài requirements-dense.txt, đặt RAG_MODE=dense (cần tải embedding model). LLM local: cài/chạy Ollama, `ollama pull qwen2.5:3b`, rồi `set OLLAMA_MODEL=qwen2.5:3b`. Khởi động lại API trong terminal có các biến môi trường. Chưa kết nối thử Neo4j/Ollama/dense. Khi chưa có LLM, hệ thống chỉ trả lời trích xuất theo mẫu, không phải RAG sinh văn bản đầy đủ. Các nguồn và câu trả lời cần được kiểm tra.

## 5. Model và kiểm thử

- diabetes_model.pkl: pipeline dự đoán gồm tiền xử lý và MLP.
- artifacts/diabetes_model.pt + preprocessor.joblib + metadata.json: PyTorch MLP chính (15-64-32-16-1), test Accuracy 97.09%, Recall 67.01%, F1 80.24%. Điểm chưa hiệu chuẩn, không phải xác suất bệnh lâm sàng.
- artifacts/logistic_regression.joblib và gradient_boosting.joblib: model đối chứng; dùng chung preprocessor.joblib trước khi predict.
- artifacts/rl_q_table.json: Q-learning trên môi trường học giả lập, không điều khiển chăm sóc bệnh nhân.
- knowledge_base/vector_store/rag_tfidf.joblib: vectorizer, matrix, documents đã fit.
- artifacts/history.csv, test_predictions.csv, biểu đồ và báo cáo: kết quả thực nghiệm đã lưu.
- agents/: các agent riêng, mas.py là lớp tương thích import.

Kiểm thử khi đóng gói: HTTP TestClient /, /health, /model-info, /docs, /predict và /analyze đều trả 200 trên input mẫu. Pipeline .pkl và .pt cho cùng nhãn và điểm gần như nhau trên input mẫu. /predict với body rỗng trả 422. /analyze trả partial với 3 nguồn khi chưa cấu hình Neo4j/Ollama. Q-table load được. Chưa chạy browser thật hoặc Windows/Anaconda; chưa kiểm thử FAISS, Neo4j hay Ollama. Không dùng cho y tế thực tế.
