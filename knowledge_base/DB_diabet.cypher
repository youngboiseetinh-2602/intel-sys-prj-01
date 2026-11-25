// Demo schema; does not delete existing graph.

MERGE (a:MASDemoConcept {name:"Tiểu đường type 2"})
MERGE (b:MASDemoConcept {name:"Tiền sử gia đình"})
MERGE (a)-[r:MAS_EVIDENCE {evidence_id:"E1"}]->(b)
SET r.kind="HAS_RISK_FACTOR", r.source="https://www.niddk.nih.gov/health-information/professionals/clinical-tools-patient-management/diabetes/game-plan-preventing-type-2-diabetes/prediabetes-screening-how-why/risk-factors-diabetes", r.text="Tiền sử gia đình mắc tiểu đường là một yếu tố nguy cơ của tiểu đường type 2.";

MERGE (a:MASDemoConcept {name:"Tiểu đường type 2"})
MERGE (b:MASDemoConcept {name:"Tiền tiểu đường"})
MERGE (a)-[r:MAS_EVIDENCE {evidence_id:"E2"}]->(b)
SET r.kind="HAS_RISK_FACTOR", r.source="https://www.cdc.gov/diabetes/risk-factors/", r.text="Tiền tiểu đường làm tăng nguy cơ phát triển tiểu đường type 2.";

MERGE (a:MASDemoConcept {name:"Tiểu đường type 2"})
MERGE (b:MASDemoConcept {name:"Có thể không nhận thấy triệu chứng"})
MERGE (a)-[r:MAS_EVIDENCE {evidence_id:"E3"}]->(b)
SET r.kind="HAS_SYMPTOM_PATTERN", r.source="https://www.cdc.gov/diabetes/about/about-type-2-diabetes.html", r.text="Triệu chứng tiểu đường type 2 có thể tiến triển trong nhiều năm mà người bệnh không nhận thấy.";

MERGE (a:MASDemoConcept {name:"Tiểu đường"})
MERGE (b:MASDemoConcept {name:"Xét nghiệm máu"})
MERGE (a)-[r:MAS_EVIDENCE {evidence_id:"E4"}]->(b)
SET r.kind="ASSESSED_BY", r.source="https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis", r.text="Nhân viên y tế sử dụng xét nghiệm máu để đánh giá và chẩn đoán tiểu đường; kết quả mô hình học máy không thay thế xét nghiệm.";

MERGE (a:MASDemoConcept {name:"Tiểu đường type 2"})
MERGE (b:MASDemoConcept {name:"Bệnh thận"})
MERGE (a)-[r:MAS_EVIDENCE {evidence_id:"E5"}]->(b)
SET r.kind="MAY_LEAD_TO", r.source="https://www.cdc.gov/diabetes/about/about-type-2-diabetes.html", r.text="Tiểu đường type 2 có thể dẫn đến các vấn đề sức khỏe nghiêm trọng, bao gồm bệnh thận.";

MERGE (a:MASDemoConcept {name:"Tiểu đường type 2"})
MERGE (b:MASDemoConcept {name:"Tuổi"})
MERGE (a)-[r:MAS_EVIDENCE {evidence_id:"E6"}]->(b)
SET r.kind="HAS_RISK_FACTOR", r.source="https://www.cdc.gov/diabetes/risk-factors/", r.text="Tuổi là một trong những yếu tố liên quan đến nguy cơ tiểu đường type 2.";