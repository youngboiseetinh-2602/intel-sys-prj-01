# Kết quả huấn luyện thực tế

- Dataset: diabetes.csv; 100.000 dòng ban đầu, 96.146 sau dedup; 91 nhóm đặc trưng giống nhau khác nhãn được giữ cùng partition.
- Train 67.297, validation 14.417, test 14.432.
- MLP 15–64–32–16–1; 40 epochs, checkpoint tốt nhất epoch 34 (validation loss).
- Threshold 0.5; Accuracy 97.09%, Precision 100.00%, Recall 67.01%, F1 80.24%, ROC-AUC 0.9761, Average Precision 0.8796.
- Confusion matrix: TN 13.159, FP 0, FN 420, TP 853.
- Majority baseline accuracy 91.18%. Precision 100% chỉ trên test này, không đảm bảo trên dữ liệu mới.
- 420/1.273 mẫu dương tính bị bỏ sót. Ngưỡng 0.5 không phải ngưỡng lâm sàng; có thể thử ngưỡng chọn trên validation nếu cần tăng recall, sau đó đánh giá trên test độc lập mới.
- Model phân loại nhãn trong dataset, không dự báo bệnh tương lai; chưa hiệu chuẩn, chưa xác minh nguồn/đơn vị/đối tượng của dataset, chưa có external validation.
- DL agent, validation, điều phối và TF-IDF/template đã chạy thử. Neo4j và LLM chưa cấu hình.
