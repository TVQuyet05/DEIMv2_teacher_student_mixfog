# Triển khai Mean-Teacher trên DEIMv2 kết hợp MixFog

Dự án này tập trung vào việc áp dụng và phát triển phương pháp học bán giám sát (Semi-Supervised Learning) trên kiến trúc **DEIMv2**, mang lại những bước tiến đáng kể cho bài toán phát hiện đối tượng trong điều kiện thời tiết xấu, với các cải tiến cụ thể như sau:

## 1. Triển khai kiến trúc Mean-Teacher trên DEIMv2

- Khung huấn luyện sử dụng cấu trúc **Teacher-Student**:
  - **Mô hình Student** được huấn luyện qua quá trình tính toán loss trực tiếp, có áp dụng mạnh các kỹ thuật augmentation trên dữ liệu đầu vào.
  - **Mô hình Teacher** không cập nhật gradient trực tiếp mà cập nhật trọng số chậm rãi theo trung bình động (Exponential Moving Average - EMA) từ các trọng số của mô hình Student qua từng bước huấn luyện.
- Phương pháp này giúp tạo ra các dự đoán (pseudo-labels) có độ ổn định và chất lượng cao hơn để giám sát mô hình Student trên vùng dữ liệu chưa được gán nhãn.

## 2. Kết hợp kỹ thuật MixFog

- Dự án kết hợp thêm kỹ thuật **MixFog** nhằm nâng cao khả năng thích ứng miền (Domain Adaptation) – chuyển giao tri thức từ tập dữ liệu ảnh chụp trong điều kiện thời tiết rõ ràng (Clear weather) sang ảnh sương mù (Foggy weather).
- Bằng cách thêm MixFog vào pipeline augmentation, mô hình Student bị ép phải học các biểu diễn đặc trưng bất biến, không bị ảnh hưởng bởi mức độ sương mù trên ảnh, trong khi mô hình Teacher vẫn đưa ra dự đoán trên ảnh ít bị nhiễu hơn.

## 3. Kết quả đạt được

- Nhờ sự kết hợp chặt chẽ giữa Mean-Teacher và MixFog trên nền tảng DEIMv2, mô hình cải thiện khả năng phát hiện vật thể vượt trội đặc biệt trong điều kiện sương mù.
- Hiệu năng được minh chứng bằng việc **tăng thêm 2% mAP (50:95)** trên tập dữ liệu đánh giá khó là **Foggy Zurich**, cho thấy sự vững chắc và hiệu quả của phương pháp tiếp cận mới.
