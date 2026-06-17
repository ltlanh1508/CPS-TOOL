
# LLM Creative Problem Solver

Đây là công cụ dùng mô hình AI LLM để tạo ý tưởng và giải quyết vấn đề.

## 1. Chức năng chính

Phần mềm thực hiện quy trình:

User Problem → LLM Analysis → Reverse Thinking → Problem-Solving Methods → Solution Ideas → Mathematical Ranking → Final Plan

Các chức năng:

- Nhập vấn đề hoặc mục tiêu cần giải quyết
- Dùng LLM để diễn giải lại vấn đề
- Tạo câu hỏi tư duy ngược
- Phân tích nguyên nhân gốc rễ
- Đề xuất phương pháp giải quyết vấn đề
- Sinh ý tưởng giải pháp
- Chấm điểm từng giải pháp bằng mô hình toán học
- Chọn giải pháp tốt nhất
- Xuất kết quả CSV, TXT, JSON

## 2. Mô hình LLM hỗ trợ

Phần mềm có 3 chế độ:

### Chế độ 1: OpenAI API

Dùng model qua API.

Cài thư viện:

```bash
pip install -r requirements.txt
```

Chạy app:

```bash
streamlit run app.py
```

Sau đó nhập API key trong sidebar.

Có thể thiết lập API key bằng biến môi trường:

```bash
setx OPENAI_API_KEY "your_api_key_here"
```

Sau khi chạy lệnh trên, đóng CMD và mở lại CMD mới.

### Chế độ 2: Ollama Local

Dùng LLM chạy trực tiếp trên máy tính.

Cài Ollama tại:

https://ollama.com/download/windows

Sau khi cài, mở CMD và tải model:

```bash
ollama pull llama3.2
```

Chạy thử:

```bash
ollama run llama3.2
```

Sau đó chạy phần mềm:

```bash
streamlit run app.py
```

Trong sidebar chọn:

Ollama Local

Model:

```bash
llama3.2
```

### Chế độ 3: Fallback Offline

Không cần API, không cần Ollama.

Chế độ này dùng luật có sẵn để tạo kết quả mẫu.

## 3. Mô hình toán học

Mỗi giải pháp được LLM chấm điểm theo 6 tiêu chí:

- Impact: mức độ tác động
- Feasibility: tính khả thi
- Novelty: mức độ sáng tạo
- Cost: chi phí
- Risk: rủi ro
- Time: thời gian triển khai

Công thức:

S_i = 100 × [wI×(I_i/5) + wF×(F_i/5) + wN×(N_i/5) + wC×(1-C_i/5) + wR×(1-R_i/5) + wT×(1-T_i/5)] / Σw

Trong đó:

- S_i là điểm ưu tiên của giải pháp thứ i
- w là trọng số do người dùng điều chỉnh
- Cost, Risk, Time được đảo chiều vì giá trị thấp là tốt hơn

Giải pháp tốt nhất:

Solution* = argmax(S_i)

## 4. Ví dụ đầu vào

Ví dụ 1:

Làm sao để sinh viên học lập trình Python hiệu quả hơn?

Ví dụ 2:

Làm sao để xây dựng một công cụ AI hỗ trợ sinh viên tìm ý tưởng nghiên cứu?

Ví dụ 3:

Làm sao để tăng sự tham gia của sinh viên trong lớp học?

Ví dụ 4:

Làm sao để giảm lỗi khi triển khai phần mềm AI trong trường học?

## 5. Gợi ý dùng trong giảng dạy

Giảng viên có thể dùng công cụ này để:

- Cho sinh viên nhập một vấn đề thực tế
- Yêu cầu sinh viên so sánh các ý tưởng do AI tạo ra
- Điều chỉnh trọng số mô hình toán học
- Chọn giải pháp tốt nhất
- Trình bày kế hoạch triển khai
- Phản biện kết quả của AI

## 6. Lưu ý bảo mật

Không ghi API key trực tiếp vào code.

Nên dùng biến môi trường hoặc nhập trực tiếp trong giao diện khi chạy app.
