# Vietnamese News Classification MLOps: Xây dựng hệ thống phân loại tin tức tiếng Việt và triển khai quy trình MLOps

## Đề xuất đề tài

### A. Mục tiêu

Xây dựng một hệ thống phân loại tin tức tiếng Việt thành 11 danh mục bằng Machine Learning, đồng thời triển khai một quy trình MLOps hoàn chỉnh từ xử lý dữ liệu, huấn luyện mô hình, đánh giá, đóng gói, triển khai API đến giám sát hoạt động sau triển khai.

Hệ thống hướng tới các mục tiêu:

- Thu thập và xử lý bộ dữ liệu tin tức tiếng Việt quy mô lớn.
- Xây dựng mô hình phân loại văn bản sử dụng Multinomial Naive Bayes kết hợp với HashingVectorizer và TF-IDF.
- Huấn luyện mô hình trên dữ liệu quy mô lớn bằng phương pháp học theo batch (`partial_fit`).
- Đánh giá mô hình bằng Accuracy, Precision, Recall, F1-score và Confusion Matrix.
- Lưu trữ mô hình đã huấn luyện dưới dạng artifact để phục vụ triển khai.
- Xây dựng REST API bằng FastAPI để cung cấp chức năng phân loại tin tức.
- Đóng gói ứng dụng bằng Docker.
- Tự động kiểm thử và xây dựng Docker image thông qua GitHub Actions.
- Triển khai API lên Render.
- Sử dụng Prometheus và Grafana để thu thập, truy vấn và trực quan hóa các chỉ số hoạt động của API.
- Xây dựng giao diện người dùng đơn giản bằng Streamlit để tương tác trực tiếp với API.

Đây là đề tài tập trung vào quy trình triển khai và vận hành Machine Learning, không chỉ dừng lại ở việc xây dựng một mô hình có độ chính xác cao.

### B. Framework và cách tích hợp

Hệ thống sử dụng các công nghệ sau:

**1. Data Processing và Machine Learning**

- Python: ngôn ngữ lập trình chính.
- Pandas: đọc, làm sạch và xử lý dữ liệu.
- Scikit-learn: xây dựng pipeline xử lý văn bản và mô hình phân loại.
- HashingVectorizer: chuyển đổi văn bản thành vector đặc trưng với 262.144 chiều.
- TfidfTransformer: chuyển đổi đặc trưng thành biểu diễn TF-IDF.
- Multinomial Naive Bayes: mô hình phân loại chính.
- Joblib: lưu và nạp mô hình đã huấn luyện.

Mô hình sử dụng HashingVectorizer kết hợp với một bước tính IDF thủ công có smoothing và TfidfTransformer. Việc sử dụng `partial_fit` cho phép huấn luyện theo từng batch, giảm yêu cầu bộ nhớ khi xử lý tập dữ liệu lớn.

**2. API và Backend**

- FastAPI: xây dựng REST API phục vụ dự đoán.
- Uvicorn: chạy ứng dụng API.
- Pydantic: kiểm tra dữ liệu đầu vào và định dạng phản hồi.
- Prometheus Client: thu thập các chỉ số giám sát.

API cung cấp các endpoint:

- `/`: thông tin cơ bản của dịch vụ.
- `/health`: kiểm tra trạng thái hoạt động.
- `/predict`: nhận nội dung tin tức và trả về kết quả phân loại.
- `/docs`: giao diện Swagger để kiểm thử API.
- `/metrics`: cung cấp các chỉ số Prometheus, được bảo vệ bằng Bearer Token.

**3. Containerization và CI/CD**

- Docker: đóng gói ứng dụng và các thư viện cần thiết.
- Docker Hub: lưu trữ Docker image.
- GitHub Actions: tự động hóa quy trình kiểm thử và xây dựng.
- GitHub: quản lý mã nguồn và lịch sử thay đổi.
- Render: triển khai API trên môi trường cloud.

GitHub Actions thực hiện kiểm tra mã nguồn, chạy test và xây dựng Docker image. Docker image được publish lên Docker Hub và sử dụng trong quá trình triển khai API.

**4. Monitoring và Visualization**

- Prometheus: thu thập các chỉ số từ API thông qua endpoint `/metrics`.
- Grafana Cloud: truy vấn và trực quan hóa các metrics.
- Bearer Authentication: bảo vệ endpoint metrics bằng token.

Các chỉ số được thu thập bao gồm:

- `http_requests_total`: tổng số HTTP request.
- `http_errors_total`: tổng số HTTP error.
- `http_request_duration_seconds`: phân phối thời gian phản hồi.
- `prediction_requests_total`: tổng số yêu cầu dự đoán.
- `prediction_categories_total`: số lượt dự đoán theo từng danh mục.

**5. User Interface**

- Streamlit: xây dựng giao diện web đơn giản.
- Requests: gửi HTTP request đến API trên Render.

Người dùng nhập nội dung tin tức, giao diện gửi dữ liệu đến API và hiển thị danh mục dự đoán, độ tin cậy cùng phân bố xác suất của 11 danh mục.

### C. Dữ liệu

Sử dụng bộ dữ liệu **Vietnamese News Classification** từ Hugging Face:

Dataset: `NamSyntax/vietnamese-news-classification`

Dữ liệu gồm các bài báo tiếng Việt được phân loại theo 11 danh mục.

Quy mô dữ liệu:

- Dữ liệu ban đầu: 1.348.717 bản ghi.
- Dữ liệu sau làm sạch: 1.344.843 bản ghi.

Phân chia dữ liệu:

| Tập dữ liệu | Số bản ghi |
|---|---:|
| Train | 942.112 |
| Validation | 201.418 |
| Test | 201.313 |
| Tổng | 1.344.843 |

Quy trình xử lý dữ liệu gồm:

1. Tải dữ liệu từ nguồn Hugging Face.
2. Kiểm tra dữ liệu thiếu và dữ liệu không hợp lệ.
3. Làm sạch nội dung văn bản.
4. Chuẩn hóa dữ liệu và nhãn phân loại.
5. Chia dữ liệu thành train, validation và test.
6. Chuyển đổi văn bản thành vector đặc trưng phục vụ huấn luyện.

Dữ liệu được chia thành ba tập riêng biệt để tránh sử dụng tập test trong quá trình lựa chọn mô hình và điều chỉnh tham số.

### D. Mô hình

Mô hình chính được sử dụng là **Multinomial Naive Bayes**, phù hợp với bài toán phân loại văn bản dựa trên đặc trưng TF-IDF.

Pipeline xử lý:

Văn bản đầu vào → HashingVectorizer → IDF Transformation → TF-IDF → Multinomial Naive Bayes → Danh mục dự đoán.

Các thành phần chính:

- HashingVectorizer với `n_features = 262144`.
- IDF được tính thủ công theo cơ chế smoothing.
- TfidfTransformer tạo biểu diễn TF-IDF.
- Multinomial Naive Bayes sử dụng `partial_fit` để học theo batch.
- Mô hình được lưu thành artifact bằng Joblib.

Sau khi huấn luyện, mô hình được đánh giá trên tập test và lưu lại để phục vụ API dự đoán.

### E. Kết quả thực nghiệm

Với bộ dữ liệu sau làm sạch gồm 1.344.843 bản ghi, kết quả đánh giá trên tập test như sau:

| Chỉ số | Kết quả |
|---|---:|
| Accuracy | 78,32% |
| Macro Precision | 78,08% |
| Macro Recall | 73,59% |
| Macro F1-score | 75,00% |
| Weighted F1-score | 78,17% |

Mô hình đạt Accuracy 78,32% và Weighted F1-score 78,17%, cho thấy khả năng phân loại tương đối tốt trên bộ dữ liệu nhiều danh mục.

Macro F1-score đạt 75,00%, phản ánh hiệu suất trung bình giữa các lớp mà không để các lớp có nhiều dữ liệu chi phối quá mức.

Các kết quả được trực quan hóa thông qua:

- Confusion Matrix.
- Normalized Confusion Matrix.
- Biểu đồ F1-score theo từng danh mục.

Những biểu đồ này hỗ trợ xác định các lớp mà mô hình phân loại tốt và những cặp danh mục thường bị nhầm lẫn.

## Thiết kế hệ thống

Luồng xử lý tổng thể:

```text
Hugging Face Dataset
        |
        v
Data Collection
        |
        v
Data Cleaning & Preprocessing
        |
        v
Train / Validation / Test Split
        |
        v
HashingVectorizer + TF-IDF
        |
        v
Multinomial Naive Bayes
        |
        v
Model Evaluation
        |
        v
Model Artifact (Joblib)
        |
        v
FastAPI Prediction Service
        |
        +----------------------+
        |                      |
        v                      v
   Streamlit UI          Prometheus Metrics
        |                      |
        v                      v
   User Prediction         Grafana Dashboard
```

Quy trình triển khai:

```text
Developer
    |
    v
GitHub Repository
    |
    v
GitHub Actions
    |
    +------> Tests
    |
    +------> Docker Build
    |
    v
Docker Hub
    |
    v
Render Deployment
    |
    v
FastAPI Cloud Service
    |
    +------> Streamlit UI
    |
    +------> Prometheus
                  |
                  v
              Grafana
```

## Chạy trên máy cá nhân

Dự án được phát triển trên Windows bằng Visual Studio Code và PowerShell.

Các bước thiết lập môi trường:

```powershell
cd C:\AI\Vietnamese-News-MLOps

python -m venv venv

.\venv\Scripts\Activate.ps1
```

Cài đặt các thư viện:

```powershell
pip install -r requirements-api.txt
```

Chạy API local:

```powershell
uvicorn src.api.main:app --reload
```

Truy cập:

- API: http://127.0.0.1:8000
- Swagger: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

Kiểm thử dự đoán:

```powershell
$body = @{
    text = "Đội tuyển bóng đá Việt Nam giành chiến thắng..."
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri http://127.0.0.1:8000/predict `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

## API

API được xây dựng bằng FastAPI và cung cấp khả năng dự đoán cho các ứng dụng bên ngoài.

| Endpoint | Chức năng |
|---|---|
| GET `/` | Thông tin dịch vụ |
| GET `/health` | Kiểm tra trạng thái API |
| POST `/predict` | Phân loại một nội dung tin tức |
| GET `/docs` | Swagger API Documentation |
| GET `/metrics` | Cung cấp Prometheus metrics |

Ví dụ request:

```json
{
  "text": "Đội tuyển bóng đá Việt Nam giành chiến thắng trong trận đấu..."
}
```

Ví dụ response:

```json
{
  "predicted_class_id": 10,
  "predicted_category": "Thể thao",
  "confidence": 0.923077,
  "probabilities": {
    "Thời sự": 0.001,
    "Pháp luật": 0.002,
    "Thể thao": 0.923077
  }
}
```

Response minh họa đã rút gọn danh sách xác suất; API thực tế trả về xác suất của 11 danh mục.

API được triển khai trên Render:

`https://vietnamese-news-api.onrender.com`

## Docker và CI/CD

Docker được sử dụng để đóng gói API cùng các dependencies cần thiết.

Docker image được xây dựng và kiểm thử trước khi triển khai.

Các bước cơ bản:

```powershell
docker build -t vietnamese-news-api:1.0 .
```

Chạy container:

```powershell
docker run -p 8000:8000 vietnamese-news-api:1.0
```

Quy trình CI/CD sử dụng GitHub Actions:

1. Developer push code lên GitHub.
2. GitHub Actions tự động kích hoạt workflow.
3. Kiểm tra mã nguồn và chạy test.
4. Build Docker image.
5. Publish image lên Docker Hub.
6. Render sử dụng image để triển khai API.

Docker Hub image:

`phamduc0402/vietnamese-news-api:latest`

API đã được triển khai thành công và có trạng thái Live trên Render.

## Giám sát hệ thống

Hệ thống sử dụng Prometheus và Grafana Cloud để giám sát API sau triển khai.

### 1. Prometheus Metrics

API cung cấp endpoint `/metrics` để Prometheus thu thập dữ liệu.

Endpoint được bảo vệ bằng Bearer Token, sử dụng biến môi trường `METRICS_TOKEN` trên Render.

Grafana Cloud được cấu hình scrape endpoint với chu kỳ 60 giây.

### 2. Các chỉ số giám sát

| Metric | Ý nghĩa |
|---|---|
| http_requests_total | Tổng số HTTP request |
| http_errors_total | Tổng số HTTP error |
| http_request_duration_seconds | Thời gian xử lý request |
| prediction_requests_total | Tổng số yêu cầu dự đoán |
| prediction_categories_total | Số lượt dự đoán theo danh mục |

### 3. Grafana Dashboard

Dashboard có tên:

`Vietnamese News MLOps Monitoring`

Các panel được xây dựng:

- Total HTTP Requests.
- HTTP Request Rate.
- HTTP Error Rate.
- Total Prediction Requests.
- Prediction Categories Distribution.
- Average API Response Time.

Dashboard giúp theo dõi mức độ sử dụng API, số lượng yêu cầu dự đoán, phân bố danh mục được dự đoán và hiệu suất phản hồi.

Lưu ý: các metric hiện tại tập trung vào hoạt động API và phân bố dự đoán. Chúng chưa phải hệ thống giám sát Data Drift hoặc chất lượng mô hình dựa trên nhãn thực tế.

## Giao diện người dùng

Ứng dụng Streamlit được xây dựng để người dùng có thể sử dụng hệ thống mà không cần thao tác trực tiếp với Swagger.

Giao diện có một trang chính với các thành phần:

- Ô nhập nội dung tin tức.
- Nút gửi yêu cầu phân loại.
- Hiển thị danh mục dự đoán.
- Hiển thị độ tin cậy.
- Biểu đồ xác suất của 11 danh mục.
- Bảng chi tiết xác suất.
- Xử lý lỗi khi API không phản hồi hoặc trả về dữ liệu không hợp lệ.

UI sử dụng Requests để gọi API Render, vì vậy mô hình vẫn được thực thi ở phía backend thay vì tải lên frontend.

File giao diện:

`ui/app.py`

Dependencies:

`ui/requirements.txt`

Giao diện có thể chạy local bằng:

```powershell
streamlit run ui/app.py
```

## Đánh giá và giới hạn

### Ưu điểm

- Xử lý dữ liệu quy mô lớn với hơn 1,34 triệu bản ghi sau làm sạch.
- Sử dụng mô hình Machine Learning phù hợp với bài toán phân loại văn bản.
- Có quy trình đánh giá trên tập test độc lập.
- API được đóng gói bằng Docker và triển khai trên cloud.
- Có CI/CD thông qua GitHub Actions.
- Có monitoring thông qua Prometheus và Grafana.
- Có giao diện Streamlit để người dùng tương tác trực tiếp.

### Hạn chế

- Multinomial Naive Bayes có khả năng nắm bắt ngữ cảnh và quan hệ ngữ nghĩa phức tạp hạn chế hơn các mô hình ngôn ngữ hiện đại.
- HashingVectorizer không lưu trực tiếp từ điển đặc trưng, gây hạn chế trong việc diễn giải các đặc trưng.
- Độ chính xác phụ thuộc vào chất lượng, độ đa dạng và sự cân bằng của dữ liệu huấn luyện.
- Các chỉ số monitoring hiện tại chủ yếu phản ánh hoạt động dịch vụ, chưa xác định trực tiếp sự suy giảm chất lượng dự đoán theo thời gian.
- Chưa có quy trình tự động phát hiện Data Drift và tái huấn luyện mô hình.
- API và giao diện phụ thuộc vào dịch vụ cloud tương ứng; thời gian phản hồi có thể thay đổi theo trạng thái triển khai và tài nguyên của nền tảng.

### Hướng phát triển

1. Bổ sung DVC để quản lý phiên bản dữ liệu và pipeline xử lý, huấn luyện.
2. Tích hợp MLflow để theo dõi thí nghiệm, tham số và metrics.
3. Xây dựng Model Registry để quản lý phiên bản mô hình.
4. Bổ sung Data Drift Monitoring để phát hiện sự thay đổi phân phối văn bản và dự đoán.
5. Xây dựng cơ chế tái huấn luyện khi có đủ dữ liệu mới và nhãn xác thực.
6. Deploy Streamlit UI lên nền tảng cloud để người dùng truy cập từ Internet.
7. Hoàn thiện dashboard Grafana và bổ sung cảnh báo khi API gặp lỗi hoặc hiệu suất suy giảm.

## Kết luận

Đề tài Vietnamese News Classification MLOps xây dựng một hệ thống phân loại tin tức tiếng Việt có khả năng vận hành thông qua REST API và được triển khai trên môi trường cloud.

Điểm trọng tâm của đề tài không chỉ nằm ở mô hình Multinomial Naive Bayes đạt Accuracy 78,32%, mà còn ở việc tích hợp các thành phần của quy trình MLOps: xử lý dữ liệu quy mô lớn, huấn luyện và đánh giá mô hình, đóng gói Docker, tự động hóa CI/CD, triển khai API và giám sát hệ thống bằng Prometheus và Grafana.

Dự án thể hiện quy trình đưa một mô hình Machine Learning từ môi trường phát triển đến một dịch vụ có thể sử dụng và theo dõi trong thực tế.
