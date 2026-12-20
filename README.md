# Vietnamese News Classification MLOps

An end-to-end MLOps project for large-scale Vietnamese news classification using traditional machine learning, FastAPI, Docker, and Docker Compose.

## 1. Project Overview

This project builds a machine learning pipeline to classify Vietnamese news articles into 11 categories. It covers dataset preparation, data validation, model training, evaluation, API development, and containerized deployment.

**Selected model:** Multinomial Naive Bayes

**Dataset:** [NamSyntax/vietnamese-news-classification](https://huggingface.co/datasets/NamSyntax/vietnamese-news-classification)

**Dataset size:** 1,348,717 original samples

**Number of classes:** 11

## 2. News Categories

1. Thời sự (Current Affairs)
2. Thế giới (World)
3. Kinh doanh (Business)
4. Khoa học - Công nghệ (Science & Technology)
5. Bất động sản (Real Estate)
6. Sức khỏe (Health)
7. Thể thao (Sports)
8. Giải trí (Entertainment)
9. Pháp luật (Law)
10. Giáo dục (Education)
11. Đời sống (Lifestyle)

## 3. Dataset Preparation

The original dataset was divided into three subsets using stratified sampling:

| Split | Samples |
|---|---:|
| Training | 942,112 |
| Validation | 201,418 |
| Test | 201,313 |
| **Total** | **1,344,843** |

Data preprocessing includes:
- Dataset inspection and validation.
- Duplicate detection and removal.
- Label distribution analysis.
- Data leakage verification.

The dataset files are not included in this repository.

## 4. Model Development

The project evaluates multiple traditional machine learning approaches:

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine
- SGD-based classifiers

For large-scale training, the pipeline uses HashingVectorizer with 262,144 features, followed by IDF weighting.

Multinomial Naive Bayes was selected based on validation performance.

## 5. Evaluation Results

Final test-set performance of the selected model:

| Metric | Result |
|---|---:|
| Accuracy | 78.32% |
| Macro Precision | 78.08% |
| Macro Recall | 73.59% |
| Macro F1-score | 75.00% |
| Weighted F1-score | 78.17% |

### Evaluation Visualizations

**Confusion Matrix**

![Confusion Matrix](reports/full_scale/figures/confusion_matrix.png)

**Normalized Confusion Matrix**

![Normalized Confusion Matrix](reports/full_scale/figures/confusion_matrix_normalized.png)

**Per-class F1-score**

![Class F1 Scores](reports/full_scale/figures/class_f1_scores.png)

Additional evaluation reports are available in `reports/`.

## 6. API Deployment

The project provides a REST API built with FastAPI.

### Run with Docker Compose

Requirements:
- Docker Desktop
- Docker Compose

Build and start the application:

```bash
docker compose up -d --build
```

Check container status:

```bash
docker compose ps
```

View application logs:

```bash
docker compose logs -f
```

Stop the application:

```bash
docker compose down
```

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health check |
| POST | `/predict` | News classification |

Swagger documentation:

`http://localhost:8000/docs`

### Prediction Example

Request:

```json
{
  "text": "Đội tuyển bóng đá Việt Nam giành chiến thắng trong trận chung kết."
}
```

Example response:

```json
{
  "predicted_class_id": 6,
  "predicted_category": "Thể thao",
  "confidence": 0.999791
}
```

