
import streamlit as st
import requests
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

API_URL = "https://vietnamese-news-api.onrender.com/predict"

st.set_page_config(
    page_title="Vietnamese News AI",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        padding: 30px;
        border-radius: 18px;
        background: linear-gradient(120deg, #142d4e, #2563a6);
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 34px;
        margin-bottom: 8px;
    }

    .hero p {
        color: #dceafe;
        font-size: 16px;
        margin-bottom: 0;
    }

    .result-card {
        padding: 24px;
        border-radius: 14px;
        border: 1px solid rgba(128,128,128,0.25);
        margin-top: 15px;
    }

    .category {
        font-size: 30px;
        font-weight: 700;
        color: #16a34a;
        margin: 8px 0;
    }

    .small-label {
        font-size: 13px;
        color: #888;
        font-weight: 600;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>📰 Vietnamese News Classifier</h1>
    <p>
        Hệ thống phân loại tin tức tiếng Việt sử dụng
        Machine Learning và REST API.
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# API STATUS
# ==========================================

with st.container(border=True):
    col1, col2 = st.columns([3, 1])

    with col1:
        st.markdown("**API Endpoint**")
        st.code(API_URL, language=None)

    with col2:
        st.markdown("**Deployment**")
        st.success("Render Cloud")

# ==========================================
# INPUT SECTION
# ==========================================

st.markdown("## ✍️ Nội dung tin tức")

st.caption(
    "Nhập tiêu đề hoặc nội dung bài báo tiếng Việt "
    "để hệ thống xác định danh mục phù hợp."
)

news_text = st.text_area(
    "Nội dung bài báo",
    height=220,
    placeholder=(
        "Ví dụ: Đội tuyển bóng đá Việt Nam vừa giành "
        "chiến thắng trong trận đấu quan trọng..."
    ),
    label_visibility="collapsed"
)

col1, col2 = st.columns([1, 5])

with col1:
    classify = st.button(
        "🔍 Phân loại",
        type="primary",
        use_container_width=True
    )

with col2:
    clear = st.button(
        "Xóa nội dung",
        use_container_width=True
    )

if clear:
    st.rerun()

# ==========================================
# CLASSIFICATION
# ==========================================

if classify:

    if not news_text.strip():
        st.warning("Vui lòng nhập nội dung tin tức trước khi phân loại.")

    else:
        try:
            with st.spinner("AI đang phân tích nội dung tin tức..."):

                response = requests.post(
                    API_URL,
                    json={"text": news_text.strip()},
                    timeout=90
                )

            if response.status_code == 200:

                result = response.json()

                category = result["predicted_category"]
                confidence = float(result["confidence"])
                probabilities = result["probabilities"]

                st.success("Phân loại tin tức thành công!")

                # Result
                st.markdown("## 🎯 Kết quả phân loại")

                with st.container(border=True):

                    st.markdown(
                        '<div class="small-label">DANH MỤC DỰ ĐOÁN</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f'<div class="category">{category}</div>',
                        unsafe_allow_html=True
                    )

                    st.progress(
                        min(max(confidence, 0.0), 1.0),
                        text=f"Độ tin cậy: {confidence * 100:.2f}%"
                    )

                    st.caption(
                        f"Class ID: {result.get('predicted_class_id', 'N/A')}"
                    )

                # Probability distribution
                st.markdown("## 📊 Phân bố xác suất")

                df = pd.DataFrame({
                    "Danh mục": list(probabilities.keys()),
                    "Xác suất (%)": [
                        float(v) * 100
                        for v in probabilities.values()
                    ]
                })

                df = df.sort_values(
                    "Xác suất (%)",
                    ascending=True
                )

                st.bar_chart(
                    df.set_index("Danh mục"),
                    horizontal=True
                )

                with st.expander("Xem bảng xác suất chi tiết"):
                    detail_df = df.sort_values(
                        "Xác suất (%)",
                        ascending=False
                    ).copy()

                    detail_df["Xác suất (%)"] = (
                        detail_df["Xác suất (%)"]
                        .map(lambda x: f"{x:.4f}%")
                    )

                    st.dataframe(
                        detail_df,
                        use_container_width=True,
                        hide_index=True
                    )

            else:
                st.error(
                    f"API trả về lỗi HTTP {response.status_code}"
                )
                st.code(response.text)

        except requests.exceptions.Timeout:
            st.error(
                "API phản hồi quá lâu. "
                "Render có thể đang khởi động lại dịch vụ. "
                "Vui lòng thử lại."
            )

        except requests.exceptions.ConnectionError:
            st.error(
                "Không thể kết nối đến API. "
                "Hãy kiểm tra kết nối Internet hoặc trạng thái Render."
            )

        except (KeyError, ValueError, TypeError) as e:
            st.error(f"Dữ liệu API trả về không đúng định dạng: {e}")

        except requests.exceptions.RequestException as e:
            st.error(f"Lỗi kết nối API: {e}")

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="text-align:center; color:gray; padding:12px;">
    <b>Vietnamese News Classification MLOps</b><br>
    Powered by FastAPI · Scikit-learn · Streamlit · Render
</div>
""", unsafe_allow_html=True)
