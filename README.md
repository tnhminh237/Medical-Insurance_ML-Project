# Medical Insurance Cost Prediction

## Cài đặt và chạy ứng dụng

Chạy từ thư mục gốc dự án:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 1. Chạy ứng dụng web Streamlit

- **Windows**: Nhấp đúp [web/CHAY_WEB.bat](web/CHAY_WEB.bat)
- **Hoặc chạy từ Terminal**:

```bash
python -m streamlit run web/app.py --server.address 127.0.0.1 --server.port 8501
```

Truy cập trình duyệt tại `http://127.0.0.1:8501`.

### 2. Chạy kiểm thử tự động

```bash
python -m unittest discover -s web/tests -v
```
