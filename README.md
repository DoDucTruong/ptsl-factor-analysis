# Mã nguồn và dữ liệu: Mục 6, Ứng dụng trên dữ liệu thực tế

Báo cáo Phân tích nhân tố, học phần MI4024 Phân tích số liệu. Nhóm 9, lớp 176334.
Người thực hiện phần này: Đỗ Đức Trường, 20237398.

## Chạy

```
pip install -r requirements.txt
python code/phan_tich_18_bien.py
python code/phan_tich_bfi.py
python code/kiem_tra_cheo.py
```

Đã chạy thử với Python 3.11 và 3.13. Kết quả ghi vào thư mục `results/` (tự tạo): các ma trận ở dạng CSV và mọi số dùng trong báo cáo ở dạng JSON.

## Mã nguồn

| File | Nội dung |
|---|---|
| `code/fa_core.py` | Thuật toán cài từ công thức, Chương 9 của Johnson và Wichern: nghiệm PC, MLE, kiểm định số nhân tố, varimax, điểm nhân tố; thêm KMO, Bartlett, phân tích song song, promax, tương quan đa chuỗi, hệ số Tucker |
| `code/bien.py` | 32 biến sở thích: tên cột, câu hỏi gốc, nhãn tiếng Việt |
| `code/phan_tich_18_bien.py` | Bộ sở thích: 884 người, chọn 18 trong 32 biến, sáu nhân tố, 66.0% tổng phương sai |
| `code/phan_tich_bfi.py` | Bộ tính cách: 2432 người, 25 câu, năm nhân tố, 53.7% tổng phương sai |
| `code/kiem_tra_cheo.py` | Kiểm các hàm bằng đẳng thức lý thuyết (20 phép); 3 phép so với scikit-learn tự bỏ qua nếu chưa cài |

## Dữ liệu

| File | Nguồn |
|---|---|
| `data/responses.csv`, `data/columns.csv` | Young People Survey (M. Sabo, Kaggle): https://www.kaggle.com/datasets/miroslavsabo/young-people-survey |
| `data/bfi.csv` | Bộ `bfi`, gói `psychTools` của R: https://search.r-project.org/CRAN/refmans/psychTools/html/bfi.html |
