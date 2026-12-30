# -*- coding: utf-8 -*-
"""bien.py — Danh sách 32 biến sở thích dùng trong phân tích (tên cột Kaggle, câu hỏi gốc, nhãn tiếng Việt)."""

# ---------------------------------------------------------------------------
# Biến: (tên cột Kaggle, câu hỏi gốc, nhãn tiếng Việt)
# Lưu ý: tên rút gọn của Kaggle đôi khi lệch nghĩa câu gốc
# ("Reading" thực ra là "Poetry reading", "Passive sport" là "Sport and leisure").
# ---------------------------------------------------------------------------
VARS = [
    ('History', 'History', 'Lịch sử'),
    ('Psychology', 'Psychology', 'Tâm lý học'),
    ('Politics', 'Politics', 'Chính trị'),
    ('Mathematics', 'Mathematics', 'Toán học'),
    ('Physics', 'Physics', 'Vật lý'),
    ('Internet', 'Internet', 'Internet'),
    ('PC', 'PC Software, Hardware', 'Máy tính'),
    ('Economy Management', 'Economy, Management', 'Kinh tế – quản lý'),
    ('Biology', 'Biology', 'Sinh học'),
    ('Chemistry', 'Chemistry', 'Hoá học'),
    ('Reading', 'Poetry reading', 'Đọc thơ'),
    ('Geography', 'Geography', 'Địa lý'),
    ('Foreign languages', 'Foreign languages', 'Ngoại ngữ'),
    ('Medicine', 'Medicine', 'Y học'),
    ('Law', 'Law', 'Luật'),
    ('Cars', 'Cars', 'Ô tô'),
    ('Art exhibitions', 'Art', 'Nghệ thuật'),
    ('Religion', 'Religion', 'Tôn giáo'),
    ('Countryside, outdoors', 'Outdoor activities', 'Hoạt động ngoài trời'),
    ('Dancing', 'Dancing', 'Khiêu vũ'),
    ('Musical instruments', 'Playing musical instruments', 'Chơi nhạc cụ'),
    ('Writing', 'Poetry writing', 'Sáng tác thơ'),
    ('Passive sport', 'Sport and leisure activities', 'Thể thao giải trí'),
    ('Active sport', 'Sport at competitive level', 'Thể thao thi đấu'),
    ('Gardening', 'Gardening', 'Làm vườn'),
    ('Celebrities', 'Celebrity lifestyle', 'Đời sống người nổi tiếng'),
    ('Shopping', 'Shopping', 'Mua sắm'),
    ('Science and technology', 'Science and technology', 'Khoa học – công nghệ'),
    ('Theatre', 'Theatre', 'Sân khấu'),
    ('Fun with friends', 'Socializing', 'Giao lưu bạn bè'),
    ('Adrenaline sports', 'Adrenaline sports', 'Thể thao mạo hiểm'),
    ('Pets', 'Pets', 'Thú cưng'),
]
COLS = [v[0] for v in VARS]
VI = {v[0]: v[2] for v in VARS}
ORIG = {v[0]: v[1] for v in VARS}
