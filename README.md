# [Tên Dự Án]

> Label Guardian giúp ưu tiên các nhãn đáng nghi để reviewer kiểm tra trước.

## Vấn đề (Problem)

Khi dataset lớn, reviewer phải xem rất nhiều object đúng trước khi gặp lỗi. Việc review toàn bộ dữ liệu tốn thời gian và khó biết nên kiểm tra phần nào trước.

Label Guardian tập trung vào việc sắp xếp các object đáng nghi lên trước để reviewer dùng thời gian hiệu quả hơn.

## Giải pháp (Solution)

Hệ thống dùng một reference detector để tạo thêm bằng chứng cho từng annotation.

Ba phần chính trong MVP là Geometry, Class và Existence. Các score được calibration, tổng hợp và dùng để xếp hạng object theo mức độ đáng nghi.

Reviewer xem các finding trên dashboard và chọn Accept, Reject hoặc Edit. Nhãn gốc không bị tự động ghi đè.

## Target User

Primary: Reviewer kiểm tra chất lượng annotation.

Secondary: Data Lead và ML Engineer cần theo dõi chất lượng nhãn và kết quả sau review.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| AI / QA | Python, YOLO, calibration, ranking |
| Backend | FastAPI |
| Frontend | React / Next.js |
| Database | PostgreSQL / SQLite |
| DevOps | Docker + GitHub Actions |

## Quick Start

```bash
git clone https://github.com/<ORG-CỦA-KHOÁ>/<MÃ-ĐỘI>.git
cd <MÃ-ĐỘI>

cp .env.example .env
pip install -r requirements.txt

uvicorn src.main:app --reload
```

## Project Structure

```text
src/            Source code
tests/          Tests
docs/           Tài liệu
eval/           Kết quả đánh giá
presentation/   File demo và thuyết trình
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | /health | Kiểm tra server |
| POST | /api/v1/chat | Gọi agent |
| POST | /api/v1/analyze | Phân tích dữ liệu |

## Deliverables Checklist

| Hạng mục | Trạng thái |
|---------|------------|
| Source Code | Hoàn thành |
| README.md | Hoàn thành |
| Architecture Diagram | Hoàn thành |
| AI Logs | Hoàn thành |
| Live URL / Deploy | Chưa hoàn thành |
| Video Demo | Chưa hoàn thành |
| Pitch Deck | Chưa hoàn thành |
| Weekly Journal | Hoàn thành |
| Worklog | Hoàn thành |
| Evaluation Evidence | Chưa hoàn thành |

## Team

| Member | Role | Student ID |
|--------|------|------------|
| Trần Tuấn Hoàng 👑 | Leader (Project Management, ML, DevOps) | 2A202602832 |
| Lê Chí Hùng | Member (Computer Vision, Machine Learning) | 2A202602863 |
| Nguyễn Văn Hường | Member (Data Engineering, Computer Vision, ML) | 2A202602743 |
| Nguyễn Văn Đại | Member (Backend, Frontend, Computer Vision, ML) | 2A202602477 |

## License

MIT
