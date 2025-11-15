# README – Personalized Recommender System using Knowledge Graphs + GNN

## 1. Giới thiệu dự án

Dự án xây dựng hệ thống gợi ý phim cá nhân hóa dựa trên **MovieLens 20M** kết hợp **tri thức từ Wikidata** để tạo **Knowledge Graph (KG)**, sau đó huấn luyện mô hình **GNN (LightGCN / NCF+KG)** cho bài toán recommendation. Toàn bộ quy trình được chia thành 10 giai đoạn, trong đó README này tóm tắt chi tiết các giai đoạn **D1 → D7** đã hoàn thành.

---

## 2. Mục tiêu chính

1. Tích hợp MovieLens + Wikidata để tạo đồ thị dị loại User–Movie–{Genre, Director, Actor}.
2. Xuất đồ thị sang PyTorch Geometric để huấn luyện GNN.
3. Xây dựng baseline BPR và mô hình LightGCN làm chuẩn so sánh.
4. Huấn luyện mô hình GNN trên GPU (Kaggle) và đánh giá bằng Recall@10, NDCG@10.

---

## 3. Các giai đoạn đã hoàn thành

# **D1 – Thiết lập môi trường**

**Nền tảng:** Windows 11 + VSCode, Python 3.10, virtual environment.

* Tạo project folder + `.venv`.
* Tạo cấu trúc chuẩn: `data/`, `src/`, `models/`, `results/`, `mlruns/`, `notebooks/`, `reports/`.
* Cài đặt thư viện: numpy, pandas, sklearn, tqdm, jupyterlab, mlflow, networkx.
* Cài PyTorch + PyTorch Geometric CPU.
* Tạo notebook kiểm tra MLflow + GPU.
* MLflow chạy thành công với experiment `D1_env_check`.

**Kết quả quan trọng:**

* Môi trường chuẩn cho toàn bộ pipeline.
* Repo skeleton + requirements.txt.
* MLflow hoạt động đúng.

---

# **D2 – Chuẩn bị MovieLens 20M**

**Nhiệm vụ:** Load MovieLens, chuẩn hóa, tạo Parquet, tách tập train/val/test.

### Công việc chính

1. Tải MovieLens 20M vào `data/raw/ml-20m/`.
2. Chuẩn hóa ID: ánh xạ `userId` → `user_id`, `movieId` → `movie_id` liên tục.
3. Kiểm tra chất lượng dữ liệu: missing, duplicates, phân phối per-user/per-item.
4. Split theo thời gian per-user: train → val → test.
5. Chuẩn bị implicit data + negative sampling cho baseline.

### Artifact tạo ra

* `ratings.parquet`, `movies.parquet`.
* `user_id_map.parquet`, `movie_id_map.parquet`.
* `ratings_train.parquet`, `ratings_val.parquet`, `ratings_test.parquet`.
* `train_bpr.parquet`, `val_raw.parquet`, `test_raw.parquet`.
* MLflow: `D2_prepare_data`, `quality_checks_20m`, `time_split_per_user`, `baseline_data_ready`.

---

# **D3 – Tích hợp Wikidata**

**Nhiệm vụ:** Lấy thông tin genre, director, actor từ Wikidata và ánh xạ vào MovieLens.

### Công việc

1. Fetch dữ liệu Wikidata SPARQL: QID, label, quan hệ P136 (genre), P57 (director), P161 (actor).
2. Map IMDb ID ↔ QID.
3. Tạo bảng entities và relations.
4. Kiểm tra coverage.

### Coverage đạt được

* Genre: **0.9845**
* Director: **0.9906**
* Actor: **0.9198**
* Tỷ lệ phim có đầy đủ thông tin KG: ≥ 0.80

### Artifact

* `wikidata_raw.parquet`
* `entities.parquet`
* `relations.parquet`
* `coverage.json`
* MLflow: `wikidata_fetch_raw`, `wikidata_mapping_entities_relations`, `wikidata_qc`.

---

# **D4 – Xây dựng Knowledge Graph**

**Nhiệm vụ:** Kết hợp MovieLens + Wikidata thành một KG hoàn chỉnh.

### Công việc

1. Làm sạch và gộp entities, relations.
2. Sinh node (User, Movie, Genre, Director, Actor).
3. Sinh edge tương ứng với các quan hệ: `user-rated-movie`, `movie-has-genre`, `movie-directed-by`, `movie-acted-by`.
4. Tính toán thống kê đồ thị.
5. Xuất đồ thị sang PyTorch Geometric.

### Thống kê đồ thị

* Tổng node: **101,288**
* Tổng cạnh: **342,643**
* Largest weakly connected component: **0.9980**
* Movie coverage ratio ≥ **0.80**

### Artifact

* `vertices.parquet`, `edges.parquet`
* `graph_stats.json`, bảng thống kê node/edge theo loại
* Top 20 movie outdegree
* `graph_pyg.pt`, `nodes_map.parquet`, `edges_map.parquet`, `meta.json`
* `D4_DONE.flag`
* MLflow: `D4_build_kg`, `kg_build`.

---

# **D5 – Data Splitting & Baseline BPR**

**Nhiệm vụ:** Chuẩn bị dữ liệu implicit + huấn luyện baseline BPR.

### Công việc

1. Negative sampling chuẩn cho implicit.
2. Train mô hình BPR (implicit.BPR) với cấu hình:

   * factors=64, lr=0.05, reg=0.01, iter=50, k=10.
3. Đánh giá trên 138,493 users.

### Kết quả

* Recall@10 = **0.0700**
* NDCG@10 = **0.0541**
* Training time = 72.7s

### Artifact

* `train_bpr.parquet`, `val_raw.parquet`, `test_raw.parquet`
* `baseline_bpr.pkl`
* `baseline_metrics.json`, `D5_summary.json`
* `D5_DONE.flag`
* MLflow: `D5_negative_sampling`, `D5_baseline_bpr`.

---

# **D6 – Chuẩn bị dữ liệu cho GNN (PyG Export)**

**Nhiệm vụ:** Chuẩn hóa id liên tục cho PyG và sinh edge_index.

### Công việc

1. Encode node_id liên tục.
2. Sinh `edge_index` theo chuẩn PyTorch Geometric.
3. Xuất `graph_pyg.pt`, `nodes_map.parquet`, `edges_map.parquet`, `meta.json`.

### Kết quả

* Đồ thị PyG đầy đủ cho training.
* NUM_NODES = ~101k, NUM_EDGES = ~342k.

(Artifacts đã tạo sẵn trong D4, được tái sử dụng ở D7.)

---

# **D7 – Huấn luyện LightGCN trên GPU**

**Nhiệm vụ:** Huấn luyện mô hình LightGCN / NCF+KG và đánh giá.

### Công việc

1. Tải đồ thị từ Kaggle dataset `kg_gnn_d7_artifacts`.
2. Tạo sampler từ `edge_index_ui`.
3. Huấn luyện LightGCN với 2 chế độ:

   * **FAST_MODE**: để smoke-test logic.
   * **STRONG_MODE**: để train thật.
4. Huấn luyện BPR loss + negative sampling.
5. Đánh giá Recall@10 và NDCG@10.

### Kết quả mạnh nhất (NCF + KG)

* Val Recall@10 ≈ **0.3235**
* Test Recall@10 ≈ **0.308**
* Đây là mô hình tốt nhất tính đến hiện tại.

### Artifact quan trọng

* Checkpoint model.
* Output metrics.
* Kaggle dataset chứa toàn bộ edge_index và split.

### Lưu ý kỹ thuật

* Đã phát hiện vấn đề mismatch ID: UI graph chứa ~23k users, trong khi MovieLens có 138k users → một phần user bị out-of-range (kế hoạch sửa ở D4–D5 mở rộng).

---

## 4. Tổng kết

Đến D7, dự án đã có:

* KG hoàn chỉnh với hơn 100k node và 340k cạnh.
* PyTorch Geometric graph đầy đủ.
* Baseline BPR.
* Mô hình GNN mạnh (LightGCN / NCF+KG) đạt Recall@10 > 0.30.

Các giai đoạn tiếp theo (D8–D10) sẽ:

* Tinh chỉnh hyper‑parameters.
* Triển khai giải thích đường đi qua KG.


---

## 5. Cấu trúc thư mục dự án

```
project/
│
├─ data/
│  ├─ raw/
│  ├─ interim/
│  ├─ processed/
│  │   ├─ kg/
│  │   └─ baseline/
│
├─ notebooks/
├─ src/
├─ models/
├─ results/
├─ mlruns/
└─ reports/
```

---

## 6. Hướng dẫn chạy dự án

### 1. Chuẩn bị môi trường (local hoặc Kaggle)

* Python 3.10
* Tạo `.venv` và cài `requirements.txt`
* Khởi động MLflow để theo dõi

### 2. Chạy từng giai đoạn

**D1 – Environment Setup**

* Mở VSCode → bật `.venv`
* Chạy notebook `D1_Setup.ipynb`

**D2 – MovieLens ETL**

* Đặt MovieLens 20M vào `data/raw/ml-20m/`
* Chạy `D2_Prepare_MovieLens.ipynb`
* Tạo Parquet + split

**D3 – Integrate Wikidata**

* Mở `D3_Integrate_Wikidata.ipynb`
* Lấy dữ liệu từ SPARQL
* Tạo `entities.parquet`, `relations.parquet`

**D4 – Build Knowledge Graph**

* Chạy `D4_Build_KG.ipynb`
* Sinh `vertices.parquet`, `edges.parquet`
* Xuất `graph_pyg.pt`

**D5 – Baseline BPR**

* Mở `D5_Baseline_Split.ipynb`
* Tạo implicit data + train baseline BPR

**D6 – PyG Export**

* Kiểm tra lại `graph_pyg.pt`, `nodes_map`, `edges_map`
* Không cần chạy lại nếu đã có từ D4

**D7 – LightGCN / NCF+KG**

* Upload artifact lên Kaggle nếu cần
* Chạy `D7_LightGCN.ipynb` trên GPU
* Kết quả: Recall@10 > 0.30

### 3. Cách train lại mô hình trên Kaggle

1. Tạo dataset trên Kaggle chứa toàn bộ thư mục:

   * `graph_pyg.pt`
   * train/val/test parquet
2. Trong notebook Kaggle, mount dataset:

   ```python
   BASE = "/kaggle/input/kg-gnn-d7-artifacts"
   ```
3. Chạy cell tải edge_index + ánh xạ node
4. Train LightGCN hoặc NCF+KG
5. Lưu checkpoint bằng `torch.save(model.state_dict())`

### 4. Chạy inference

* Load model từ checkpoint
* Load `edge_index_ui`
* Tính embedding z
* Top-K bằng dot-product hoặc score của mô hình

---


