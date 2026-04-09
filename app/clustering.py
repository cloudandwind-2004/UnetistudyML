from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd

# ────────────────────────────────────────────────
# NHÓM BEHAVIORAL (Hành vi học tập)
# ────────────────────────────────────────────────
BEHAVIORAL_FEATURES = [
    "completion_rate", "avg_watched_percent",
    "time_spent_total", "active_days_7", "last_access_gap_days",
    "progress_efficiency"   # so sánh với kỳ vọng theo dòng thời gian lớp học
]



# ────────────────────────────────────────────────
# NHÓM RISK (Nguy cơ bỏ học)
# ─────────────────────────────────────────────────
RISK_FEATURES = [
    "last_access_gap_days", "completion_rate",
    "active_days_7", "quiz_fail_rate"
]


def assign_labels_by_centroids(centroids_df: pd.DataFrame, cluster_type: str) -> dict:
    """
    FIX 4: Gán label có nghĩa dựa trên GIÁ TRỊ THỰC của centroid,
    KHÔNG dùng cluster_id tĩnh (cluster 0 ≠ luôn luôn là 'Chăm').

    Cơ chế: tính score cho mỗi centroid theo tiêu chí của từng loại clustering,
    rồi rank để gán label — cluster có score CAO NHẤT nhận label TỐT NHẤT.
    """
    n = len(centroids_df)
    label_map = {}

    if cluster_type == "BEHAVIORAL":
        # Score tổng hợp:
        #   + completion_rate     (hoàn thành bài - quan trọng nhất)
        #   + active_days_7 / 7   (mức độ chuyên cần)
        #   - last_access_gap_days / 30  (bỏ học lâu = xấu)
        #   + progress_efficiency / 2   (vượt/đúng/chậm tiến độ so với thời gian lớp)
        eff = centroids_df["progress_efficiency"] if "progress_efficiency" in centroids_df.columns else 1.0
        score = (
            centroids_df["completion_rate"]
            + centroids_df["active_days_7"] / 7.0
            - centroids_df["last_access_gap_days"] / 30.0
            + eff / 2.0
        )
        # rank() trả về 1=nhỏ nhất ... n=lớn nhất, ascending=False → 1=tốt nhất
        ranked = score.rank(ascending=False, method="first").astype(int)
        label_by_rank = {
            1: "Chăm & Tiến độ tốt",    # score cao nhất
            2: "Chậm nhưng Kiên trì",   # score cao thứ 2
            3: "Học Bù Đột Xuất",       # score thấp thứ 2
        }
        for cluster_id in range(n):
            r = ranked[cluster_id]
            label_map[cluster_id] = label_by_rank.get(r, "Lười học")  # rank thấp nhất = Lười học


    elif cluster_type == "RISK":
        # Score: completion_rate cao + gap thấp + active cao = ÍT RỦI RO NHẤT
        score = (
            centroids_df["completion_rate"]
            - centroids_df["last_access_gap_days"] / 30.0
            + centroids_df["active_days_7"] / 7.0
        )
        ranked = score.rank(ascending=False, method="first").astype(int)
        label_by_rank = {
            1: "On Track",       # đang học tốt
            2: "Need Support",   # học nhưng kết quả kém
            3: "At Risk",        # nguy cơ bỏ học
        }
        for cluster_id in range(n):
            r = ranked[cluster_id]
            label_map[cluster_id] = label_by_rank.get(r, f"Nhóm {cluster_id}")

    return label_map


def run_kmeans(df: pd.DataFrame, features: list, n_clusters: int, cluster_type: str):
    """
    Hàm chính chạy KMeans.
    Trả về DataFrame với thêm cột cluster_id, cluster_label, cluster_score.
    Labels được gán ĐỘNG dựa trên centroid thực — không tĩnh theo cluster_id.
    """
    X = df[features].fillna(0).values

    # Chuẩn hóa dữ liệu (BẮT BUỘC với KMeans)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster_id"] = kmeans.fit_predict(X_scaled)

    # Tính khoảng cách tới centroid → dùng làm "confidence score"
    distances = kmeans.transform(X_scaled)
    df["cluster_score"] = distances[
        np.arange(len(df)), df["cluster_id"]
    ]

    # FIX 4: Chuyển centroid về không gian gốc để phân tích label có nghĩa
    centroids_original = scaler.inverse_transform(kmeans.cluster_centers_)
    centroids_df = pd.DataFrame(centroids_original, columns=features)

    # Gán label dựa trên đặc trưng centroid thực, không theo cluster_id tĩnh
    label_map = assign_labels_by_centroids(centroids_df, cluster_type)
    df["cluster_label"] = df["cluster_id"].map(label_map)

    return df, kmeans