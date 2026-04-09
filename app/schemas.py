from pydantic import BaseModel
from typing import List, Optional

# ───── INPUT ─────
class StudentBehavioralFeature(BaseModel):
    user_id: str
    course_id: str
    completion_rate: float        # % bài DONE / tổng bài
    avg_watched_percent: float    # tb % video đã xem
    time_spent_total: int         # tổng giây học
    active_days_7: int            # số ngày học trong 7 ngày gần nhất
    last_access_gap_days: int     # số ngày không học
    quiz_fail_rate: Optional[float] = 0.0  # tỉ lệ lần quiz không pass
    progress_efficiency: Optional[float] = 1.0  # thực tế / kỳ vọng theo dòng thời gian [0.0–2.0]


class StudentRiskFeature(BaseModel):
    user_id: str
    course_id: str
    lesson_completed_ratio: float
    total_time_spent: int
    quiz_avg: float
    quiz_attempts: int
    code_pass_avg: float
    code_attempts: int
    days_since_last_access: int

class ClusterRequest(BaseModel):
    cluster_type: str
    students: List[dict] # Flexible to accept behavioral or performance features

class RiskPredictionRequest(BaseModel):
    students: List[StudentRiskFeature]

# ───── OUTPUT ─────
class StudentClusterResult(BaseModel):
    user_id: str
    course_id: str
    cluster_id: int
    cluster_label: str            # "Chăm & Tiến độ tốt", "At Risk", ...
    cluster_score: float          # khoảng cách tới centroid (confidence)

class StudentRiskResult(BaseModel):
    user_id: str
    course_id: str
    risk_probability: float
    risk_level: str               # "LOW", "MEDIUM", "HIGH"

class ClusterResponse(BaseModel):
    cluster_type: str
    results: List[StudentClusterResult]
    cluster_summary: dict         # thống kê mỗi nhóm

class RiskPredictionResponse(BaseModel):
    results: List[StudentRiskResult]