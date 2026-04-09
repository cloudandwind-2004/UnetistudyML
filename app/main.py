from fastapi import FastAPI
from app.schemas import (
    ClusterRequest, ClusterResponse, StudentClusterResult,
    RiskPredictionRequest, RiskPredictionResponse, StudentRiskResult
)
from app.clustering import (
    run_kmeans,
    BEHAVIORAL_FEATURES,
    RISK_FEATURES,
)
from app.risk_prediction import risk_predictor
import pandas as pd

app = FastAPI(title="UnetiStudy ML Service", version="1.0.0")


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/cluster", response_model=ClusterResponse)
def cluster_students(request: ClusterRequest):
    # Normalize keys to snake_case if they come from Java (camelCase)
    def normalize_keys(d_list):
        mapping = {
            "completionRate": "completion_rate", "avgWatchedPercent": "avg_watched_percent",
            "timeSpentTotal": "time_spent_total", "activeDays7": "active_days_7",
            "lastAccessGapDays": "last_access_gap_days", "quizAvgScore": "quiz_avg_score",
            "quizFailRate": "quiz_fail_rate", "codingAcRate": "coding_ac_rate",
            "avgRuntimeMs": "avg_runtime_ms", "attemptCount": "attempt_count"
        }
        return [{mapping.get(k, k): v for k, v in d.items()} for d in d_list]

    students_data = normalize_keys(request.students)
    df = pd.DataFrame(students_data)

    # Chọn config theo loại clustering
    config = {
        "BEHAVIORAL": (BEHAVIORAL_FEATURES, 4),
        "RISK": (RISK_FEATURES, 3),
    }

    if request.cluster_type not in config:
        return {"error": "Invalid cluster_type"}

    features, n_clusters = config[request.cluster_type]
    # Labels được gán ĐỘNG bên trong run_kmeans dựa trên centroid thực
    result_df, _ = run_kmeans(df, features, n_clusters, request.cluster_type)

    # Build response
    results = []
    for _, row in result_df.iterrows():
        results.append(StudentClusterResult(
            user_id=row["user_id"],
            course_id=row["course_id"],
            cluster_id=int(row["cluster_id"]),
            cluster_label=row["cluster_label"] or f"Nhóm {row['cluster_id']}",
            cluster_score=float(row["cluster_score"]),
        ))

    # Thống kê tổng quan
    summary = result_df.groupby("cluster_label").size().to_dict()

    return ClusterResponse(
        cluster_type=request.cluster_type,
        results=results,
        cluster_summary=summary,
    )

@app.post("/predict/risk", response_model=RiskPredictionResponse)
def predict_risk(request: RiskPredictionRequest):
    # Normalize keys
    def normalize_risk_keys(d_list):
        mapping = {
            "lessonCompletedRatio": "lesson_completed_ratio", "totalTimeSpent": "total_time_spent",
            "quizAvg": "quiz_avg", "quizAttempts": "quiz_attempts",
            "codePassAvg": "code_pass_avg", "codeAttempts": "code_attempts",
            "daysSinceLastAccess": "days_since_last_access"
        }
        return [{mapping.get(k, k): v for k, v in d.items()} for d in d_list]

    students_data = normalize_risk_keys([s.model_dump() for s in request.students])
    df = pd.DataFrame(students_data)
    
    probs = risk_predictor.predict(df)
    
    results = []
    for i, row in df.iterrows():
        prob = float(probs[i])
        if prob < 0.3:
            level = "LOW"
        elif prob < 0.7:
            level = "MEDIUM"
        else:
            level = "HIGH"
            
        results.append(StudentRiskResult(
            user_id=row["user_id"],
            course_id=row["course_id"],
            risk_probability=prob,
            risk_level=level
        ))
        
    return RiskPredictionResponse(results=results)