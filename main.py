import mlflow
import pandas as pd
from autogluon.tabular import TabularDataset, TabularPredictor
from sklearn.metrics import accuracy_score
import os

# =====================================================
# 0. Yol ve sabitler
# =====================================================
LABEL_COL = "label"
TRAIN_PATH = "data/train.csv"
NEW_DATA_PATH = "data/new_data.csv"
MODEL_DIR_V1 = "model/predictor_v1"
MODEL_DIR_V2 = "model/predictor_v2"

os.makedirs("model", exist_ok=True)
os.makedirs("mlruns", exist_ok=True)

# =====================================================
# 1. MLflow ayarları
# =====================================================
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("autogluon_text_tabular_demo")

# =====================================================
# 2. İlk eğitim (base model)
# =====================================================
train_df = pd.read_csv(TRAIN_PATH)
train_data = TabularDataset(train_df)

with mlflow.start_run(run_name="initial_training") as run:
    print("🚀 İlk eğitim başlıyor...")

    predictor_v1 = TabularPredictor(
        label=LABEL_COL,
        path=MODEL_DIR_V1
    ).fit(
        train_data,
        presets="medium_quality_faster_train",
        verbosity=2
    )

    # Eğitim verisi üstünde tahmin al ve accuracy hesapla
    y_true = train_df[LABEL_COL]
    X_no_label = train_df.drop(columns=[LABEL_COL])
    y_pred = predictor_v1.predict(X_no_label)
    acc_initial = accuracy_score(y_true, y_pred)

    print(f"📊 initial_training accuracy: {acc_initial:.4f}")

    # MLflow log
    mlflow.log_metric("accuracy_initial", acc_initial)
    mlflow.log_param("label_column", LABEL_COL)
    mlflow.log_param("presets", "medium_quality_faster_train")

    # Model dosyalarını artifact olarak kaydet
    mlflow.log_artifacts(MODEL_DIR_V1, artifact_path="predictor_v1_artifact")


# =====================================================
# 3. Runtime update (yeni veriyi de öğrenmiş yeni model)
# =====================================================
print("🔁 Runtime update: yeni veri ile yeniden eğitiliyor...")

new_df = pd.read_csv(NEW_DATA_PATH)

# Eski veri + yeni veri birleştir
combined_df = pd.concat([train_df, new_df], ignore_index=True)
combined_data = TabularDataset(combined_df)

with mlflow.start_run(run_name="runtime_update") as run2:
    predictor_v2 = TabularPredictor(
        label=LABEL_COL,
        path=MODEL_DIR_V2
    ).fit(
        combined_data,
        presets="medium_quality_faster_train",
        verbosity=2
    )

    # birleşik veri üstünde accuracy
    y_true_all = combined_df[LABEL_COL]
    X_all = combined_df.drop(columns=[LABEL_COL])
    y_pred_all = predictor_v2.predict(X_all)
    acc_after_update = accuracy_score(y_true_all, y_pred_all)

    print(f"📊 runtime_update accuracy_after_update: {acc_after_update:.4f}")

    # MLflow'a logla
    mlflow.log_metric("accuracy_after_update", acc_after_update)
    mlflow.log_param("update_strategy", "retrain_on_old_plus_new_data")
    mlflow.log_param("total_rows_after_update", len(combined_df))

    # Güncel modeli artifact olarak kaydet
    mlflow.log_artifacts(MODEL_DIR_V2, artifact_path="predictor_v2_artifact")

print("\n✅ BİTTİ.")
print(" - İlk model klasörü: model/predictor_v1")
print(" - Güncellenmiş model klasörü: model/predictor_v2")
print(" - MLflow kayıtları: mlruns/")
print("MLflow arayüzü için:")
print("mlflow ui --backend-store-uri mlruns --host 127.0.0.1 --port 5000")
