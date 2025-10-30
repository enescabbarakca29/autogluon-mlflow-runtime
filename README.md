# AutoGluon + MLflow + Runtime Update Demo

## Amaç
Bu proje, AutoGluon kullanılarak hem **metin (text)** hem de **sayısal (tabular)** verileri içeren bir sınıflandırma modelinin:
1. Eğitilmesini,
2. MLflow ile deney takibinin yapılmasını,
3. Modele yeni veri geldiğinde çalışma zamanında güncellenmesini (runtime update)  
göstermektedir.

## Kullanılan Teknolojiler
- Python 3.11  
- AutoGluon 1.4.0  
- MLflow 3.5.1  
- Pandas, scikit-learn

## Kurulum ve Çalıştırma
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install autogluon.tabular mlflow pandas scikit-learn joblib
python main.py
mlflow ui --backend-store-uri mlruns --host 127.0.0.1 --port 5000
