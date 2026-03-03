# 💳 Credit Card Fraud Detection

## 📌 Project Overview
This project detects fraudulent credit card transactions using Machine Learning.

The dataset is highly imbalanced, so SMOTE is used to balance the data.

---

## 🚀 Features
- Data preprocessing
- SMOTE for imbalance handling
- Random Forest Classifier
- Cross-validation (StratifiedKFold)
- ROC-AUC evaluation
- Streamlit Web App Deployment

---

## 📂 Project Structure

```
fraud_detection_project/
│
├── data/
├── model/
├── train.py
├── app.py
├── requirements.txt
└── README.md
```

---

## 🛠 Installation

```bash
pip install -r requirements.txt
```

---

## ▶️ Run Training

```bash
python train.py
```

---

## 🌐 Run Web App

```bash
streamlit run app.py
```

---

## 📊 Model Used
- Random Forest
- SMOTE for class balancing
- Evaluation using ROC-AUC

---

## 📈 Future Improvements
- Add XGBoost
- Hyperparameter tuning
- SHAP explainability
- Cloud deployment