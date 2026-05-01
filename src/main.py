import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# CREATE OUTPUT FOLDER
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# LOAD DATA
df = pd.read_csv("data/transactions.csv")

print("DATA PREVIEW:\n", df.head())

# -----------------------------
# VISUALIZATION (EDA)
# -----------------------------
plt.figure()
sns.countplot(x='is_fraud', data=df)
plt.title("Fraud vs Non-Fraud")
plt.savefig("outputs/fraud_distribution.png")
plt.close()

# -----------------------------
# FEATURES
# -----------------------------
X = df[['amount','time']]
y = df['is_fraud']

# HANDLE IMBALANCE
sm = SMOTE(k_neighbors=1)
X_res, y_res = sm.fit_resample(X, y)

# -----------------------------
# SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2)

# -----------------------------
# MODEL
# -----------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# -----------------------------
# PREDICT
# -----------------------------
y_pred = model.predict(X_test)

print("\nREPORT:\n", classification_report(y_test, y_pred))

# -----------------------------
# CONFUSION MATRIX
# -----------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.savefig("outputs/confusion_matrix.png")
plt.close()

# -----------------------------
# FEATURE IMPORTANCE (simple)
# -----------------------------
importance = model.coef_[0]

plt.figure()
plt.bar(['amount','time'], importance)
plt.title("Feature Importance")
plt.savefig("outputs/feature_importance.png")
plt.close()

print("\nPROJECT COMPLETED 🚀")