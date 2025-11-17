from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import uvicorn
import pandas as pd
import numpy as np
import joblib

# sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

app = FastAPI()

# ================================
# CARREGA O DATASET
# ================================
df = pd.read_csv("laranjas_full.csv")  # Coloque seu CSV no repositório

TARGET = "ripeness"

# Remover nulos
df = df.dropna().copy()

# Codificar target
le = LabelEncoder()
df[TARGET] = le.fit_transform(df[TARGET].astype(str))
target_classes = list(le.classes_)

# Separar X e y
X = df.drop(columns=[TARGET])
y = df[TARGET]

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

ct = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ],
    remainder="drop"
)

X_proc = ct.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_proc, y, test_size=0.2, random_state=42, stratify=y
)

# ================================
# TREINAR OS MODELOS
# ================================
nb = GaussianNB()
nb.fit(X_train.toarray() if hasattr(X_train, "toarray") else X_train, y_train)

knn = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
knn.fit(X_train, y_train)

svm = SVC(kernel='linear', probability=True)
svm.fit(X_train, y_train)

# ================================
# FUNÇÃO DE AVALIAÇÃO
# ================================
def avaliar_modelo(model, X_test, y_test):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds).tolist()
    report = classification_report(y_test, preds, output_dict=True)
    return acc, cm, report, preds

# ================================
# ROTA DA API
# ================================
@app.get("/")
def root():
    return {
        "status": "online",
        "modelos": ["Naive Bayes", "KNN(3)", "SVM(kernel linear)"],
        "classes-alvo": target_classes
    }

@app.get("/avaliar")
def avaliar():

    resultados = {}

    # NB
    acc, cm, report, _ = avaliar_modelo(nb, X_test, y_test)
    resultados["NaiveBayes"] = {
        "acuracia": acc,
        "matriz_confusao": cm,
        "relatorio": report
    }

    # KNN
    acc, cm, report, _ = avaliar_modelo(knn, X_test, y_test)
    resultados["KNN"] = {
        "acuracia": acc,
        "matriz_confusao": cm,
        "relatorio": report
    }

    # SVM
    acc, cm, report, _ = avaliar_modelo(svm, X_test, y_test)
    resultados["SVM"] = {
        "acuracia": acc,
        "matriz_confusao": cm,
        "relatorio": report
    }

    return resultados


# ==================================================================
# PARA RODAR LOCALMENTE: uvicorn app:app --reload
# ==================================================================
