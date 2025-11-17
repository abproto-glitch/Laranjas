from fastapi import FastAPI
import pandas as pd
import numpy as np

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


# ============================================================
# CARREGAR CSV
# ============================================================
df = pd.read_csv("laranjas_full.csv")

# Duas possíveis colunas alvo
TARGET_MATURITY = "ripeness"
TARGET_QUALITY = "quality"   # <-- AJUSTE caso o nome seja diferente


# ============================================================
# FUNÇÃO AUXILIAR: TREINA E AVALIA MODELO USANDO UMA COLUNA-ALVO
# ============================================================
def treinar_e_avaliar(target_column):

    # Garantir que a coluna existe
    if target_column not in df.columns:
        return {"erro": f"A coluna '{target_column}' não foi encontrada no CSV."}

    dados = df.dropna(subset=[target_column]).copy()

    # Codificar target
    le = LabelEncoder()
    dados[target_column] = le.fit_transform(dados[target_column].astype(str))
    classes = list(le.classes_)

    # Separar features e target
    X = dados.drop(columns=[target_column])
    y = dados[target_column]

    # Identificar colunas
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    # Pré-processador
    ct = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
        ]
    )

    X_proc = ct.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_proc, y, test_size=0.2, random_state=42, stratify=y
    )

    # Modelos
    nb = GaussianNB()
    nb.fit(X_train.toarray() if hasattr(X_train, "toarray") else X_train, y_train)

    knn = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
    knn.fit(X_train, y_train)

    svm = SVC(kernel="linear", probability=True)
    svm.fit(X_train, y_train)

    # Função interna de avaliação
    def avaliar(modelo):
        previsoes = modelo.predict(X_test)
        acuracia = accuracy_score(y_test, previsoes)
        matriz = confusion_matrix(y_test, previsoes).tolist()
        relatorio = classification_report(y_test, previsoes, output_dict=True)
        return acuracia, matriz, relatorio

    return {
        "coluna_alvo": target_column,
        "classes": classes,
        "NaiveBayes": {
            "acuracia": avaliar(nb)[0],
            "matriz_confusao": avaliar(nb)[1],
            "relatorio": avaliar(nb)[2],
        },
        "KNN": {
            "acuracia": avaliar(knn)[0],
            "matriz_confusao": avaliar(knn)[1],
            "relatorio": avaliar(knn)[2],
        },
        "SVM": {
            "acuracia": avaliar(svm)[0],
            "matriz_confusao": avaliar(svm)[1],
            "relatorio": avaliar(svm)[2],
        },
    }


# ============================================================
# ROTA PRINCIPAL
# ============================================================
@app.get("/")
def root():
    return {
        "status": "online",
        "rotas_disponíveis": [
            "/classificar?tipo=maturity",
            "/classificar?tipo=quality"
        ],
        "colunas_do_csv": df.columns.tolist()
    }


# ============================================================
# ROTA PRINCIPAL DE CLASSIFICAÇÃO
# ============================================================
@app.get("/classificar")
def classificar(tipo: str):

    tipo = tipo.lower().strip()

    if tipo == "maturity":
        return treinar_e_avaliar(TARGET_MATURITY)

    elif tipo == "quality":
        return treinar_e_avaliar(TARGET_QUALITY)

    return {
        "erro": "Parâmetro inválido. Use tipo=maturity ou tipo=quality."
    }

