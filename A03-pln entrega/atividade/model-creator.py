from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import spacy
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "dataset_chamados_com_responsavel.csv"

# ETAPA 2 - PREPARAÇÃO DOS DADOS
print("Carregando dataset...")
df = pd.read_csv(CSV_PATH)
df = df.dropna(subset=["texto", "categoria", "responsável"]).copy()

X_raw = df["texto"]
y_categoria = df["categoria"]
y_responsavel = df["responsável"]

# ETAPA 3 - PROCESSAMENTO DE LINGUAGEM NATURAL (PLN)
print("Carregando modelo spaCy...")
nlp = spacy.load("pt_core_news_sm")


def preproc(texto: str) -> str:
    doc = nlp(str(texto))
    tokens = [
        token.lemma_.lower()
        for token in doc
        if not token.is_punct and not token.is_space and token.is_alpha
    ]
    return " ".join(tokens)


print("Processando chamados...")
X_proc = X_raw.apply(preproc)

# ETAPA 4 - DIVISÃO 80/20 E TREINAMENTO COM RANDOM FOREST
X_train, X_test, y_cat_train, y_cat_test, y_resp_train, y_resp_test = train_test_split(
    X_proc,
    y_categoria,
    y_responsavel,
    test_size=0.2,
    random_state=42,
)

vectorizer_inspecao = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
X_train_tfidf = vectorizer_inspecao.fit_transform(X_train)
print("Formato da matriz TF-IDF (treino):", X_train_tfidf.shape)

model_categoria = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), max_features=3000),
    RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
).fit(X_train, y_cat_train)

model_responsavel = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), max_features=3000),
    RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
).fit(X_train, y_resp_train)

# ETAPA 5 - AVALIAÇÃO DOS MODELOS
pred_cat = model_categoria.predict(X_test)
pred_resp = model_responsavel.predict(X_test)

acc_cat = accuracy_score(y_cat_test, pred_cat)
acc_resp = accuracy_score(y_resp_test, pred_resp)

print(f"\nAcurácia - Categoria: {acc_cat:.4f} ({acc_cat * 100:.2f}%)")
print(f"Acurácia - Responsável: {acc_resp:.4f} ({acc_resp * 100:.2f}%)")

print("\n=== RELATÓRIO: CATEGORIA ===")
print(classification_report(y_cat_test, pred_cat, zero_division=0))

print("\n=== RELATÓRIO: RESPONSÁVEL ===")
print(classification_report(y_resp_test, pred_resp, zero_division=0))

labels_cat = sorted(y_cat_test.unique())
labels_resp = sorted(y_resp_test.unique())

cm_cat = confusion_matrix(y_cat_test, pred_cat, labels=labels_cat)
cm_resp = confusion_matrix(y_resp_test, pred_resp, labels=labels_resp)

print("\n=== MATRIZ DE CONFUSÃO: CATEGORIA ===")
print(pd.DataFrame(cm_cat, index=labels_cat, columns=labels_cat))

print("\n=== MATRIZ DE CONFUSÃO: RESPONSÁVEL ===")
print(pd.DataFrame(cm_resp, index=labels_resp, columns=labels_resp))


def piores_classes(y_true, y_pred, titulo: str, top_n: int = 3) -> None:
    rel = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    linhas = [
        (classe, dados["f1-score"], int(dados["support"]))
        for classe, dados in rel.items()
        if classe not in ("accuracy", "macro avg", "weighted avg")
    ]
    linhas.sort(key=lambda item: item[1])
    print(f"\nMaior dificuldade ({titulo}):")
    for classe, f1, suporte in linhas[:top_n]:
        print(f"  - {classe}: f1={f1:.2f} (suporte={suporte})")


piores_classes(y_cat_test, pred_cat, "Categoria")
piores_classes(y_resp_test, pred_resp, "Responsável")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ConfusionMatrixDisplay(cm_cat, display_labels=labels_cat).plot(
    ax=axes[0], xticks_rotation=45, colorbar=False
)
axes[0].set_title("Matriz - Categoria")

ConfusionMatrixDisplay(cm_resp, display_labels=labels_resp).plot(
    ax=axes[1], xticks_rotation=45, colorbar=False
)
axes[1].set_title("Matriz - Responsável")

plt.tight_layout()
plt.savefig(BASE_DIR / "matrizes_confusao.png", dpi=150)
print("\nImagem salva em matrizes_confusao.png")

# EXPORTAÇÃO DOS MODELOS
joblib.dump(model_categoria, BASE_DIR / "modelo_triagem_categoria.pkl")
joblib.dump(model_responsavel, BASE_DIR / "modelo_triagem_responsavel.pkl")
print("Modelos salvos com sucesso!")