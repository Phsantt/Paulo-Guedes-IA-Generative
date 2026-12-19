#ETAPA 1: IMPORTAÇÃO DAS BIBLIOTECAS
import pandas as pd #lib para trabalhar com planilhas, tabelas
from sklearn.naive_bayes import MultinomialNB
import spacy #lib para trabalhar com processamento de linguagem natural
import joblib #lib para exportar e importar modelos de machine learning
from sklearn.feature_extraction.text import TfidfVectorizer #tf-idf transforma palavras em numeros
from sklearn.pipeline import make_pipeline #conecta os fluxos do processamento
from sklearn.model_selection import train_test_split #divide os dados em dados de teste e dados de treino
from sklearn.metrics import classification_report #gera um relatorio com o desempenho da classificação do modelo

# ETAPA 2: CARREGAMENTO DO DATASET

print("carregando dataset...")
df = pd.read_csv("dataset_chamados.csv") #le o arquivo de chamados

# ETAPA 3: CARREGAMENTO DO MODELO DE LINGUAGEM DO SPACY
nlp = spacy.load("pt_core_news_sm") #carrega o modelo de linguagem da spacy treinado para entender a lingua portuguesa

# ETAPA 4: PRE-PROCESSAMENTO DE TEXTOS
def preproc(texto):
    doc = nlp(texto)

    return " ".join([
        token.lemma_.lower()
        for token in doc
        if not token.is_punct
    ])
#os computadores estão funcionando!
#token.lema -> o computador

print("processando chamados, pode levar alguns segundos")
df['texto-preproc'] = df['texto'].apply(preproc)

#ETAPA 5: DIVISÃO DOS DADOS DE TREINO E TESTE
X_train, X_test, y_train, y_test = train_test_split(
    df['texto-preproc'],
    df['categoria'],
    test_size=0.2
)
# ETAPA 6: CRIACAO DO PIPELINE DE MACHINE LEARN E TREINAMENTO DO MODELO

model_pipeline = make_pipeline(
    TfidfVectorizer(),
    MultinomialNB()
)

model_pipeline.fit(X_train,y_train)

# ETAPA 7:SALVAMENTO DO MODELO TREINADO

joblib.dump(model_pipeline,"modelo_triagem.pkl")
