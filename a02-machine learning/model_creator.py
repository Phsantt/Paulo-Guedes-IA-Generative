#Etapa 1: importando módulos necessários
import pandas as pd #ferramenta para trabalhar com tabelas 
import joblib #exporta o modelo

#scikit-learn: vamos pegar específicos 
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt 
import seaborn as sns 

#Etapa 2: Criar um dicionário de dados a serem analisados
try:
    print("carregando arquivo'churn_data.csv'...")
    df = pd.read_csv('churn_data.csv') #lê o arquivo 
    print(f"Sucesso! {len(df)} linhas importadas.")

except FileNotFoundError:
    print("Erro: arquivo 'churn_data.csv não foi encontrado.")
    exit()

#Etapa 3: Pré-processamento de dados 
#vamos separar as perguntas das respostas, nesse caso pergunata é:
#X = tudo menos a coluna cancelou, são as pistas que a IA vai olhar
X = df.drop('cancelou', axis=1)
#y = apenas a coluna 'cancelou' . É o que queremos que o modelo aprenda a prever
y = df['cancelou'] 

#Dividindo treino [80%] e teste [20%]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\n Dados divididos de forma estratificada.")

#Etapa 4: treinamento do modelo e prvisão de dados 
modelo_churn = Pipeline ([#Pipeline: agrupa as tarefas em sequência
    ('padronizador',StandardScaler()), #padroniza todos os dados nima escala de 0 a 100
    ('classificador', RandomForestClassifier( #algoritmo de classificação que combina o palpite de várias ávores
        n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=-1
        #n_estimators = quantidade de árvores criadas
        #min_samples_leaf = quantidade de exemplos/testes de ávore
        #ramdom_state = trava o gerador de números aleatórios 
        #n_jobs = diz para máquina que está processando utilizar todos os núcles
    )),
])

#comando fit: treina e ajusta o modelo
#aqui a IA está comparando os dados das perguntas (X) com as respostas(y)
modelo_churn.fit(X_train, y_train)

#comando predict: previsão das informações 
previsoes = modelo_churn.predict(X_test) #prevê se o cliente vai churnar
probabilidades = modelo_churn.predict_proba(X_test)[:,1] #xtrair a probabilidade
#individual de cada cliente cancelar com base nos dados de treino

#Etapa 5: avaliação do modelo 
print("\n###Relatório de performace ###")
print (classification_report(y_test, previsoes))
print(f"ROC AUC: {roc_auc_score(y_test,probabilidades):.3f}")

#Etapa 6: deply (salvando nosso modelo)
joblib.dump(modelo_churn,'modelo_churn_v1.pk1')
print("modelo foi exportado com sucesso")