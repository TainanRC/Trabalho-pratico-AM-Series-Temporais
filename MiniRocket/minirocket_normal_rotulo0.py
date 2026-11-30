import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, log_loss
from aeon.transformations.collection.convolution_based import MiniRocket
from sklearn.linear_model import SGDClassifier
from numpy.lib.stride_tricks import sliding_window_view

#Visualização resultados
import matplotlib.pyplot as plt
from seaborn import despine

plt.rcParams['text.usetex'] = True
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams['font.size'] = 10

rng = np.random.default_rng(seed = 2503)
LISTA_DE_SENSORES = ['s1', 's2', 's3', 's4', 's5', 's6', 's7', 's8', 's9']

#%% Carregando os dados e separando conjuntos de treino e teste

def carregar_dados():

    dados = pd.read_csv('/home/labsin/Documentos/Artigo-da-dissertacao-water-research/Base-de-dados/database_completo.csv',
                      delimiter = ',')

    sensores = dados.loc[:, 's1':'s9']
    
    print('Tamanho sensores', len(sensores))
    print('Tamanho dados', len(dados),'/n')
    
    sensores['data_e_hora'] = pd.to_datetime(dados['date'], format = '%Y-%m-%d %H:%M ')
    sensores['rotulo'] = ~((dados.loc[:, 'class_s1':'class_s9'] == 0).all(axis = 1))
    sensores = sensores[sensores.loc[:,'s5']!='Nan']
    sensores.reset_index(drop=True)

    return sensores

def preparar_janelas(sensor, inicio, fim):
    
    sinal = sensores.loc[inicio:fim, sensor].astype(np.float64).to_numpy()
    rotulos = sensores.loc[inicio:fim, 'rotulo'].to_numpy()
    
    janelas = sliding_window_view(sinal, window_shape=72)  # shape (N-71, 72)
    y_janelas = rotulos[71:]  # alinhamento: último ponto de cada janela
    print('Total de exemplos de treinamento:', len(y_janelas))
    print('Número de exemplos positivos de treinamento:', np.sum(y_janelas))
    print('Número de exemplos negativos de treinamneto:',len(y_janelas)-np.sum(y_janelas),'/n')

    return janelas, y_janelas

def fit_classifier(eta0,
                   alpha,
                   janelas_treino, y_janelas_treino,
                   janelas_val, y_janelas_val,
                   tamanho_lote = 1000,
                   paciencia = 10):
    
    classifier = SGDClassifier(
        loss='log_loss',
        learning_rate='constant',
        eta0=eta0,      
        alpha=alpha,           
        random_state=42,
        max_iter=1,
        tol=None
    )
    
    scaler = StandardScaler()
    
    melhor_score = np.inf
    melhor_coef = None
    melhor_intercept = None
    epocas_sem_melhora = 0
    primeiro_lote = True
    
    for epoch in range(100):
        # Permuta todas as janelas de treino (individualmente)
        ordem = rng.permutation(len(janelas_treino))
        janelas_epoca = janelas_treino[ordem]
        y_epoca = y_janelas_treino[ordem]
        
        # Fatie em lotes na ordem permutada
        for inicio in range(0, len(janelas_epoca), tamanho_lote):
            fim = min(inicio + tamanho_lote, len(janelas_epoca))
            X_lote = janelas_epoca[inicio:fim]
            y_lote = y_epoca[inicio:fim]
            
            features = minirocket.transform(X_lote)
            
            if primeiro_lote:
                features = scaler.fit_transform(features)
                classifier.partial_fit(features, y_lote,
                                       classes=np.array([0.0, 1.0]))
                primeiro_lote = False
            else:
                features = scaler.transform(features)
                classifier.partial_fit(features, y_lote)
                
          # --- validação ao final da época ---
        features_val = scaler.transform(minirocket.transform(janelas_val))
        y_val_proba = classifier.predict_proba(features_val)[:, 1]
        score_val = log_loss(y_janelas_val, y_val_proba)
        
        print(f"Época {epoch+1}: Perda logarítmica de validação = {score_val:.4f}")
        
        # --- early stopping ---
        if score_val < melhor_score:
            melhor_score = score_val
            melhor_coef = classifier.coef_.copy()
            melhor_intercept = classifier.intercept_.copy()
            epocas_sem_melhora = 0
        else:
            epocas_sem_melhora += 1
            if epocas_sem_melhora >= paciencia:
                print(f"Early stopping na época {epoch+1}. Melhor perda logarítmica: {melhor_score:.4f}")
                break

    classifier.coef_ = melhor_coef
    classifier.intercept_ = melhor_intercept
    
    print('------')
    
    return classifier, scaler, score_val

def classifier_test(classifier, scaler, janelas_teste, y_janelas_teste):
    
    features_teste = minirocket.transform(janelas_teste)
    features_teste = scaler.transform(features_teste)
    
    y_scores = classifier.predict_proba(features_teste)[:, 1]
    
    RocCurveDisplay.from_predictions(
        y_janelas_teste,
        y_scores,
        plot_chance_level=True,
        name = 'MiniRocket',
        chance_level_kw={"label": "Chance ao acaso (AUC = 0.5)"}
    )
    plt.ylabel('Taxa de verdadeiros positivos')
    plt.xlabel('Taxa de falsos positivos')
    
    despine()
    plt.savefig('ROC_teste_minirocket_normal0.pdf', bbox_inches='tight')
    plt.show()
    
    display = PrecisionRecallDisplay.from_predictions(
        y_janelas_teste,
        y_scores,
        plot_chance_level=True,
        name='MiniRocket'
    )
    
    label_original = display.chance_level_.get_label()
    
    novo_label = label_original.replace("Chance level", "Chance ao acaso")
    display.chance_level_.set_label(novo_label)
    
    display.ax_.legend()
    
    plt.ylabel('Precisão')
    plt.xlabel('Sensibilidade')
    despine()
    plt.savefig('PR_teste_minirocket_normal0.pdf', bbox_inches = 'tight')
    plt.show()

#%%

sensores  = carregar_dados()

indice_treino = (sensores['data_e_hora'] < '2015-08-25').sum()
indice_teste = (sensores['data_e_hora'] > '2015-09-01').sum()
indice_val = len(sensores)-indice_treino-indice_teste

janelas_treino, y_janelas_treino = preparar_janelas('s5', 0, indice_treino-1)

janelas_val, y_janelas_val = preparar_janelas('s5', indice_treino, 
                                              indice_treino + indice_val -1)

janelas_teste, y_janelas_teste = preparar_janelas('s5',
                                                  indice_treino + indice_val,
                                                  len(sensores)-1)

minirocket = MiniRocket(n_kernels=100, random_state=42)
minirocket.fit(janelas_treino)  

ALPHA = 10**rng.uniform(low=-5, high=5, size=60)
ETA0 = 10**rng.uniform(low=-6, high=-1, size=60)
best = {'classifier': None, 'scaler': None, 'score_val': 1e10}

for alpha, eta0 in zip(ALPHA, ETA0):
    
    classifier, scaler, score_val = fit_classifier(eta0, alpha,
                                              janelas_treino, y_janelas_treino,
                                              janelas_val, y_janelas_val)

    if score_val < best['score_val']:
        best = {'classifier': classifier, 'scaler': scaler, 'score_val': score_val}

classifier_test(best['classifier'], best['scaler'], janelas_teste, y_janelas_teste)








