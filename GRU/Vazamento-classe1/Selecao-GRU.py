import pandas as pd
import numpy as np
import tensorflow as tf
import keras
from sklearn.preprocessing import StandardScaler
from keras.preprocessing import timeseries_dataset_from_array
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay
from tensorflow.keras.callbacks import Callback


#Visualização resultados
import matplotlib.pyplot as plt
from seaborn import despine

plt.rcParams['text.usetex'] = True
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams['font.size'] = 10

tf.random.set_seed(2503)
rng = np.random.default_rng(seed = 2503)
LISTA_DE_SENSORES = ['s1', 's2', 's3', 's4', 's5', 's6', 's7', 's8', 's9']

#%% Carregando os dados e separando conjuntos de treino e teste

def Carregar_dados():

    dados = pd.read_csv('C:/Users/taina/Documentos/Artigo-da-dissertacao-water-research/Base-de-dados/database_completo.csv',
                      delimiter = ',')

    sensores = dados.loc[:, 's1':'s9']
    
    print('Tamanho sensores', len(sensores))
    print('Tamanho dados', len(dados))
    
    sensores['data_e_hora'] = pd.to_datetime(dados['date'], format = '%Y-%m-%d %H:%M ')
    sensores['rotulo'] = dados['class_s5'].where(dados['class_s5'] == 1, other = 0)
    sensores = sensores[sensores.loc[:,'s5']!='Nan']
    
    sensores.sort_index(axis=1, inplace = True)

    return sensores

#%%

def gerar_treino_validacao_teste(sensor_selecionado, sensores):
        
        sensores2 = sensores.loc[(sensores.loc[:, sensor_selecionado] != 'Nan').all(axis=1), :].copy()
    
        indice_treino = (sensores2['data_e_hora'] < '2015-08-25')
        indice_teste = sensores2['data_e_hora'] > '2015-09-01'
        indice_validacao = ~(indice_treino | indice_teste)
                            
        X_train = sensores2.loc[indice_treino, sensor_selecionado]
        y_train = sensores2.loc[indice_treino, 'rotulo']
        
        X_val = sensores2.loc[indice_validacao, sensor_selecionado]
        y_val = sensores2.loc[indice_validacao, 'rotulo']

        X_test = sensores2.loc[indice_teste, sensor_selecionado]
        y_test = sensores2.loc[indice_teste, 'rotulo']
        
        return X_train, X_val, X_test, y_train, y_val, y_test


class PrintEpoch(Callback):
    # Callback customizado para controlar o que é impresso na tela durante o treino.
    def on_epoch_end(self, epoch, logs=None):
        # Imprime o resultado apenas na época 1 e a cada 5 épocas
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Época {epoch+1:03d} - MSE treino: {logs['loss']:.6f} "
                  f"- MSE validação: {logs['val_loss']:.6f}")

dados = Carregar_dados()
date_time_key = 'data_e_hora'

X_train, X_val, X_test, y_train, y_val, y_test = gerar_treino_validacao_teste(['s5'], dados)

PAST = rng.integers(low=1, high=145, size=60)
LEARNING_RATE = 10**rng.uniform(low=-6, high=-2,size=60)
batch_size = 32
epochs = 300

results = []
best = {'past': None, 'learning_rate': None, 'val_cross_entropy': 1e10}

scaler = StandardScaler()
X_train_transformed = scaler.fit_transform(X_train)
X_val_transformed = scaler.transform(X_val)

for past, learning_rate in zip(PAST, LEARNING_RATE):
    
    dataset_train = timeseries_dataset_from_array(
    X_train_transformed,
    y_train,
    sequence_length=past,
    sampling_rate=1,
    batch_size=batch_size,
    )
    
    dataset_val = timeseries_dataset_from_array(
    X_val_transformed,
    y_val,
    sequence_length=past,
    sampling_rate=1,
    batch_size=batch_size,
    )
    
    inputs = keras.layers.Input(shape=(past, 1))
    gru_out = keras.layers.GRU(1)(inputs)
    
    model = keras.Model(inputs=inputs, outputs=gru_out)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss='binary_crossentropy',
                  metrics = [keras.metrics.AUC(curve="PR", name="pr_auc"),
                             keras.metrics.AUC(curve="ROC", name="roc_auc")])

    historico_keras = model.fit(
         dataset_train,
         validation_data=dataset_val,
         epochs=epochs,                  # Épocas
         batch_size=batch_size,          # Batches
         verbose=0                       # Desliga a barra de progressão do Keras
         #callbacks=[PrintEpoch()]        # Callback personalizado
     )
    
    results.append({ 'Passos de tempo': past,
                    'Taxa de aprendizado': learning_rate,
                    'Entropia de treinamento': historico_keras.history['loss'][-1],
                    'Entropia de validação': historico_keras.history['val_loss'][-1],
                    'ROC-AUC de validação': historico_keras.history['val_roc_auc'][-1],
                    'Precisão média de validação': historico_keras.history['val_pr_auc'][-1]})
    
    if historico_keras.history['val_loss'][-1] < best['val_cross_entropy']:
        best = {'past': past, 'learning_rate': learning_rate, 'val_cross_entropy': historico_keras.history['val_loss'][-1]}
        
#%%
scaler = StandardScaler()
X_train_val_transformed = scaler.fit_transform(np.concatenate((X_train,X_val), axis=0))
y_train_val = np.concatenate((y_train,y_val), axis=0)
X_test_transformed = scaler.transform(X_test)

dataset_train_val = timeseries_dataset_from_array(
X_train_val_transformed,
y_train_val,
sequence_length=best['past'],
sampling_rate=1,
batch_size=batch_size,
)

dataset_test = timeseries_dataset_from_array(
X_test_transformed,
y_test,
sequence_length=best['past'],
sampling_rate=1,
batch_size=batch_size,
)

inputs = keras.layers.Input(shape=(best['past'], 1))
gru_out = keras.layers.GRU(1)(inputs)

model = keras.Model(inputs=inputs, outputs=gru_out)
model.compile(optimizer=keras.optimizers.Adam(learning_rate=best['learning_rate']),
              loss='binary_crossentropy',
              metrics = [keras.metrics.AUC(curve="PR", name="pr_auc"),
                         keras.metrics.AUC(curve="ROC", name="roc_auc")])

historico_keras = model.fit(
     dataset_train_val,
     validation_data=dataset_test,
     epochs=epochs,                  # Épocas
     batch_size=batch_size,          # Batches
     verbose=0                       # Desliga a barra de progressão do Keras
 )

fig, ax = plt.subplots(1,1)

plt.scatter(x= range(len(historico_keras.history['loss'])),
            y= historico_keras.history['loss'],
            label = "Entropia cruzada de treinamento")

plt.scatter(x= range(len(historico_keras.history['val_roc_auc'])),
            y= historico_keras.history['roc_auc'],
            label = "ROC-AUC de teste")

plt.scatter(x= range(len(historico_keras.history['val_pr_auc'])),
            y= historico_keras.history['val_pr_auc'],
            label = "PR-AUC de teste")

historico = pd.DataFrame(historico_keras.history)
historico.to_csv("historico-keras-treinamento-apos-selecao-junto-com-teste.csv", index=False)


plt.legend()
plt.xlabel('Época')
plt.ylabel('Performance de treinamento')
despine()
plt.savefig('GRU_performance-teste.pdf')
        
results = pd.DataFrame(results)
results.to_csv('resultados-randomsearch.csv', index=False)

print('Melhor taxa de aprendizado: ', best['learning_rate'])
print('Melhor número de passos de tempo: ', best['past'])
print('Melhor entropia de validação: ', best['val_cross_entropy'])
print("ROC-AUC de teste: ", historico_keras.history['val_roc_auc'][-1])
print("PR-AUC de teste: ", historico_keras.history['val_pr_auc'][-1])

y_probs = model.predict(dataset_test).ravel()

fig, ax = plt.subplots(1)

RocCurveDisplay.from_predictions(y_test[best['past']-1:], y_probs, ax=ax, 
                                 name="GRU", plot_chance_level=True,
                                 chance_level_kw={"label": "Chance ao acaso (AUC = 0.5)"})
ax.legend()
ax.set_xlabel("Taxa de falsos positivos")
ax.set_ylabel("Taxa de verdadeiros positivos")
plt.tight_layout()
despine()
plt.savefig('GRU_ROC-teste.pdf')

fig, ax = plt.subplots(1)
display = PrecisionRecallDisplay.from_predictions(
    y_test[best['past']-1:], y_probs, ax=ax, name="GRU", plot_chance_level=True
)

label_original = display.chance_level_.get_label()

novo_label = label_original.replace("Chance level", "Chance ao acaso")
display.chance_level_.set_label(novo_label)

display.ax_.legend()

ax.set_xlabel("Sensibilidade")
ax.set_ylabel("Precisão")
despine()
plt.tight_layout()
plt.savefig('GRU_PR-teste.pdf')








