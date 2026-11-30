import pandas as pd
import stumpy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from seaborn import despine
'''
plt.rcParams['text.usetex'] = True
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams['font.size'] = 10
'''
SENSOR = 's5'
OBSERVATIONS_PER_WINDOW = 144

def load_data():

    data = pd.read_csv('/home/labsin/Documentos/Artigo-da-dissertacao-water-research/Base-de-dados/database_completo.csv',
                      delimiter = ',')

    print('Total of observations:', len(data))
    
    data['data_e_hora'] = pd.to_datetime(data['date'], format = '%Y-%m-%d %H:%M ')
    data['rotulo'] = data['class_s1'].where(data['class_s1'] == 1, other = 0)
    data = data[data.loc[:,SENSOR]!='Nan'].replace('Nan', None)
    
    data.sort_index(axis=1, inplace = True)

    return data

def calculate_matrix_profile(sensor, observations_per_window):

    matrix_profile = stumpy.stump(data[sensor].astype(np.float64), observations_per_window)

    motif_idx = np.argsort(matrix_profile[:, 0])[0]

    print(f"The motif is located at index {motif_idx}")

    nearest_neighbor_idx = matrix_profile[motif_idx, 1]

    print(f"The nearest neighbor is located at index {nearest_neighbor_idx}")
    
    return matrix_profile, motif_idx, nearest_neighbor_idx

def plot_matrix_profile_and_original_series(data, matrix_profile, sensor, diff):
    
    fig, ax = plt.subplots(2, sharex=True)

    cat_classes = data.loc[:,f'class_{sensor}'].astype('category')
    sc=ax[0].scatter(range(data.shape[0]), data[SENSOR].astype(np.float64),  c=cat_classes.cat.codes, cmap='tab10', s=0.1)
    ax[0].set_ylabel('Pressão (m)')
    ax[1].set_xlabel('Número de observações')
    ax[1].set_ylabel('Matrix profile')

    ax[0].yaxis.set_major_locator(MultipleLocator(5))

    ax[1].plot(matrix_profile[:, 0])
    despine()
    
    handles, _ = sc.legend_elements()
    ax[0].legend(handles, cat_classes.cat.categories, title='Classe')
    
    if diff == True:
        plt.savefig('MatrixProfileWithDiff.png', dpi=300)
        
    else:
        plt.savefig('MatrixProfile.png', dpi=300)
        
    plt.show()

def plot_motif_and_discord(data, matrix_profile, sensor, observations_per_window, diff):
    
    fig, ax = plt.subplots(1)
    ax.scatter(x=range(observations_per_window), y=data.iloc[motif_idx:motif_idx+observations_per_window][sensor].astype(np.float64))
    ax.scatter(x=range(observations_per_window),y=data.iloc[nearest_neighbor_idx:nearest_neighbor_idx+observations_per_window][sensor].astype(np.float64))
    ax.set_ylabel('Pressão (m)')
    ax.set_xlabel('Número de observações')
    despine()
    ax.yaxis.set_major_locator(MultipleLocator(1))
    
    if diff == True:
        plt.savefig('MotifWithDiff.png', dpi=300)
        
    else:
        plt.savefig('Motif.png', dpi=300)
        
    plt.show()
    
    discord_idx = np.argsort(matrix_profile[:, 0])[-1]
    print(f"The discord is located at index {discord_idx}")
    
    print('The discord class is ', data.loc[discord_idx, f'class_{sensor}'])
    
    fig, ax = plt.subplots(1)
    ax.scatter(x=range(observations_per_window), y=data.iloc[discord_idx:discord_idx+observations_per_window][SENSOR].astype(np.float64))
    ax.set_ylabel('Pressure (m)')
    ax.set_xlabel('Number of observations')
    despine()
    ax.yaxis.set_major_locator(MultipleLocator(1))
    
    if diff == True:
        plt.savefig('DiscordWithDiff.png', dpi=300)
        
    else:
        plt.savefig('Discord.png', dpi=300)
    
    plt.show()
    
def show_classes_of_top_motifs(matrix_profile, sensor):
    
    motif_distances, motif_indices = stumpy.motifs(
        data[sensor].astype(np.float64),
        matrix_profile[:, 0],
        max_motifs=1,
        max_distance=1e6,
        max_matches=10,
    )

    print("Matching indices:", motif_indices[0])
    print("Distances to motif:", motif_distances[0])

    sorted_indices = np.array(sorted(motif_indices[0]))
    valid_indices = sorted_indices[sorted_indices >= 0]
    diff = valid_indices[1:]-valid_indices[:-1]
    print('Days between consecutive motif occurences:', diff/144)
    print('Classes correspondent to each motif occurence:\n',data.loc[valid_indices, f'class_{sensor}'])

def plot_cac(matrix_profile, sensor, observations_per_window, diff):
    
    cac, regime_locations = stumpy.fluss(matrix_profile[:, 1], L=14*observations_per_window, n_regimes=2, excl_factor=1)

    cat_classes = data.loc[:,f'class_{sensor}'].astype('category')
    fig, ax = plt.subplots(2, sharex=True)
    sc=ax[0].scatter(range(data.shape[0]), data[SENSOR].astype(np.float64),  c=cat_classes.cat.codes, cmap='tab10', s=0.1)
    ax[1].scatter(range(cac.shape[0]), cac, s=0.1)
    
    ax[0].set_ylabel('Pressão (m)')
    ax[1].set_xlabel('Número de observações')
    ax[1].set_ylabel('Corrected arc curve')
    
    handles, _ = sc.legend_elements()
    ax[0].legend(handles, cat_classes.cat.categories, title='Classe')

    for i in range(len(regime_locations)):

        ax[0].axvline(x=regime_locations[i], linestyle="dashed")
        
        ax[1].axvline(x=regime_locations[i], linestyle="dashed")
        
    despine()
    
    if diff == True:
        plt.savefig('CorrectedArcCurveWithDiff.png', dpi=300)
        
    else:
        plt.savefig('CorrectedArcCurve.png', dpi=300)
    
    plt.show()

data = load_data()

matrix_profile, motif_idx, nearest_neighbor_idx = calculate_matrix_profile(
    sensor = SENSOR,
    observations_per_window = OBSERVATIONS_PER_WINDOW)

plot_matrix_profile_and_original_series(data, matrix_profile, SENSOR, diff=False)

plot_motif_and_discord(data, matrix_profile, SENSOR, OBSERVATIONS_PER_WINDOW, diff = False)

show_classes_of_top_motifs(matrix_profile, SENSOR)

plot_cac(matrix_profile, SENSOR, OBSERVATIONS_PER_WINDOW, diff = False)

#%%

print('-------- usando diff ------------')

data[SENSOR] = data[SENSOR].astype(np.float64).diff()
data = data.reset_index(drop=True)

matrix_profile, motif_idx, nearest_neighbor_idx = calculate_matrix_profile(
    sensor = SENSOR,
    observations_per_window = OBSERVATIONS_PER_WINDOW)

plot_matrix_profile_and_original_series(data, matrix_profile, SENSOR, diff = True)

plot_motif_and_discord(data, matrix_profile, SENSOR, OBSERVATIONS_PER_WINDOW, diff = True)

show_classes_of_top_motifs(matrix_profile, SENSOR)

plot_cac(matrix_profile, SENSOR, OBSERVATIONS_PER_WINDOW, diff = True)


