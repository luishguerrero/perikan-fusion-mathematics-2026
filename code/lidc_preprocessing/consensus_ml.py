import numpy as np
import pandas as pd
from scipy.stats import norm
from collections import Counter
from typing import List, Tuple, Optional
import os

class GaussianMLConsensus:

    def __init__(self, params_csv_path: str):
        self.params = pd.read_csv(params_csv_path)
        self.mu = {}
        self.sigma = {}
        for _, row in self.params.iterrows():
            k = int(row['Clase'])
            self.mu[k] = row['μₖ (mm)']
            self.sigma[k] = row['σₖ (mm)']
        print(f'✅ Parámetros gaussianos cargados para {len(self.mu)} clases')
        for k in sorted(self.mu.keys()):
            print(f'   Clase {k}: μ={self.mu[k]:.2f} mm, σ={self.sigma[k]:.2f} mm')

    def has_majority(self, votes: List[int]) -> Tuple[bool, Optional[int]]:
        if len(votes) == 0:
            return (False, None)
        counter = Counter(votes)
        most_common_class, most_common_count = counter.most_common(1)[0]
        if most_common_count > len(votes) / 2:
            return (True, most_common_class)
        else:
            return (False, None)

    def get_tied_classes(self, votes: List[int]) -> List[int]:
        counter = Counter(votes)
        max_count = counter.most_common(1)[0][1]
        tied = [k for k, count in counter.items() if count == max_count]
        return sorted(tied)

    def gaussian_likelihood(self, diameter: float, class_k: int) -> float:
        if class_k not in self.mu:
            raise ValueError(f'Clase {class_k} no tiene parámetros gaussianos')
        mu_k = self.mu[class_k]
        sigma_k = self.sigma[class_k]
        likelihood = norm.pdf(diameter, loc=mu_k, scale=sigma_k)
        return likelihood

    def resolve_by_ml(self, diameter: float, tied_classes: List[int]) -> Tuple[int, dict]:
        likelihoods = {}
        for k in tied_classes:
            likelihoods[k] = self.gaussian_likelihood(diameter, k)
        selected_class = max(likelihoods, key=likelihoods.get)
        return (selected_class, likelihoods)

    def get_consensus_label(self, votes: List[int], diameter: float, verbose: bool=False) -> Tuple[int, str, dict]:
        has_maj, majority_class = self.has_majority(votes)
        if has_maj:
            info = {'votes': votes, 'diameter': diameter, 'has_majority': True, 'majority_class': majority_class, 'method': 'majority'}
            if verbose:
                print(f'Votos: {votes} → Mayoría: Clase {majority_class}')
            return (majority_class, 'majority', info)
        else:
            tied_classes = self.get_tied_classes(votes)
            selected_class, likelihoods = self.resolve_by_ml(diameter, tied_classes)
            info = {'votes': votes, 'diameter': diameter, 'has_majority': False, 'tied_classes': tied_classes, 'likelihoods': likelihoods, 'selected_class': selected_class, 'method': 'maximum_likelihood'}
            if verbose:
                print(f'Votos: {votes} → Empate en {tied_classes}')
                print(f'  Diámetro: {diameter:.2f} mm')
                print(f'  Verosimilitudes:')
                for k in sorted(likelihoods.keys()):
                    print(f'    Clase {k}: p(d|C_{k}) = {likelihoods[k]:.6f}')
                print(f'  Selección: Clase {selected_class} (max likelihood)')
            return (selected_class, 'maximum_likelihood', info)

def load_consensus_system(gaussian_params_dir: str='../gaussian_densities') -> GaussianMLConsensus:
    params_path = os.path.join(gaussian_params_dir, 'gaussian_parameters.csv')
    if not os.path.exists(params_path):
        raise FileNotFoundError(f'No se encontró gaussian_parameters.csv en {gaussian_params_dir}\nEjecuta primero model_gaussian_densities_diameter_v3.py')
    return GaussianMLConsensus(params_path)

def test_consensus_examples():
    print('\n' + '=' * 80)
    print('PRUEBAS DEL SISTEMA DE CONSENSO POR MÁXIMA VEROSIMILITUD')
    print('=' * 80)
    consensus = load_consensus_system()
    test_cases = [([1, 1, 1, 1], 7.5, 'Mayoría absoluta → Clase 1'), ([5, 3, 4, 4], 22.0, 'Mayoría absoluta → Clase 4'), ([1, 2, 1, 2], 8.5, 'Empate 2-2 → ML'), ([4, 5], 20.0, 'Empate → ML'), ([1, 3], 12.0, 'Empate → ML'), ([1, 2, 3, 4], 15.0, 'Sin mayoría → ML')]
    for votes, diameter, description in test_cases:
        print('\n' + '-' * 80)
        print(f'CASO: {description}')
        print('-' * 80)
        consensus_label, method, info = consensus.get_consensus_label(votes, diameter, verbose=True)
        print(f'\n✅ Etiqueta final: Clase {consensus_label} (método: {method})')
if __name__ == '__main__':
    test_consensus_examples()
