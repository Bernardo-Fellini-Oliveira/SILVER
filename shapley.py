import numpy as np
import torch as th
import math
from collections import defaultdict
from utils import F_not_i, tqdm_label

class Shapley:
    """
    Calculates Shapley values given characteristic values.
    """

    def __init__(self, states_to_explain):
        
        # For Shapley calculations
        self.F_card = len(states_to_explain[0])
        self.F = np.arange(self.F_card)
        self.states = states_to_explain

    def run(self, characteristic_values):
        """
        Calculates all the shapley values for every state and feature.
        """
        # For discrete action
        shapley_values = defaultdict(lambda: [[] for _ in range(self.F_card)])
        # For continuous action
        shapley_mean = defaultdict(lambda: [[] for _ in range(self.F_card)])
        shapley_stddev = defaultdict(lambda: [[] for _ in range(self.F_card)])

        for state in tqdm_label(self.states, "Calculating Shapley values"):

            # All characteristic values for a given state.
            C_values = {C: value_table[tuple(state.tolist())] for C, value_table in characteristic_values.items()}
            
            for feature in self.F:

                for C in F_not_i(self.F, int(feature)): # All coalitions without feature

                    # Cardinal of C
                    C_card = len(C)

                    # Add our feature to the current coalition
                    C_with_i = np.append(C, feature).astype(int)
                    C_with_i.sort()

                    # Rolling sum, following formula
                    if isinstance(C_values[tuple(C)], th.distributions.Normal):
                        
                        # difference between two normal distribution:
                        mean_diff = C_values[tuple(C_with_i)].mean - C_values[tuple(C)].mean
                        var_diff = C_values[tuple(C_with_i)].variance + C_values[tuple(C)].variance
                        std_diff = math.sqrt(var_diff)
                        diff_C_value = th.distributions.Normal(loc=mean_diff, scale=std_diff)
                        
                        # Shapley value mean and stddev value:
                        shapley_mean[tuple(np.round(tuple(state.tolist()), 2))][feature].append(math.factorial(C_card) * math.factorial(self.F_card - C_card - 1) * diff_C_value.mean)
                        shapley_stddev[tuple(np.round(tuple(state.tolist()), 2))][feature].append(math.factorial(C_card) * math.factorial(self.F_card - C_card - 1) * diff_C_value.stddev)

                    else:
                        shapley_values[tuple(np.round(tuple(state.tolist()), 2))][feature].append(math.factorial(C_card) * math.factorial(self.F_card - C_card - 1) * (C_values[tuple(C_with_i)] - C_values[tuple(C)]))

                # Final weighting and return
                if isinstance(C_values[tuple(C)], th.distributions.Normal):
                    shapley_mean[tuple(np.round(tuple(state.tolist()), 2))][feature] = th.sum(th.stack(shapley_mean[tuple(np.round(tuple(state.tolist()), 2))][feature]), axis=0) / math.factorial(self.F_card)
                    shapley_stddev[tuple(np.round(tuple(state.tolist()), 2))][feature] = th.sum(th.stack(shapley_stddev[tuple(np.round(tuple(state.tolist()), 2))][feature]), axis=0) / math.factorial(self.F_card)
                    shapley_values[tuple(np.round(tuple(state.tolist()), 2))][feature] = th.distributions.Normal(shapley_mean[tuple(np.round(tuple(state.tolist()), 2))][feature], shapley_stddev[tuple(np.round(tuple(state.tolist()), 2))][feature])
                else:
                    shapley_values[tuple(np.round(tuple(state.tolist()), 2))][feature] = th.sum(th.stack(shapley_values[tuple(np.round(tuple(state.tolist()), 2))][feature]), axis=0) / math.factorial(self.F_card)

        return dict(shapley_values)


# =====================================================================================
# SHAPLEY PARA POLÍTICAS GAUSSIANAS MULTIDIMENSIONAIS (ações contínuas)
# -------------------------------------------------------------------------------------
# NOVO: a classe Shapley acima não foi alterada. Ela não serve para 2+ dimensões de ação
# porque usa math.sqrt em tensores com mais de um elemento ao combinar as variâncias.
#
# Aqui a política parcial pi_C(.|s) de cada coalizão C é representada pelos seus dois
# momentos (média e desvio padrão, por dimensão de ação) e a fórmula de Shapley, que é
# linear na função característica, é aplicada a cada momento separadamente:
#     phi_i(s) = sum_{C ⊆ N\{i}} |C|!(n-|C|-1)!/n! [v(C ∪ {i}) - v(C)]
# Entrada: saída de get_all_pi_C_continuous (utils.py): {C: (mean (N, A), std (N, A))}.
# =====================================================================================
class ContinuousShapley:
    """Valores de Shapley da média e do desvio padrão de uma política gaussiana, por dimensão de ação."""

    def __init__(self, states_to_explain):
        states = states_to_explain.detach().cpu().numpy() if hasattr(states_to_explain, 'detach') \
            else np.asarray(states_to_explain)
        self.states = states.astype(np.float32)
        self.N, self.F_card = self.states.shape
        self.F = np.arange(self.F_card)

    def run(self, pi_Cs, include_std=True):
        """
        Retorna um dicionário com:
          'states' : (N, F)     estados explicados;
          'mean'   : (N, F, A)  Shapley da média da ação (feature i, dimensão d);
          'std'    : (N, F, A)  Shapley do desvio padrão da ação (zeros se include_std=False);
          'efficiency_error' : maior |soma_i phi_i - (v(N) - v(∅))| (deve ser ~0, propriedade de eficiência).
        """
        n = self.F_card
        mean_C = {tuple(int(c) for c in C): np.asarray(v[0], dtype=np.float64) for C, v in pi_Cs.items()}
        std_C = {tuple(int(c) for c in C): np.asarray(v[1], dtype=np.float64) for C, v in pi_Cs.items()} \
            if include_std else None
        A = next(iter(mean_C.values())).shape[1]

        phi_mean = np.zeros((self.N, n, A))
        phi_std = np.zeros((self.N, n, A))

        for feature in tqdm_label(range(n), "Calculating Shapley values (continuous)"):
            for C in F_not_i(self.F, int(feature)):          # todas as coalizões sem a feature
                C = tuple(int(c) for c in C)
                C_with_i = tuple(sorted(C + (int(feature),)))
                weight = math.factorial(len(C)) * math.factorial(n - len(C) - 1) / math.factorial(n)

                phi_mean[:, feature] += weight * (mean_C[C_with_i] - mean_C[C])
                if include_std:
                    phi_std[:, feature] += weight * (std_C[C_with_i] - std_C[C])

        full, empty = tuple(range(n)), ()
        errors = [np.abs(phi_mean.sum(axis=1) - (mean_C[full] - mean_C[empty])).max()]
        if include_std:
            errors.append(np.abs(phi_std.sum(axis=1) - (std_C[full] - std_C[empty])).max())
        efficiency_error = max(errors)

        return {'states': self.states, 'mean': phi_mean, 'std': phi_std, 'efficiency_error': float(efficiency_error)}
