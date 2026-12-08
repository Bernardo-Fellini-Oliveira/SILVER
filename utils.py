from tqdm import tqdm
import copy
from collections import defaultdict
import numpy as np
import torch as th
from torch.distributions.normal import Normal
import gymnasium as gym
import itertools


from stable_baselines3.common.env_util import make_vec_env

# Specific device
device = th.device("cuda:0" if th.cuda.is_available() else "cpu")

class FlatDiscretizeWrapper(gym.ActionWrapper):
    """
    Discretização do LunarLanderContinuous, ESPECÍFICA para esse ambiente.

    A ação contínua é (motor principal, motor lateral), ambos em [-1, 1], e só parte dessa faixa tem efeito
    (confira em LunarLander.step):
      - motor principal : desligado se a[0] <= 0; ligado se a[0] > 0, com potência (clip(a[0], 0, 1) + 1) / 2,
                          ou seja, de 50% a 100%. Valores negativos NÃO fazem nada diferente de 0.
      - motor lateral   : desligado se |a[1]| <= 0.5; senão dispara o motor esquerdo (a[1] < 0) ou o direito
                          (a[1] > 0) com potência clip(|a[1]|, 0.5, 1).
    Uma grade uniforme (linspace em [-1, 1]) desperdiça ações: p.ex. a[0] = -1 e a[0] = 0 são idênticos, e
    potências intermediárias criam ações que o LunarLander discreto não tem.

    Esta versão expõe exatamente as 4 ações do LunarLander discreto, com os mesmos índices e o mesmo efeito
    físico (potência 100% e um motor por vez):
        0: não fazer nada            -> (principal=0, lateral= 0)
        1: motor lateral esquerdo    -> (principal=0, lateral=-1)
        2: motor principal           -> (principal=1, lateral= 0)
        3: motor lateral direito     -> (principal=0, lateral=+1)
    Assim a quantidade de ações e a dinâmica do ambiente são as mesmas da versão discreta, e nenhuma ação é
    inútil ou duplicada. `env.action_map` continua sendo um array (n_actions, 2) de (principal, lateral).

    `bins_per_dim` existe só por compatibilidade com o código antigo e é ignorado.
    """

    # Mesma ordem do LunarLander discreto (0 nada, 1 esquerdo, 2 principal, 3 direito)
    ACTION_MAP = np.array([[0.0, 0.0],
                           [0.0, -1.0],
                           [1.0, 0.0],
                           [0.0, 1.0]], dtype=np.float32)

    def __init__(self, env: gym.Env, bins_per_dim: int = None):
        super().__init__(env)
        space = env.action_space
        assert isinstance(space, gym.spaces.Box) and tuple(space.shape) == (2,) \
            and np.allclose(space.low, -1.0) and np.allclose(space.high, 1.0), \
            "FlatDiscretizeWrapper é específico para o LunarLanderContinuous (ação Box(-1, 1, (2,)))."
        if getattr(env.unwrapped, 'continuous', True) is False:
            raise ValueError("O ambiente precisa ser o LunarLander contínuo (continuous=True).")
        if bins_per_dim is not None:
            import warnings
            warnings.warn("bins_per_dim é ignorado: a discretização agora é fixa (4 ações, iguais ao LunarLander discreto).")

        self.action_map = self.ACTION_MAP.copy()

        # Exposes a single integer action space: Discrete(4)
        self.action_space = gym.spaces.Discrete(len(self.action_map))

    def action(self, act: int) -> np.ndarray:
        return self.action_map[int(act)]
       
def get_state_dist(model, vec_env, sample_size):
    """
    Approximates the limiting state distribution.
    """
    
    obs = vec_env.reset()

    state_dist = defaultdict(float)
    
    reset_num = 0
    for _ in tqdm_label(range(int(sample_size)), 'Approximating State Distribution'):
        
        action, _state = model.predict(obs, deterministic=True)
        
        obs = np.round(obs, 2)
        
        state_dist[tuple(map(tuple, obs))] += 1

        obs, rewards, dones, info = vec_env.step(action)
        reset_num = reset_num + 1
        
        if dones or reset_num == 20:
            obs = vec_env.reset()
            
    for state in state_dist:

        state_dist[state] /= int(sample_size)

    return state_dist


def F_not_i(F, feature=-1):
    """
    Finds all subsets not containing a feature.
    Given no feature, it returns all subsets of F.
    """ 

    all_C = []
    F_card = len(F)

    for i in range(1 << F_card):
        pos = [F[j] for j in F if (i & (1 << j))]
        if feature not in pos:
            all_C.append(pos)

    return all_C

def get_pi_C(env, model,  C, state_dist, states_to_explain):
    """
    Calculates pi_C for given states.
    """
    try: # discrete action
        policy = model.policy.get_distribution(states_to_explain).distribution.probs.detach() # remove the gradient
    except: # continous action
        policy = model.policy.get_distribution(states_to_explain).distribution
    
    if len(C) == env.observation_space.shape[0]: 
        pi_C = {}
        
        if isinstance(policy, Normal): # continous action
            for i in range(len(policy.loc)):
                pi_C[tuple(states_to_explain.tolist()[i])] = Normal(model.policy.get_distribution(states_to_explain).distribution.mean[i][0], model.policy.get_distribution(states_to_explain).distribution.stddev[i][0])
            return pi_C
        
        else: # discrete action
            for i in range(len(policy)):
                pi_C[tuple(states_to_explain.tolist()[i])] = policy[i]
            return pi_C
    
    else:

        # Mask out features not in C to find states which share observations.
        all_states = th.tensor(list(state_dist.keys()), device=device)

        state_dim = env.observation_space.shape[0]
        mask_states = mask_state(states_to_explain, state_dim, C)
        mask_all_states = mask_state(all_states, state_dim, C)

        state_dist_full = th.tensor(list(state_dist.values()), device=device) + 1e-16

        pi_C = {}
        temp_pi_C = {}

        for m_state in th.unique(mask_states, dim=0):

            ind = (mask_all_states == m_state).all(axis=2)
            state_dist_cond = state_dist_full[ind.squeeze()] /state_dist_full[ind.squeeze()].sum() # Conditional limiting state occupancy distribution.
            
            # tensor to tuple for dictionary
            m_state = tuple(m_state.tolist())

            if isinstance(policy, Normal):
                all_policy = model.policy.get_distribution(all_states).distribution
                temp_pi_C[tuple(m_state)] = get_expected_normal_distribution(all_policy, state_dist_cond, ind)
            else:

                temp_pi_C[tuple(m_state)] = (model.policy.get_distribution(all_states).distribution.probs.detach()[ind.squeeze()] * state_dist_cond[:, None]).sum(axis=0)

        for state, m_state in zip(states_to_explain, mask_states):

            # Convert tensor to tuple to create dictionary
            m_state = tuple(m_state.tolist())
            state = tuple(state.tolist())
            pi_C[state] = temp_pi_C[m_state] 

        return pi_C

def DQN_get_pi_C(env, model,  C, state_dist, states_to_explain):
    """
    Calculates pi_C for given states.
    """
    """
    Converts the agent's Q table into a policy table.
    """

    policy = defaultdict(lambda: np.full(env.action_space.n, 1/env.action_space.n))

    for state in states_to_explain:
        q_values = np.array(model.q_net(state.unsqueeze(0)).detach().cpu()[0])
        
        # Q values with slightly different values but should be same policy. 
        q_values = q_values.round(2)
        
        state = tuple(np.array(state.cpu()))

        policy[state] = th.tensor((q_values == q_values.max()).astype(float))
        policy[state] /= policy[state].sum()
    
    if len(C) == env.observation_space.shape[0]: 
        # Return the same policy
        pi_C = {}
        
        for i in range(len(policy)):
            pi_C[tuple(states_to_explain.tolist()[i])] = policy[tuple(np.array(states_to_explain[i].cpu()))]
        return pi_C
            
    else:

        # Mask out features not in C to find states which share observations.
        all_states = th.tensor(list(state_dist.keys()), device=device)

        state_dim = env.observation_space.shape[0]
        mask_states = mask_state(states_to_explain, state_dim, C)
        mask_all_states = mask_state(all_states, state_dim, C)

        state_dist_full = th.tensor(list(state_dist.values()), device=device) + 1e-16

        pi_C = {}
        temp_pi_C = {}
        
        # Add for policy lookup in pi_C = \sum_{s \in S}{\pi(a|s) * p(s|s_C)}
        temp_policy = []
        for state in all_states:
            q_values = np.array(model.q_net(state.unsqueeze(0)).detach().cpu())
            # Q values with slightly different values but should be same policy. 
            q_values = q_values.round(2)
            temp_policy.append((q_values == q_values.max()).astype(float))
    
        for m_state in th.unique(mask_states, dim=0):

            ind = (mask_all_states == m_state).all(axis=2).cpu()
            state_dist_cond = state_dist_full[ind.squeeze()] /state_dist_full[ind.squeeze()].sum() # Conditional limiting state occupancy distribution.
            
            # tensor to tuple for dictionary
            m_state = tuple(m_state.tolist())
            
            temp_pi_C[tuple(m_state)] = (th.tensor(temp_policy)[ind]* state_dist_cond[:, None].cpu()).sum(axis=0)# this is faster
                # remove the gradient

        # Set partially observed policies for fully observed states using^
        for state, m_state in zip(states_to_explain, mask_states):

            # Convert tensor to tuple to create dictionary
            m_state = tuple(m_state.tolist())
            state = tuple(state.tolist())
            pi_C[state] = temp_pi_C[m_state] 

        return pi_C

def mask_state(state, obs_dim, C):
    """
    Takes a state and masks out state features according to a coalition.
    """

    not_C = [i for i in range(obs_dim) if i not in C]
    if state is dict:
        out = state.clone()
        print(out, 'here!!!\n\n\n')
    else:
        out = state.clone()
        out[..., not_C] = -1

    return out

def get_global_dist(state_dist, sample_size):
    '''
    Generate another state distribution based on the sample size and standardize it
    '''
    
    global_dist = {}
    sorted_state_dist = sorted(state_dist, key=lambda x: state_dist[x], reverse=True)
    
    for i in range(sample_size):
        global_dist[sorted_state_dist[i][0]] = state_dist[sorted_state_dist[i]]
    
    # Get the values from the dictionary
    values = list(global_dist.values())
    # Calculate the sum of the values
    total = sum(values)
    # Normalize the values
    normalized_values = [value / total for value in values]
    normalized_global_dist = {key: value for key, value in zip(global_dist.keys(), normalized_values)}
    
    return normalized_global_dist

def get_expected_normal_distribution(policy, state_dist_cond, ind):
    # Ensure state_dist_cond sums to 1
    state_dist_cond = state_dist_cond / state_dist_cond.sum()

    # Calculate expected mean
    expected_mean = (policy.loc.squeeze()[ind.squeeze()] * state_dist_cond).sum()

    # Calculate expected variance
    # E[X^2] - (E[X])^2
    expected_second_moment = ((policy.loc.squeeze()[ind.squeeze()]**2 + policy.variance.squeeze()[ind.squeeze()]) * state_dist_cond).sum()
    expected_variance = expected_second_moment - expected_mean**2

    # Create new Normal distribution
    expected_distribution = th.distributions.Normal(loc=expected_mean, scale=th.sqrt(expected_variance))

    return expected_distribution

def tqdm_label(iterator, label):
    """
    Takes an iterator and produces a labelled tqdm progress bar.
    """

    pbar = tqdm(iterator)
    pbar.set_description(label)
    return pbar

def process_shapley_values(shapley_value, model, color_map=None):
    """
    Generalized function to process Shapley values and model predictions.
    
    Parameters:
    -----------
    shapley_value : dict
        Dictionary where keys are tuples and values are lists of tensors
    model : object
        Model object with predict method
    color_map : dict, optional
        Mapping from prediction values to colors. 
        Default: {0: 'orange', 1: 'blue', 2: 'green'}
    
    Returns:
    --------
    dict: Contains 'shapley_value', 'obs_value', and 'colors' lists
    """
    
    # Default color mapping
    if color_map is None:
        color_map = {0: 'orange', 1: 'green', 2: 'green'}
    
    # Determine number of features from first key
    if not shapley_value:
        return {'shapley_value': [], 'obs_value': [], 'colors': []}
    
    first_key = next(iter(shapley_value.keys()))
    num_features = len(first_key)
    
    # Initialize lists dynamically
    shapley_data = [[] for _ in range(num_features)]
    obs_data = [[] for _ in range(num_features)]
    colors = []
    
    # Process each shapley value entry
    for shapley_key in shapley_value.keys():
        # Extract plot values for each feature
        for i in range(num_features):
            shapley_data[i].append(shapley_value[shapley_key][i][0].cpu().detach().numpy())
            obs_data[i].append(shapley_key[i])
        
        # Get model prediction and assign color
        prediction = model.predict(shapley_key, deterministic=True)[0]
        
        # Handle case where prediction is a numpy array
        if hasattr(prediction, 'item'):
            prediction = prediction.item()
        elif hasattr(prediction, '__len__') and len(prediction) == 1:
            prediction = prediction[0]
        
        if prediction in color_map:
            colors.append(color_map[prediction])
        else:
            print(f"Warning: Unknown prediction value {prediction}")
            colors.append('gray')  # Default color for unknown predictions
    
    return {
        'shapley_value': shapley_data,
        'obs_value': obs_data, 
        'colors': colors
    }


# =====================================================================================
# EXTENSÃO DO SILVER PARA AÇÕES CONTÍNUAS (sem discretização)
# -------------------------------------------------------------------------------------
# Tudo a partir daqui é NOVO. Nada do que existia acima foi alterado.
#
# Ideia (slides 5 a 7 de "Extensão SILVER.pdf"):
#   1. Num ambiente contínuo, cada estado s tem, por dimensão d da ação, uma distribuição
#      normal N(mu_d(s), sigma_d(s)) em vez de uma ação discreta.
#   2. Os vetores de Shapley dos estados são agrupados em K "regiões" (k-means). Cada
#      região reúne estados cujas distribuições de ação são parecidas (slide 5).
#   3. K não é mais o número de ações do ambiente. Duas propostas (slide 6):
#         - Discretização abstrata: K escolhido pelo usuário (region_method='fixed');
#         - Regra do cotovelo:     K escolhido pelos dados     (region_method='elbow').
#   4. Cada região recebe UMA distribuição normal representativa por dimensão de ação:
#      o baricentro de Wasserstein das distribuições dos seus estados. Em 1-D (ou
#      covariância diagonal) ele tem forma fechada (slide 7): média das médias e média
#      dos desvios padrão.
#   5. As fronteiras entre regiões são regressões lineares no espaço de estados (igual
#      ao SILVER original, mas uma por PAR de regiões + votação um-contra-um).
#
# Fluxo típico (ver o notebook LunarLanderContinuous_a2c_SILVER_continuo.ipynb):
#   pi_Cs  = get_all_pi_C_continuous(model, state_dist, states_to_explain)
#   result = ContinuousShapley(states_to_explain).run(pi_Cs)              # shapley.py
#   points = shapley_vectors_continuous(result)
#   policy, info = fit_silver_continuous(states, points, mu, sigma, train_idx, ...)
#   actions, _ = policy.predict(obs)          # compatível com PolicyEvaluator (evaluation.py)
# =====================================================================================
from itertools import combinations
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVC


def _to_numpy(x):
    """Converte tensor do torch (ou array/lista) para np.ndarray."""
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


# --------------------------------------------------------------------------------------
# 1) Política parcial pi_C para ações contínuas (multidimensionais)
# --------------------------------------------------------------------------------------
# O get_pi_C original só trata UMA dimensão de ação contínua (usa mean[i][0]) e o
# get_expected_normal_distribution usa squeeze(), que quebra com 2+ dimensões.
# As funções abaixo calculam, para cada dimensão, a mesma quantidade da Eq. (3) do artigo
#     pi_C(.|s) = sum_{s'} p(s'|s_C) pi(.|s')
# que é uma MISTURA de gaussianas. Seus momentos (média e variância) são:
#     mean = sum_{s'} w(s') mu(s')
#     var  = sum_{s'} w(s') (mu(s')^2 + sigma(s')^2) - mean^2        (idêntico ao original)
# e a distribuição passa a ser representada por esses dois momentos (aproximação normal,
# como já era feito em get_expected_normal_distribution).

def _policy_moments(model, states):
    """Média e desvio padrão (N, A), em float64, da política gaussiana do SB3 nos estados dados."""
    states = np.asarray(_to_numpy(states), dtype=np.float32)
    with th.no_grad():
        distribution = model.policy.get_distribution(th.as_tensor(states, device=model.device)).distribution
    if not isinstance(distribution, Normal):
        raise TypeError("A política não é gaussiana (torch Normal). Para ações discretas use get_pi_C.")
    mean = _to_numpy(distribution.loc).astype(np.float64)
    std = np.broadcast_to(_to_numpy(distribution.scale).astype(np.float64), mean.shape).copy()
    return mean, std


def prepare_continuous_pi_C(model, state_dist, states_to_explain):
    """
    Pré-computa tudo o que NÃO depende da coalizão C (feito uma vez só, não 2^F vezes).

    state_dist        : saída de get_state_dist (estado -> probabilidade).
    states_to_explain : tensor (N, F) com os estados a explicar (ex.: o de get_global_dist).
    """
    keys = list(state_dist.keys())
    all_states = np.asarray(keys, dtype=np.float32).reshape(len(keys), -1)       # (M, F)
    weights = np.asarray(list(state_dist.values()), dtype=np.float64) + 1e-16     # (M,)
    explain = np.asarray(_to_numpy(states_to_explain), dtype=np.float32)          # (N, F)

    mu_all, sd_all = _policy_moments(model, all_states)
    mu_exp, sd_exp = _policy_moments(model, explain)

    return {'all_states': all_states, 'weights': weights, 'mu_all': mu_all, 'sd_all': sd_all,
            'explain': explain, 'mu_exp': mu_exp, 'sd_exp': sd_exp}


def get_pi_C_continuous_arrays(C, cache):
    """
    Momentos de pi_C(.|s_C) para todos os estados a explicar, para a coalizão C.

    Retorna (mean, std), cada um com formato (N, A), float32.
    Versão vetorizada: agrupa os estados pelas features de C (em vez de um loop por estado).
    """
    C = [int(c) for c in C]
    all_states, explain = cache['all_states'], cache['explain']
    mu_all, sd_all, w = cache['mu_all'], cache['sd_all'], cache['weights']
    state_dim = all_states.shape[1]
    M, N, A = len(all_states), len(explain), mu_all.shape[1]

    # Coalizão completa: é a própria política.
    if len(C) == state_dim:
        return cache['mu_exp'].astype(np.float32), cache['sd_exp'].astype(np.float32)

    # Estados que coincidem nas features de C compartilham a mesma observação parcial.
    if len(C) == 0:
        inv_all, inv_exp, n_groups = np.zeros(M, dtype=int), np.zeros(N, dtype=int), 1
    else:
        keys = np.concatenate([all_states[:, C], explain[:, C]], axis=0)
        _, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        inv_all, inv_exp, n_groups = inverse[:M], inverse[M:], int(inverse.max()) + 1

    group_weight = np.bincount(inv_all, weights=w, minlength=n_groups)
    if np.any(group_weight[inv_exp] == 0):
        raise ValueError("Há estados a explicar sem nenhum estado em state_dist com a mesma observação parcial. "
                         "Use em states_to_explain apenas estados presentes em state_dist (ex.: via get_global_dist).")
    group_weight = np.where(group_weight > 0, group_weight, 1.0)

    first = np.zeros((n_groups, A))
    second = np.zeros((n_groups, A))
    for d in range(A):
        first[:, d] = np.bincount(inv_all, weights=w * mu_all[:, d], minlength=n_groups)
        second[:, d] = np.bincount(inv_all, weights=w * (mu_all[:, d] ** 2 + sd_all[:, d] ** 2), minlength=n_groups)

    group_mean = first / group_weight[:, None]
    group_var = np.maximum(second / group_weight[:, None] - group_mean ** 2, 1e-12)

    return group_mean[inv_exp].astype(np.float32), np.sqrt(group_var[inv_exp]).astype(np.float32)


def get_all_pi_C_from_cache(cache, timer=None):
    """pi_C para todas as 2^F coalizões a partir do cache de prepare_continuous_pi_C (ver get_all_pi_C_continuous)."""
    state_dim = cache['all_states'].shape[1]
    all_C = [tuple(int(c) for c in C) for C in F_not_i(np.arange(state_dim))]
    with _stage(timer, 'pi_C/coalizões (agrupar e misturar)'):
        return {C: get_pi_C_continuous_arrays(C, cache) for C in tqdm_label(all_C, 'Calculating all pi_C (continuous)')}


def get_all_pi_C_continuous(model, state_dist, states_to_explain, timer=None):
    """
    pi_C para TODAS as coalizões (equivalente ao dicionário pi_Cs do notebook original).

    Retorna {C (tupla): (mean (N, A), std (N, A))}. A coalizão completa tuple(range(F)) é a
    política original; a coalizão vazia () é a política marginal.
    Os arrays são leves (podem ir para pickle sem problemas).
    timer : StageTimer opcional; registra 'pi_C/forward da política' e 'pi_C/coalizões (agrupar e misturar)'.
    """
    with _stage(timer, 'pi_C/forward da política'):
        cache = prepare_continuous_pi_C(model, state_dist, states_to_explain)
    return get_all_pi_C_from_cache(cache, timer)


def shapley_vectors_continuous(shapley_result, include_std=False):
    """
    Vetor de Shapley de cada estado, achatado para o k-means: (N, F * A) [+ (N, F * A) se include_std].

    shapley_result : saída de ContinuousShapley.run (shapley.py).
    include_std    : se True, concatena também os valores de Shapley do desvio padrão. No A2C do
                     SB3 o desvio padrão é independente do estado, então por padrão só a média é usada.
    """
    n_states = len(shapley_result['states'])
    parts = [shapley_result['mean'].reshape(n_states, -1)]
    if include_std:
        parts.append(shapley_result['std'].reshape(n_states, -1))
    return np.concatenate(parts, axis=1)


# --------------------------------------------------------------------------------------
# 2) Quantas regiões? (slide 6)
# --------------------------------------------------------------------------------------

def _elbow_index(ks, inertias):
    """Joelho da curva k x inércia: ponto mais distante da reta que liga o primeiro ao último ponto."""
    ks, inertias = np.asarray(ks, dtype=float), np.asarray(inertias, dtype=float)
    if len(ks) < 3 or inertias[0] == inertias[-1]:
        return 0
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (inertias - inertias[-1]) / (inertias[0] - inertias[-1])   # vai de 1 até 0
    return int(np.argmax((1.0 - x) - y))                            # distância à reta y = 1 - x


def select_n_regions_elbow(points, k_min=2, k_max=20, random_state=0, n_init=3):
    """
    Regra do cotovelo (proposta 2 do slide 6).

    O slide propõe k = 1..m-1 (m = nº de vetores de Shapley), o que é inviável para m grande;
    aqui o intervalo testado é [k_min, k_max] (k_max é o hiperparâmetro de custo).
    Retorna (k escolhido, lista de k testados, inércias).
    """
    k_max = int(min(k_max, len(points) - 1))
    ks = list(range(int(k_min), k_max + 1))
    inertias = [KMeans(n_clusters=k, random_state=random_state, n_init=n_init).fit(points).inertia_ for k in
                tqdm_label(ks, 'Elbow: k-means para cada k')]
    return ks[_elbow_index(ks, inertias)], ks, inertias


def cluster_shapley_regions(points, n_regions=None, region_method='fixed', k_min=2, k_max=20,
                            random_state=0, n_init=10, timer=None):
    """
    Agrupa os vetores de Shapley em regiões.

    region_method='fixed' : "discretização abstrata" (proposta 1): K = n_regions, escolhido a priori
                            (ex.: 'ir rápido para a direita', 'diagonal esquerda lento', ...).
    region_method='elbow' : regra do cotovelo (proposta 2): K definido pelos dados.
    Retorna (KMeans ajustado, dict com informações da escolha de K).
    """
    if region_method == 'elbow':
        start = time.perf_counter()
        with _stage(timer, 'regiões/cotovelo (k-means para cada k)'):
            k, ks, inertias = select_n_regions_elbow(points, k_min=k_min, k_max=k_max, random_state=random_state)
        k_info = {'method': 'elbow', 'k': k, 'ks': ks, 'inertias': inertias,
                  'elbow_time_s': time.perf_counter() - start}
    elif region_method == 'fixed':
        if n_regions is None:
            raise ValueError("region_method='fixed' exige n_regions.")
        k, k_info = int(n_regions), {'method': 'fixed', 'k': int(n_regions)}
    else:
        raise ValueError("region_method deve ser 'fixed' ou 'elbow'.")
    with _stage(timer, 'regiões/k-means final'):
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=n_init).fit(points)
    return kmeans, k_info


# --------------------------------------------------------------------------------------
# 3) Distribuição representativa de cada região: baricentro de Wasserstein (slide 7)
# --------------------------------------------------------------------------------------

def wasserstein2_normal(mean_a, std_a, mean_b, std_b):
    """Distância de Wasserstein-2 entre normais 1-D (por dimensão): sqrt((mu_a-mu_b)^2 + (sigma_a-sigma_b)^2)."""
    return np.sqrt((np.asarray(mean_a) - np.asarray(mean_b)) ** 2 + (np.asarray(std_a) - np.asarray(std_b)) ** 2)


def wasserstein_barycenter_normal(means, stds, weights=None):
    """
    Baricentro de Wasserstein-2 de n normais 1-D por dimensão de ação.

    means, stds : (n, A). weights : (n,) ou None (None = todos os estados com a mesma importância,
    que é a hipótese do slide 7). Em forma fechada: média ponderada das médias e média ponderada
    dos desvios padrão. Retorna (mean (A,), std (A,)).
    """
    means, stds = np.asarray(means, dtype=float), np.asarray(stds, dtype=float)
    w = np.full(len(means), 1.0 / len(means)) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    return (w[:, None] * means).sum(axis=0), (w[:, None] * stds).sum(axis=0)


def compute_region_distributions(policy_means, policy_stds, labels, n_regions, weights=None):
    """
    Distribuição normal representativa (baricentro) de cada região, para cada dimensão de ação.

    policy_means, policy_stds : (N, A) distribuição da política original em cada estado.
    labels                    : (N,) região de cada estado.
    Retorna dict com: 'means' (K, A), 'stds' (K, A), 'counts' (K,) e
    'dispersion' (K, A) = W2 médio entre as distribuições da região e o seu baricentro
    (quanto menor, mais homogênea a região) e 'spread' (K, A) = desvio padrão das médias dos estados da região
    (o quanto os estados da região diferem entre si na ação média).
    """
    policy_means, policy_stds, labels = np.asarray(policy_means), np.asarray(policy_stds), np.asarray(labels)
    A = policy_means.shape[1]
    means, stds = np.full((n_regions, A), np.nan), np.full((n_regions, A), np.nan)
    dispersion, counts = np.full((n_regions, A), np.nan), np.zeros(n_regions, dtype=int)
    spread = np.full((n_regions, A), np.nan)

    for j in range(n_regions):
        members = np.where(labels == j)[0]
        counts[j] = len(members)
        if len(members) == 0:
            continue
        w = None if weights is None else np.asarray(weights)[members]
        means[j], stds[j] = wasserstein_barycenter_normal(policy_means[members], policy_stds[members], w)
        dispersion[j] = wasserstein2_normal(policy_means[members], policy_stds[members], means[j], stds[j]).mean(axis=0)
        spread[j] = policy_means[members].std(axis=0)

    return {'means': means, 'stds': stds, 'counts': counts, 'dispersion': dispersion, 'spread': spread}


# --------------------------------------------------------------------------------------
# 4) Fronteiras entre regiões (regressão linear por par de regiões)
# --------------------------------------------------------------------------------------

def fit_region_boundaries(states, shapley_points, labels, train_idx, centroids=None, n_boundary=100,
                          boundary_method='svm', random_state=0, regressor_cls=LinearRegression,
                          regressor_kwargs=None, verbose=True, timer=None, target_labels=None):
    """
    Uma regressão linear por par de regiões (a, b), como nos notebooks originais:
    f_ab(s) > 0 vota na região a, caso contrário na região b.

    Estados de fronteira (os n_boundary mais próximos da fronteira em cada região, no espaço de Shapley):
      boundary_method='svm'      : distância ao hiperplano de um SVM linear entre as duas regiões
                                   (o mesmo critério dos notebooks originais);
      boundary_method='centroid' : | ||x - mu_a|| - ||x - mu_b|| |, a Eq. (6) do artigo (mais rápido;
                                   exige centroids).
    target_labels : rótulos que as regressões devem imitar (candidatos e alvo +1/-1). Por padrão são os próprios
                    `labels` (regiões do k-means). No caso discreto são as ações do agente, enquanto `labels` são
                    os clusters já associados a ações e só entram na seleção dos estados de fronteira.
    Retorna (pair_models, boundary_indices): {(a, b): (coef (F,), intercepto)} e {(a, b): índices usados}.
    """
    if boundary_method not in ('svm', 'centroid'):
        raise ValueError("boundary_method deve ser 'svm' ou 'centroid'.")
    if boundary_method == 'centroid' and centroids is None:
        raise ValueError("boundary_method='centroid' exige centroids.")

    states, shapley_points, labels = np.asarray(states), np.asarray(shapley_points), np.asarray(labels)
    train_idx = np.asarray(train_idx)
    target = labels if target_labels is None else np.asarray(target_labels)
    n_regions = int(max(labels.max(), target.max())) + 1
    regressor_kwargs = regressor_kwargs or {}

    pair_models, boundary_indices = {}, {}
    pairs = list(combinations(range(n_regions), 2))

    for a, b in tqdm_label(pairs, 'Fitting boundaries'):
        candidates = {r: train_idx[target[train_idx] == r] for r in (a, b)}
        if any(len(c) == 0 for c in candidates.values()):
            if verbose:
                print(f"Par ({a}, {b}) ignorado: região sem estados de treino.")
            continue

        with _stage(timer, 'fronteiras/seleção de estados de fronteira'):
            if boundary_method == 'svm':
                in_pair = train_idx[np.isin(labels[train_idx], [a, b])]
                if len(np.unique(labels[in_pair])) < 2:
                    # Sem duas classes o SVM não existe: usa os primeiros estados de cada região
                    distance = lambda idx: np.arange(len(idx), dtype=float)
                else:
                    clf = SVC(kernel='linear', random_state=random_state).fit(shapley_points[in_pair], labels[in_pair])
                    distance = lambda idx: np.abs(clf.decision_function(shapley_points[idx]))
            else:
                distance = lambda idx: np.abs(np.linalg.norm(shapley_points[idx] - centroids[a], axis=1) -
                                              np.linalg.norm(shapley_points[idx] - centroids[b], axis=1))

            idx = np.concatenate([candidates[r][np.argsort(distance(candidates[r]))[:n_boundary]] for r in (a, b)])

        X = states[idx]
        y = np.where(target[idx] == a, 1.0, -1.0)
        # As duas regiões contam igualmente, mesmo que uma tenha menos estados.
        sample_weight = np.where(y > 0, 0.5 / np.sum(y > 0), 0.5 / np.sum(y < 0))

        with _stage(timer, 'fronteiras/regressão linear'):
            reg = regressor_cls(**regressor_kwargs).fit(X, y, sample_weight=sample_weight)
        pair_models[(a, b)] = (np.asarray(reg.coef_, dtype=float).reshape(-1), float(reg.intercept_))
        boundary_indices[(a, b)] = idx

    return pair_models, boundary_indices


# --------------------------------------------------------------------------------------
# 5) A política interpretável contínua
# --------------------------------------------------------------------------------------

class InterpretableContinuousPolicy:
    """
    Política interpretável do SILVER para ações contínuas.

      1. Região  : votação um-contra-um entre as regressões lineares f_ab(s) (iguais às do original).
      2. Ação    : média do baricentro de Wasserstein da região (ou uma amostra dele, se deterministic=False),
                   limitada aos limites do espaço de ações.

    Só usa numpy (sem sklearn/torch para decidir) e implementa predict() no formato do Stable-Baselines3,
    logo funciona direto com PolicyEvaluator.evaluate_policy (evaluation.py).
    As equações valem para as observações da mesma escala usada no ajuste (por padrão, normalizadas
    pelo VecNormalize); use to_raw_space() para obter as equações em unidades originais.
    """

    def __init__(self, pair_models, region_means, region_stds, action_low=None, action_high=None,
                 feature_names=None, action_names=None, seed=None):
        self.pair_models = {tuple(k): (np.asarray(w, dtype=float), float(b)) for k, (w, b) in pair_models.items()}
        self.region_means = np.asarray(region_means, dtype=float)
        self.region_stds = np.asarray(region_stds, dtype=float)
        self.n_regions, self.action_dim = self.region_means.shape
        self.action_low = None if action_low is None else np.asarray(action_low, dtype=float)
        self.action_high = None if action_high is None else np.asarray(action_high, dtype=float)
        self.n_features = len(next(iter(self.pair_models.values()))[0]) if self.pair_models else None
        self.feature_names = list(feature_names) if feature_names is not None else \
            [f"s{i}" for i in range(self.n_features or 0)]
        self.action_names = list(action_names) if action_names is not None else \
            [f"a{d}" for d in range(self.action_dim)]
        self.seed = seed
        self._rng = np.random.default_rng(seed)   # só é usado com deterministic=False

        # Matrizes para decidir a região sem laço em Python (mesma conta, mais rápida)
        pairs = list(self.pair_models)
        self._W = np.stack([self.pair_models[p][0] for p in pairs], axis=1) if pairs else None   # (F, P)
        self._c = np.array([self.pair_models[p][1] for p in pairs])                               # (P,)
        self._Pa = np.zeros((len(pairs), self.n_regions))
        self._Pb = np.zeros((len(pairs), self.n_regions))
        for i, (a, b) in enumerate(pairs):
            self._Pa[i, a] = 1.0
            self._Pb[i, b] = 1.0

    def predict_region(self, obs):
        """Região escolhida para cada observação: (N,) (ou (N, 8) -> (N,))."""
        obs = np.atleast_2d(np.asarray(obs, dtype=np.float64))
        if self._W is None:
            return np.zeros(len(obs), dtype=int)
        f = obs @ self._W + self._c                      # (N, P): f_ab(s) de todos os pares
        positive = f > 0
        votes = positive @ self._Pa + (~positive) @ self._Pb
        scores = f @ self._Pa - f @ self._Pb

        # O desempate fica entre -1/3 e 1/3, então nunca supera um voto inteiro.
        tie_break = scores / (3 * (np.abs(scores) + 1))
        return np.argmax(votes + tie_break, axis=1)

    def predict_vector(self, observation, deterministic=True):
        """Ação como vetor (N, A) (ou (A,) para uma observação só): média da região, cortada nos limites."""
        obs = np.asarray(observation, dtype=np.float32)
        single = obs.ndim == 1
        regions = self.predict_region(obs)

        action = self.region_means[regions].copy()
        if not deterministic:
            action += self.region_stds[regions] * self._rng.standard_normal(action.shape)
        if self.action_low is not None:
            action = np.clip(action, self.action_low, self.action_high)

        action = action.astype(np.float32)
        return action[0] if single else action

    def predict(self, observation, state=None, episode_start=None, deterministic=True):
        """Mesma assinatura do model.predict do SB3: retorna (ações, state)."""
        return self.predict_vector(observation, deterministic=deterministic), state

    def to_raw_space(self, obs_mean, obs_var, epsilon=1e-8):
        """
        Reescreve as fronteiras em unidades originais, desfazendo obs_norm = (obs - mean) / sqrt(var + eps)
        (VecNormalize: use vec_env.obs_rms.mean, vec_env.obs_rms.var, vec_env.epsilon).
        Não considera o clip_obs do VecNormalize. Retorna uma nova política.
        """
        scale = np.sqrt(np.asarray(obs_var, dtype=float) + epsilon)
        mean = np.asarray(obs_mean, dtype=float)
        raw = {k: (w / scale, b - float(np.sum(w * mean / scale))) for k, (w, b) in self.pair_models.items()}
        return type(self)(raw, self.region_means, self.region_stds, self.action_low,
                          self.action_high, self.feature_names, self.action_names, seed=self.seed)

    def region_name(self, region):
        """Nome curto da região, com a ação média dela."""
        acts = ", ".join(f"{n}={m:+.2f}" for n, m in zip(self.action_names, self.region_means[region]))
        return f"R{region} ({acts})"

    def boundary_rows(self):
        """Uma linha por fronteira: par, intercepto e coeficientes (para montar um DataFrame)."""
        rows = []
        for (a, b), (w, c) in self.pair_models.items():
            labels = getattr(self, 'region_labels', None)
            pair = f"{labels[a]} vs {labels[b]}" if labels is not None else f"R{a} vs R{b}"
            rows.append({'par': pair, 'intercepto': c, **dict(zip(self.feature_names, w))})
        return rows

    def describe(self):
        """Texto com as regiões (distribuição representativa) e as equações das fronteiras."""
        lines = ["Regiões (baricentro de Wasserstein por dimensão de ação):"]
        for r in range(self.n_regions):
            dist = "; ".join(f"{n} ~ N({m:+.3f}, {s:.3f})" for n, m, s in
                             zip(self.action_names, self.region_means[r], self.region_stds[r]))
            lines.append(f"  R{r}: {dist}")
        lines.append("\nFronteiras: f_ab(s) > 0 vota em R_a, caso contrário em R_b; vence a região com mais votos.")
        for (a, b), (w, c) in self.pair_models.items():
            terms = " ".join(f"{coef:+.4f}*{name}" for coef, name in zip(w, self.feature_names))
            lines.append(f"  f_{a}{b}(s) = {c:+.4f} {terms}")
        return "\n".join(lines)


# --------------------------------------------------------------------------------------
# 6) Pipeline completo e métricas
# --------------------------------------------------------------------------------------

def fit_silver_continuous(states, shapley_points, policy_means, policy_stds, train_idx, n_regions=None,
                          region_method='fixed', k_min=2, k_max=20, n_boundary=100, boundary_method='svm',
                          action_low=None, action_high=None, feature_names=None, action_names=None,
                          region_weights=None, random_state=0, kmeans_n_init=10, verbose=True, timer=None):
    """
    SILVER para ações contínuas: regiões (k-means no espaço de Shapley) -> distribuição representativa de
    cada região (baricentro de Wasserstein) -> fronteiras lineares no espaço de estados.

    Tudo é ajustado só com os estados de train_idx. Retorna (InterpretableContinuousPolicy, info), com
    info['labels'] (região de cada estado), info['kmeans'], info['k_info'], info['regions'] (saída de
    compute_region_distributions) e info['boundary_indices'].
    timer : StageTimer opcional; registra as etapas 'regiões', 'baricentros' e 'fronteiras' (com subetapas).
    """
    states, shapley_points = np.asarray(states), np.asarray(shapley_points)
    policy_means, policy_stds, train_idx = np.asarray(policy_means), np.asarray(policy_stds), np.asarray(train_idx)

    with _stage(timer, 'regiões'):
        kmeans, k_info = cluster_shapley_regions(shapley_points[train_idx], n_regions=n_regions,
                                                 region_method=region_method, k_min=k_min, k_max=k_max,
                                                 random_state=random_state, n_init=kmeans_n_init, timer=timer)
        k = kmeans.n_clusters
        labels = kmeans.predict(shapley_points)

    weights = None if region_weights is None else np.asarray(region_weights)[train_idx]
    with _stage(timer, 'baricentros'):
        regions = compute_region_distributions(policy_means[train_idx], policy_stds[train_idx], labels[train_idx], k,
                                               weights=weights)

    with _stage(timer, 'fronteiras'):
        pair_models, boundary_indices = fit_region_boundaries(
            states, shapley_points, labels, train_idx, centroids=kmeans.cluster_centers_, n_boundary=n_boundary,
            boundary_method=boundary_method, random_state=random_state, verbose=verbose, timer=timer)

    policy = InterpretableContinuousPolicy(pair_models, regions['means'], regions['stds'], action_low, action_high,
                                           feature_names, action_names, seed=random_state)
    info = {'kmeans': kmeans, 'labels': labels, 'k_info': k_info, 'regions': regions,
            'boundary_indices': boundary_indices}
    if verbose:
        print(f"K = {k} regiões ({k_info['method']}); {len(pair_models)} fronteiras lineares.")
    return policy, info


def continuous_policy_fidelity(reference_actions, policy_actions):
    """RMSE, MAE e R² por dimensão de ação entre a política original e a interpretável."""
    ref, pol = np.asarray(reference_actions, dtype=float), np.asarray(policy_actions, dtype=float)
    err = pol - ref
    ss_res = (err ** 2).sum(axis=0)
    ss_tot = ((ref - ref.mean(axis=0)) ** 2).sum(axis=0)
    return {'rmse': np.sqrt((err ** 2).mean(axis=0)), 'mae': np.abs(err).mean(axis=0),
            'r2': 1.0 - ss_res / np.maximum(ss_tot, 1e-12)}


# --------------------------------------------------------------------------------------
# 7) Fidelidade para ações contínuas: tolerância e distância de Wasserstein
# --------------------------------------------------------------------------------------
# A acurácia do artigo (mesma ação discreta) não se aplica quando as ações são contínuas, porque a
# política interpretável e a original quase nunca produzem valores idênticos. Duas medidas a substituem:
#
#  (1) Fidelidade por tolerância: fração de estados em que |ação interpretável - ação original| <= eps.
#      É a acurácia do artigo com "mesma ação" trocado por "ação equivalente dentro de eps". Vale para
#      cada dimensão e para todas ao mesmo tempo (joint). eps pode ser absoluto (em unidades de ação) ou
#      relativo ao desvio padrão da política em cada estado (eps = k * sigma(s)).
#
#  (2) Fidelidade de Wasserstein: distância W2 entre a distribuição da política original no estado,
#      N(mu(s), sigma(s)), e a distribuição representativa (baricentro) da região escolhida pela política
#      interpretável. Diferente do erro de ação, usa também o desvio padrão. Por dimensão:
#      W2 = sqrt((mu - m_r)^2 + (sigma - s_r)^2); entre as dimensões (covariância diagonal), W2^2 soma.
#      O "skill" = 1 - E[W2^2] / E[W2_base^2] compara com a política trivial de uma região só (baricentro
#      global): 1 = perfeito, 0 = não melhor que a região única (análogo ao R²).

def tolerance_fidelity(reference_actions, policy_actions, tolerance):
    """
    Fidelidade por tolerância.

    tolerance : escalar, (A,) ou (N, A) (ex.: k * desvio padrão da política em cada estado).
    Retorna {'per_dim': (A,), 'joint': escalar} com a fração de estados dentro da tolerância.
    """
    ref, pol = np.asarray(reference_actions, dtype=float), np.asarray(policy_actions, dtype=float)
    tol = np.broadcast_to(np.asarray(tolerance, dtype=float), ref.shape)
    within = np.abs(pol - ref) <= tol
    return {'per_dim': within.mean(axis=0), 'joint': float(within.all(axis=1).mean())}


def tolerance_fidelity_curve(reference_actions, policy_actions, tolerances):
    """
    Fidelidade por tolerância para vários eps absolutos (curva eps x fidelidade).
    Retorna {'tolerances': (T,), 'joint': (T,), 'per_dim': (T, A)}.
    """
    tolerances = np.asarray(tolerances, dtype=float)
    results = [tolerance_fidelity(reference_actions, policy_actions, eps) for eps in tolerances]
    return {'tolerances': tolerances, 'joint': np.array([r['joint'] for r in results]),
            'per_dim': np.array([r['per_dim'] for r in results])}


def wasserstein_fidelity(policy_means, policy_stds, region_means, region_stds, regions, baseline=None):
    """
    Fidelidade de Wasserstein entre a política original e a região escolhida pela interpretável.

    policy_means, policy_stds : (N, A) distribuição da política original em cada estado.
    region_means, region_stds : (K, A) baricentros das regiões.   regions : (N,) região escolhida.
    baseline                  : (média (A,), desvio (A,)) da política trivial de uma região só; se None, usa
                                o baricentro global dos próprios estados dados (o ideal é passar o dos de treino).
    Retorna dict com 'w2' (N, A), 'w2_joint' (N,), 'mean'/'median'/'p90' por dimensão, 'joint_mean',
    'baseline_mean' (W2 médio da política trivial) e 'skill' por dimensão (ver comentário acima).
    """
    policy_means, policy_stds = np.asarray(policy_means, dtype=float), np.asarray(policy_stds, dtype=float)
    regions = np.asarray(regions)

    w2 = wasserstein2_normal(policy_means, policy_stds, np.asarray(region_means)[regions],
                             np.asarray(region_stds)[regions])
    if baseline is None:
        baseline = wasserstein_barycenter_normal(policy_means, policy_stds)
    w2_base = wasserstein2_normal(policy_means, policy_stds, baseline[0], baseline[1])

    return {'w2': w2, 'w2_joint': np.sqrt((w2 ** 2).sum(axis=1)),
            'mean': w2.mean(axis=0), 'median': np.median(w2, axis=0), 'p90': np.percentile(w2, 90, axis=0),
            'joint_mean': float(np.sqrt((w2 ** 2).sum(axis=1)).mean()),
            'baseline_mean': w2_base.mean(axis=0),
            'skill': 1.0 - (w2 ** 2).mean(axis=0) / np.maximum((w2_base ** 2).mean(axis=0), 1e-12)}


def continuous_fidelity_report(policy, observations, original_actions, policy_means, policy_stds,
                               tolerance_std_mult=1.0, tolerance_abs=0.25, baseline=None):
    """
    Todas as medidas de fidelidade da política interpretável contra a original, nos estados dados.

    observations     : (N, F) estados (na escala usada no ajuste).
    original_actions : (N, A) ação determinística da política original (ex.: model.predict).
    policy_means/stds: (N, A) distribuição da política original nesses estados.
    tolerance_std_mult : eps relativo = tolerance_std_mult * sigma(s) (por estado e dimensão).
    tolerance_abs      : eps absoluto, em unidades de ação (o espaço de ações do LunarLander tem largura 2).
    Retorna dict: 'regions', 'actions', 'action_error' (rmse/mae/r2), 'tolerance_std', 'tolerance_abs'
    (cada um com 'per_dim' e 'joint') e 'wasserstein' (ver wasserstein_fidelity).
    """
    regions = policy.predict_region(observations)
    actions = policy.predict_vector(observations)
    return {
        'regions': regions,
        'actions': actions,
        'action_error': continuous_policy_fidelity(original_actions, actions),
        'tolerance_std': tolerance_fidelity(original_actions, actions,
                                            tolerance_std_mult * np.asarray(policy_stds, dtype=float)),
        'tolerance_abs': tolerance_fidelity(original_actions, actions, tolerance_abs),
        'wasserstein': wasserstein_fidelity(policy_means, policy_stds, policy.region_means, policy.region_stds,
                                            regions, baseline=baseline),
    }


# --------------------------------------------------------------------------------------
# 8) Reprodutibilidade
# --------------------------------------------------------------------------------------

def set_global_seed(seed, deterministic_torch=False):
    """
    Fixa TODAS as fontes globais de aleatoriedade com a mesma semente: random (Python), numpy, torch (CPU e
    todas as GPUs). Use no começo de cada notebook, com a mesma semente (1234).

    O A2C do SB3 e o make_vec_env ainda precisam receber seed=seed (semeiam a rede, as amostras de ação e o
    ambiente), e sklearn/train_test_split precisam de random_state=seed.
    PYTHONHASHSEED só tem efeito em processos iniciados depois (ele não muda o interpretador atual).
    deterministic_torch=True também força algoritmos determinísticos no torch (mais lento; relevante em GPU).
    """
    import os
    import random
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)
    if deterministic_torch:
        th.backends.cudnn.deterministic = True
        th.backends.cudnn.benchmark = False
        th.use_deterministic_algorithms(True, warn_only=True)


# --------------------------------------------------------------------------------------
# 9) Tempo de geração da política (complexidade de tempo do processo)
# --------------------------------------------------------------------------------------
import time
from contextlib import contextmanager, nullcontext


class StageTimer:
    """
    Cronometra as etapas do processo de GERAR a política interpretável (relógio de parede).

    Convenções de nome:
      'nome'        etapa de nível superior (conta no total);
      'nome/sub'    subetapa de uma etapa de nível superior (detalhe; não soma de novo no total);
      'ref: nome'   etapa de referência (ex.: treino do agente), mostrada mas fora do total.
    Etapas com o mesmo nome acumulam o tempo.
    """

    def __init__(self):
        self.times, self.notes, self._order = {}, {}, []

    def _touch(self, name):
        if name not in self._order:
            self._order.append(name)

    @contextmanager
    def stage(self, name):
        self._touch(name)
        start = time.perf_counter()
        try:
            yield
        finally:
            self.times[name] = self.times.get(name, 0.0) + time.perf_counter() - start

    def add(self, name, seconds, note=''):
        """Registra um tempo medido em outro lugar (ex.: guardado junto com um cache)."""
        self._touch(name)
        self.times[name] = self.times.get(name, 0.0) + float(seconds)
        if note:
            self.notes[name] = note

    @staticmethod
    def _counts(name):
        return '/' not in name and not name.startswith('ref:')

    def total(self, names=None):
        """Soma das etapas de nível superior (sem subetapas e sem 'ref:'); `names` restringe a essas etapas."""
        return sum(t for n, t in self.times.items() if self._counts(n) and (names is None or n in names))

    def to_frame(self):
        """Tabela (pandas) com tempo e % do total de cada etapa, subetapas recuadas."""
        import pandas as pd
        total = self.total()
        rows = []
        for name in self._order:
            if name not in self.times:
                continue
            t, counts = self.times[name], self._counts(name)
            label = ('    ↳ ' + name.split('/', 1)[1]) if '/' in name else name
            rows.append({'etapa': label, 'tempo (s)': t, '% do total': 100.0 * t / total if counts and total else np.nan,
                         'obs': self.notes.get(name, '')})
        rows.append({'etapa': 'TOTAL (geração da política)', 'tempo (s)': total, '% do total': 100.0, 'obs': ''})
        return pd.DataFrame(rows).set_index('etapa')


def _stage(timer, name):
    """timer.stage(name), ou um contexto vazio se não houver timer."""
    return nullcontext() if timer is None else timer.stage(name)


def make_synthetic_cache(n_states, n_features, action_dim, seed=0, decimals=2, hidden=32):
    """
    Cache sintético no formato de prepare_continuous_pi_C, para medir o custo do algoritmo sem ambiente/rede:
    estados arredondados (como em get_state_dist), probabilidades aleatórias e uma política gaussiana suave.
    """
    rng = np.random.default_rng(seed)
    states = np.round(rng.normal(size=(int(n_states * 1.1) + 10, n_features)), decimals).astype(np.float32)
    states = np.unique(states, axis=0)
    states = states[rng.permutation(len(states))[:n_states]]

    w1, w2 = rng.normal(size=(n_features, hidden)), rng.normal(size=(hidden, action_dim)) / np.sqrt(hidden)
    w3 = rng.normal(size=(n_features, action_dim)) / np.sqrt(n_features)
    mean = 1.2 * np.tanh(np.tanh(states @ w1) @ w2)
    std = 0.25 + 0.1 * np.abs(np.tanh(states @ w3))
    probs = rng.random(len(states)) + 1e-3
    return {'all_states': states, 'weights': probs / probs.sum(), 'mu_all': mean, 'sd_all': std,
            'explain': states, 'mu_exp': mean, 'sd_exp': std}


# --------------------------------------------------------------------------------------
# 10) Os três ambientes: LunarLander discreto, discretizado e contínuo (mesmo pipeline)
# --------------------------------------------------------------------------------------
# No discreto e no discretizado as "regiões" são as próprias ações (K = nº de ações) e cada ação é um vetor
# (motor principal, motor lateral) de FlatDiscretizeWrapper.ACTION_MAP, com desvio padrão 0. Assim as três
# versões podem ser comparadas com as mesmas métricas (tolerância, Wasserstein, retorno) e a mesma tabela de
# regiões. A política parcial usa a mesma mistura da Eq. (3) do artigo (média ponderada das probabilidades),
# em versão vetorizada, no lugar do get_pi_C original (que continua disponível e dá o mesmo resultado).

LUNARLANDER_ACTION_NAMES = ['nada', 'motor esquerdo', 'motor principal', 'motor direito']
LUNARLANDER_FEATURE_NAMES = ['x', 'y', 'vx', 'vy', 'angulo', 'vel_angular', 'perna_esq', 'perna_dir']


def make_lunarlander_env(kind):
    """'discrete' | 'discretized' | 'continuous' -> ambiente do LunarLander (sem VecEnv)."""
    if kind == 'discrete':
        return gym.make("LunarLander-v3")
    env = gym.make("LunarLander-v3", continuous=True)
    if kind == 'continuous':
        return env
    if kind == 'discretized':
        return FlatDiscretizeWrapper(env)
    raise ValueError("kind deve ser 'discrete', 'discretized' ou 'continuous'.")


def _policy_probs(model, states):
    """Probabilidades de ação (N, n_actions), float64, de uma política categórica do SB3."""
    states = np.asarray(_to_numpy(states), dtype=np.float32)
    with th.no_grad():
        distribution = model.policy.get_distribution(th.as_tensor(states, device=model.device)).distribution
    if not hasattr(distribution, 'probs'):
        raise TypeError("A política não é categórica. Para ações contínuas use prepare_continuous_pi_C.")
    return _to_numpy(distribution.probs).astype(np.float64)


def prepare_discrete_pi_C(model, state_dist, states_to_explain):
    """Igual a prepare_continuous_pi_C, mas com as probabilidades de ação (o 'desvio' fica 0 e é ignorado)."""
    keys = list(state_dist.keys())
    all_states = np.asarray(keys, dtype=np.float32).reshape(len(keys), -1)
    explain = np.asarray(_to_numpy(states_to_explain), dtype=np.float32)
    probs_all, probs_exp = _policy_probs(model, all_states), _policy_probs(model, explain)
    return {'all_states': all_states, 'weights': np.asarray(list(state_dist.values()), dtype=np.float64) + 1e-16,
            'mu_all': probs_all, 'sd_all': np.zeros_like(probs_all),
            'explain': explain, 'mu_exp': probs_exp, 'sd_exp': np.zeros_like(probs_exp)}


def get_all_pi_C_discrete(model, state_dist, states_to_explain, timer=None):
    """pi_C(a|s_C) de todas as coalizões, para política categórica. Retorna {C: (probs (N, n_actions), lixo)}."""
    with _stage(timer, 'pi_C/forward da política'):
        cache = prepare_discrete_pi_C(model, state_dist, states_to_explain)
    return get_all_pi_C_from_cache(cache, timer)


class InterpretableDiscretePolicy(InterpretableContinuousPolicy):
    """
    Política interpretável do SILVER original (ações discretas): votação um-contra-um entre as regressões
    lineares dos pares de ações; devolve o índice da ação, como o predict do SB3 para espaços discretos.
    region_means guarda o vetor (principal, lateral) de cada ação e region_stds é 0, o que permite comparar
    com a versão contínua (predict_vector devolve esse vetor).
    """

    def __init__(self, pair_models, region_means, region_stds=None, action_low=None, action_high=None,
                 feature_names=None, action_names=None, region_labels=None, seed=None):
        region_means = np.asarray(region_means, dtype=float)
        super().__init__(pair_models, region_means, np.zeros_like(region_means) if region_stds is None else region_stds,
                         action_low, action_high, feature_names, action_names, seed=seed)
        self.region_labels = list(region_labels) if region_labels is not None else \
            [f"ação {r}" for r in range(self.n_regions)]

    def to_raw_space(self, obs_mean, obs_var, epsilon=1e-8):
        scale = np.sqrt(np.asarray(obs_var, dtype=float) + epsilon)
        mean = np.asarray(obs_mean, dtype=float)
        raw = {k: (w / scale, b - float(np.sum(w * mean / scale))) for k, (w, b) in self.pair_models.items()}
        return InterpretableDiscretePolicy(raw, self.region_means, self.region_stds, self.action_low, self.action_high,
                                           self.feature_names, self.action_names, self.region_labels, self.seed)

    def predict(self, observation, state=None, episode_start=None, deterministic=True):
        obs = np.asarray(observation, dtype=np.float32)
        regions = self.predict_region(obs)
        return (int(regions[0]) if obs.ndim == 1 else regions.astype(np.int64)), state


def fit_silver_discrete(states, shapley_points, rl_actions, train_idx, n_actions, action_map, n_boundary=100,
                        boundary_method='svm', random_state=0, feature_names=None, action_labels=None,
                        kmeans_n_init=10, verbose=True, timer=None):
    """
    SILVER original (ações discretas), como nos notebooks LunarLander_*: k-means com K = nº de ações, cada
    cluster associado a uma ação (húngaro), estados de fronteira pelo SVM e uma regressão linear por par de
    ações que imita as ações do agente (rl_actions).
    Retorna (InterpretableDiscretePolicy, info) com info['labels'], ['kmeans'], ['contingency'],
    ['cluster_to_action'], ['boundary_indices'] e ['k_info'].
    """
    from scipy.optimize import linear_sum_assignment

    states, shapley_points = np.asarray(states), np.asarray(shapley_points)
    rl_actions, train_idx = np.asarray(rl_actions).astype(int), np.asarray(train_idx)

    with _stage(timer, 'regiões'):
        with _stage(timer, 'regiões/k-means final'):
            kmeans = KMeans(n_clusters=n_actions, random_state=random_state, n_init=kmeans_n_init).fit(
                shapley_points[train_idx])

        contingency = np.zeros((n_actions, n_actions), dtype=int)           # (cluster, ação do agente)
        np.add.at(contingency, (kmeans.labels_, rl_actions[train_idx]), 1)
        cluster_ids, action_ids = linear_sum_assignment(contingency, maximize=True)
        cluster_to_action = np.empty(n_actions, dtype=int)
        cluster_to_action[cluster_ids] = action_ids
        labels = cluster_to_action[kmeans.predict(shapley_points)]           # ação associada ao cluster de cada estado

    with _stage(timer, 'fronteiras'):
        centroids_by_action = kmeans.cluster_centers_[np.argsort(cluster_to_action)]
        pair_models, boundary_indices = fit_region_boundaries(
            states, shapley_points, labels, train_idx, centroids=centroids_by_action, n_boundary=n_boundary,
            boundary_method=boundary_method, random_state=random_state, verbose=verbose, timer=timer,
            target_labels=rl_actions)

    action_map = np.asarray(action_map, dtype=float)
    policy = InterpretableDiscretePolicy(pair_models, action_map, None, action_map.min(axis=0), action_map.max(axis=0),
                                         feature_names, ['principal', 'lateral'], action_labels, seed=random_state)
    info = {'kmeans': kmeans, 'labels': labels, 'contingency': contingency, 'cluster_to_action': cluster_to_action,
            'boundary_indices': boundary_indices, 'k_info': {'method': 'fixed', 'k': n_actions}}
    if verbose:
        print(f"K = {n_actions} ações; {len(pair_models)} fronteiras lineares.")
    return policy, info


def generate_silver_policy(kind, model, vec_env, seed=1234, sample_size=1e4, test_size=0.2, n_regions=None,
                           region_method='fixed', k_min=2, k_max=20, include_std=False, n_boundary=100,
                           boundary_method='svm', cache_path=None, feature_names=None, action_names=None,
                           timer=None, verbose=True):
    """
    Processo completo de GERAR a política interpretável de um agente já treinado, para os três ambientes:
    amostragem de estados -> pi_C (2^F coalizões) -> Shapley -> regiões -> baricentros -> fronteiras.

    kind : 'discrete' | 'discretized' (K = nº de ações, SILVER original) | 'continuous' (n_regions / cotovelo).
    O ambiente é reiniciado com `seed` antes de amostrar estados, para a amostra não depender de quanto o
    ambiente foi usado antes (treino, ou modelo carregado do disco).
    cache_path : pickle com pi_C (e o tempo medido para calculá-lo), reaproveitado só se os estados forem idênticos.

    Retorna um dicionário com a política ('policy'), 'info', 'states', 'shapley_point', 'train_idx', 'test_idx',
    'state_dist', 'states_to_explain' e 'pi_Cs' (para conferir contra o get_pi_C original),
    'reference_actions' (ações do agente como vetores (N, 2)), 'policy_means'/'policy_stds' (N, 2), 'baseline'
    (região única, para o skill de Wasserstein), 'rl_actions' (discretos), 'timer' e os nomes usados.
    """
    import os
    import pickle
    from sklearn.model_selection import train_test_split
    from shapley import ContinuousShapley

    if kind not in ('discrete', 'discretized', 'continuous'):
        raise ValueError("kind deve ser 'discrete', 'discretized' ou 'continuous'.")
    is_discrete = kind != 'continuous'
    timer = StageTimer() if timer is None else timer
    feature_names = LUNARLANDER_FEATURE_NAMES if feature_names is None else feature_names
    use_std = bool(include_std) and not is_discrete

    # 1) Amostragem de estados
    vec_env.seed(seed)
    with timer.stage('amostragem de estados'):
        state_dist = get_state_dist(model=model, vec_env=vec_env, sample_size=sample_size)
    global_dist = get_global_dist(state_dist=state_dist, sample_size=len(state_dist))
    states_to_explain = th.tensor(tuple(global_dist.keys()), device=device).squeeze(1)
    states_np = _to_numpy(states_to_explain)

    # 2) pi_C para todas as coalizões (com cache)
    pi_Cs = None
    if cache_path and os.path.exists(cache_path):
        cached = pickle.load(open(cache_path, 'rb'))
        if np.array_equal(cached['states'], states_np):
            pi_Cs = cached['pi_Cs']
            for name in sorted(cached.get('timings', {}), key=lambda n: ('/' in n, n)):
                timer.add(name, cached['timings'][name], note='medido na execução que gerou o cache')
    if pi_Cs is None:
        with timer.stage('pi_C'):
            compute = get_all_pi_C_discrete if is_discrete else get_all_pi_C_continuous
            pi_Cs = compute(model, state_dist, states_to_explain, timer=timer)
        if cache_path:
            timings = {n: s for n, s in timer.times.items() if n.startswith('pi_C')}
            pickle.dump({'states': states_np, 'pi_Cs': pi_Cs, 'timings': timings}, open(cache_path, 'wb'))

    # 3) Shapley
    with timer.stage('Shapley'):
        shapley_result = ContinuousShapley(states_to_explain).run(pi_Cs, include_std=use_std)

    states = shapley_result['states']
    shapley_point = shapley_vectors_continuous(shapley_result, include_std=use_std)
    train_idx, test_idx = train_test_split(np.arange(len(states)), test_size=test_size, random_state=seed)
    full = tuple(range(states.shape[1]))
    agent_actions, _ = model.predict(states, deterministic=True)

    exp = {'kind': kind, 'is_discrete': is_discrete, 'model': model, 'vec_env': vec_env, 'timer': timer,
           'state_dist': state_dist, 'states_to_explain': states_to_explain, 'pi_Cs': pi_Cs,
           'states': states, 'shapley_result': shapley_result, 'shapley_point': shapley_point,
           'train_idx': train_idx, 'test_idx': test_idx, 'feature_names': feature_names}

    if is_discrete:
        action_map = FlatDiscretizeWrapper.ACTION_MAP
        n_actions = int(vec_env.action_space.n)
        action_names = LUNARLANDER_ACTION_NAMES if action_names is None else action_names
        rl_actions = np.asarray(agent_actions).astype(int)
        policy, info = fit_silver_discrete(states, shapley_point, rl_actions, train_idx, n_actions, action_map,
                                           n_boundary=n_boundary, boundary_method=boundary_method,
                                           random_state=seed, feature_names=feature_names,
                                           action_labels=action_names, verbose=verbose, timer=timer)
        policy_means, policy_stds = action_map[rl_actions].astype(float), np.zeros((len(states), action_map.shape[1]))
        exp.update(rl_actions=rl_actions, reference_actions=policy_means.astype(np.float32), action_names=action_names)
    else:
        action_names = ['motor_principal', 'motor_lateral'] if action_names is None else action_names
        policy_means, policy_stds = pi_Cs[full]
        policy, info = fit_silver_continuous(
            states, shapley_point, policy_means, policy_stds, train_idx, n_regions=n_regions,
            region_method=region_method, k_min=k_min, k_max=k_max, n_boundary=n_boundary,
            boundary_method=boundary_method, action_low=vec_env.action_space.low, action_high=vec_env.action_space.high,
            feature_names=feature_names, action_names=action_names, random_state=seed, verbose=verbose, timer=timer)
        exp.update(reference_actions=np.asarray(agent_actions, dtype=np.float32), action_names=action_names)

    exp.update(policy=policy, info=info, policy_means=policy_means, policy_stds=policy_stds,
               baseline=wasserstein_barycenter_normal(policy_means[train_idx], policy_stds[train_idx]))
    return exp


# --------------------------------------------------------------------------------------
# 11) Interpretação física das regiões (LunarLander)
# --------------------------------------------------------------------------------------

def _prob_above(x, mean, std):
    """P(N(mean, std) > x). Com std = 0 (ação discreta) é um degrau ESTRITO: vale 1 só se mean > x."""
    import math
    if std <= 1e-9:
        return 1.0 if mean > x else 0.0
    return 0.5 * (1.0 - math.erf((x - mean) / (std * math.sqrt(2.0))))


def _prob_below(x, mean, std):
    """P(N(mean, std) < x). Com std = 0 é um degrau ESTRITO: vale 1 só se mean < x."""
    import math
    if std <= 1e-9:
        return 1.0 if mean < x else 0.0
    return 0.5 * (1.0 + math.erf((x - mean) / (std * math.sqrt(2.0))))


def lunarlander_region_interpretation(region_means, region_stds, region_labels=None, counts=None, spread=None):
    """
    Tabela (lista de dicts) com o que cada região FAZ no LunarLander, a partir da média e do desvio padrão
    de cada dimensão de ação (principal, lateral). Regras do ambiente contínuo (confira em LunarLander.step):
      motor principal: ligado se a[0] > 0, com potência (clip(a[0], 0, 1) + 1) / 2 (50% a 100%);
      motor lateral  : ligado se |a[1]| > 0.5, esquerdo se a[1] < 0 e direito se a[1] > 0, potência clip(|a[1]|, .5, 1).
    A política interpretável executa a MÉDIA da região ('ação executada'). O desvio padrão mostra o quanto a
    ação poderia variar: as colunas P(...) são as probabilidades de cada motor se a ação fosse sorteada da
    distribuição da região (0 ou 1 nas ações discretas, que têm desvio 0).
    counts : estados por região (opcional). spread : desvio padrão das médias dos estados da região (opcional).
    """
    region_means, region_stds = np.asarray(region_means, dtype=float), np.asarray(region_stds, dtype=float)
    rows = []
    for r in range(len(region_means)):
        (mp, ml), (sp, sl) = region_means[r], region_stds[r]

        main_on = mp > 0
        main_text = f"principal LIGADO ({100 * (np.clip(mp, 0, 1) + 1) / 2:.0f}%)" if main_on else "principal desligado"
        if abs(ml) > 0.5:
            side = 'esquerdo' if ml < 0 else 'direito'
            lateral_text = f"lateral {side} ({100 * np.clip(abs(ml), 0.5, 1):.0f}%)"
        else:
            lateral_text = "lateral desligado"

        p_main = _prob_above(0.0, mp, sp)          # liga só com a > 0 (estrito)
        p_left = _prob_below(-0.5, ml, sl)
        p_right = _prob_above(0.5, ml, sl)

        row = {'região': region_labels[r] if region_labels is not None else f"R{r}"}
        if counts is not None:
            row['estados (treino)'] = int(counts[r])
        row.update({'principal: média': mp, 'principal: desvio': sp, 'lateral: média': ml, 'lateral: desvio': sl})
        if spread is not None:
            row.update({'principal: dispersão entre estados': spread[r][0], 'lateral: dispersão entre estados': spread[r][1]})
        row.update({'ação executada': f"{main_text}; {lateral_text}",
                    'P(principal ligado)': p_main, 'P(lateral esq.)': p_left, 'P(lateral dir.)': p_right,
                    'P(lateral desligado)': max(0.0, 1.0 - p_left - p_right)})
        rows.append(row)
    return rows
