"""
Verifica EMPIRICAMENTE a reprodutibilidade do treino do agente (PPO) nas três variantes do LunarLander.

  1. Para cada variante, treina duas vezes com a mesma semente e exige pesos finais idênticos.
  2. Compara, entre as variantes, os pesos INICIAIS da rede (antes do treino). Com a mesma semente, as camadas
     ocultas compartilhadas (mlp_extractor) devem ser idênticas; as camadas de saída diferem de propósito, pois
     o espaço de ações tem tamanho diferente (4 discretas, 4 discretizadas = mesmas ações, 2 contínuas).

Rode na pasta do projeto (precisa de utils.py):  python check_seed_reproducibility.py
Usa CPU de propósito: o gerador de números aleatórios da GPU é outro, então CPU x GPU nunca coincidem.
"""
import numpy as np
import torch as th
import gymnasium as gym
from stable_baselines3 import PPO, A2C

ALGO = PPO   # mesmo algoritmo do notebook (troque por A2C se quiser)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from utils import FlatDiscretizeWrapper, set_global_seed

SEED = 1234
STEPS = 5_000   # curto; aumente para uma checagem mais forte


def build_env(kind):
    if kind == 'discreta':
        return gym.make("LunarLander-v3")
    if kind == 'discretizada':
        return FlatDiscretizeWrapper(gym.make("LunarLander-v3", continuous=True))
    return gym.make("LunarLander-v3", continuous=True)


def train(kind):
    set_global_seed(SEED)
    env = build_env(kind)
    vec_env = make_vec_env(lambda: env, n_envs=1, seed=SEED)
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.)
    model = ALGO("MlpPolicy", vec_env, device="cpu", seed=SEED)
    init = {k: v.detach().clone() for k, v in model.policy.state_dict().items()}
    model.learn(total_timesteps=STEPS)
    final = {k: v.detach().clone() for k, v in model.policy.state_dict().items()}
    return init, final


def max_diff(a, b):
    return max((a[k] - b[k]).abs().max().item() for k in a if k in b and a[k].shape == b[k].shape)


kinds = ['discreta', 'discretizada', 'continua']
inits, ok = {}, True
for kind in kinds:
    init1, final1 = train(kind)
    _, final2 = train(kind)
    diff = max_diff(final1, final2)
    ok &= diff == 0.0
    print(f"[{kind:12s}] duas execuções com a mesma semente -> maior diferença nos pesos finais: {diff:.3e}")
    inits[kind] = init1

print("\nPesos iniciais comparados entre variantes (maior diferença por parâmetro; 0 = idêntico):")
base = inits['discreta']
for kind in kinds[1:]:
    print(f"\n  discreta x {kind}")
    for k in base:
        if k in inits[kind]:
            same_shape = base[k].shape == inits[kind][k].shape
            d = (base[k] - inits[kind][k]).abs().max().item() if same_shape else float('nan')
            print(f"    {k:45s} {'forma diferente' if not same_shape else f'{d:.3e}'}")

print("\nRESULTADO:", "reprodutível (mesma semente -> mesmo treino)" if ok else "NÃO reprodutível: há fonte de aleatoriedade sem semente")
