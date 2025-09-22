import numpy as np
import pickle
import gymnasium as gym
from MLP import MLP

def policy(observation, model):
    s = model.forward(observation)
    action = np.clip(s, -1, 1)  # Asegurar que la acción esté en el rango adecuado
    return action

def run(model,env, imprimir= True):
    observation, info = env.reset()
    racum = 0
    while True:
        action = policy(observation, model)
        print(action)
        observation, reward, terminated, truncated, info = env.step(action)
        
        racum += reward

        if terminated or truncated:
            r = racum 
            if imprimir:
                print(racum, r)
            return racum
        
# Cargamo modelo
with open('./modelo_walker_5tanh.pkl','rb') as f:
    bipedal_walker = pickle.load(f)

# Juego
env = gym.make("BipedalWalker-v3", render_mode='human') 
run(bipedal_walker, env)
env.close()