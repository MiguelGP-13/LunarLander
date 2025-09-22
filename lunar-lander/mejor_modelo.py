import numpy as np
import pickle
import gymnasium as gym
from MLP import MLP

def policy (observation, model):
    s = model.forward(observation)
    action = np.argmax(s)
    return action

def run(model, env, imprimir= True):
    observation, info = env.reset()
    ite = 0
    racum = 0
    while True:
        action = policy(observation, model)
        observation, reward, terminated, truncated, info = env.step(action)
        
        racum += reward

        if terminated or truncated:
            r = (racum + 250) / 500
            if imprimir:
                print(racum, r)
            return racum

a = input('Elija, flotante (1) o aterrizar (2)')
if a not in ['1','2']:
    print('Entrada no válida. \nTiene que responder 1 o 2.')
elif a=='1':
    # Cargamo modelo
    with open('./modelo[0.8,0.2,(8, 16, 4)]-gen800-N12-T3-04_21_20_02.pkl','rb') as f:
        lunar_lander = pickle.load(f)
elif a=='2':
    # Cargamo modelo
    with open('./modelo[0.8,0.2,(8, 16, 4)]-gen800-N12-T3-04_21_20_02.pkl','rb') as f:
        lunar_lander = pickle.load(f)

# Juego
env = gym.make("LunarLander-v3", render_mode='human') 
run(lunar_lander, env)
env.close()