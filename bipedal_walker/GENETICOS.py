import random
import multiprocessing


def evaluate_fitness(individual, fitness_func):
    return fitness_func(individual), individual

class AG:
    def __init__ (self, fitness_func, L, pcross, pmut, T, maximo=10, minimo=0, maximizar=True):
        # inicializa atributos de clase (puedes añadir más cosas)
        self.finess_func = fitness_func # función de fitness
        self.L = L # en permutación debe ser igual a len(alphabet)
        self.pcross = pcross # probabilidad de cruce
        self.pmut = pmut # probabilidad de mutación
        self.T = T # parámetro T para selección por torneo
        self.maximo=maximo
        self.minimo = minimo
        self.maximizar = True

    def sort_pop(self, pop, fitness_func, reversed=True):  # ordena población por fitness (reverse=True si queremos maximizar)
        with multiprocessing.Pool() as pool:
            # Evalúa la función de fitness en paralelo
            fitness = pool.starmap(evaluate_fitness, [(ind, fitness_func) for ind in pop])

        # Ordena la población por fitness
        fitness.sort(key=lambda y: y[0], reverse=reversed)
        return [x[0] for x in fitness], [x[1] for x in fitness]

    def select(self, pop): # devuelve un individuo seleccionado por torneo, devuelve una copia para evitar efectos laterales
        # saca T índices aleatorios y se queda con el más bajo (al estar ordenados el más bajo será el mejor)
        indices = random.sample(range(len(pop)), self.T)
        best_index = min(indices)
        return pop[best_index].copy()

    def evolve (self, pop, ngen=100, trace=0, elitism=False, regeneracion=False):
        N = len(pop)
        L = len(pop[0])
        best = pop[0]
        bestf = 0
        if regeneracion:
            estancamiento= 0
            bestf_ant = None
            epsilon= 1e-3
        try:
            for i in range(ngen): # para cada generación
                newpop = []
                f, pop = self.sort_pop(pop, self.finess_func, self.maximizar) # ordena por fitness
                best = pop[0]
                bestf = f[0]
                if elitism: # mantiene los dos mejores
                    newpop.append(pop[0])
                    newpop.append(pop[1])
                while len(newpop) < N:
                    i1 = self.select(pop)
                    i2 = self.select(pop)
                    if random.uniform(0,1) < self.pcross:
                        i1, i2 = self.crossover(i1, i2)
                    if random.uniform(0,1) < self.pmut:
                        i1 = self.mutate(i1)
                        i2 = self.mutate(i2)
                    newpop.append(i1)
                    newpop.append(i2)
                pop = newpop

                if regeneracion:
                    if bestf_ant is not None and abs(bestf - bestf_ant) < epsilon:
                        estancamiento += 1
                    else:
                        estancamiento = 0
                    bestf_ant = bestf
                    if estancamiento > regeneracion:
                        print('Regenerando...')
                        # Reemplazo aleatorio
                        protegidos = int(0.1 * len(pop)) # El 10% mejores nunca regeneran
                        for _ in range(int(0.2 * len(pop))):  # 20% aleatorio
                            idx = random.randint(protegidos, len(pop)-1)
                            pop[idx] = self.create(1)[0]
                        estancamiento=0

                if trace != 0:
                    if (i+1)%trace == 0:
                        print(f"mejor dist {bestf:.4f} \n{best}")
        except KeyboardInterrupt:
            print('Entrenamiento cortado por usuario')
        finally:
            print(f"\nFitness óptimo: {bestf:.3f}")
            print("Mejor individuo", best)
            f, pop = self.sort_pop(pop, self.finess_func, self.maximizar)
            return pop


class AG_walk(AG):
    def create(self, N=100):
        # Crea una población inicial de N individuos usando permutaciones del alfabeto
        pop = []
        for _ in range(N):
            ind = [random.uniform(self.minimo, self.maximo) for _ in range(self.L)]
            pop.append(ind)
        return pop

    def crossover(self, ind1, ind2):
        # Suponiendo que ind1 y ind2 son listas de 3 elementos [KP, KI, KD]
        size = len(ind1)
        
        # Seleccionar un punto de cruce
        point = random.randint(1, size - 1)

        # Crear los hijos intercambiando los valores después del punto de cruce
        child1 = ind1[:point] + ind2[point:]
        child2 = ind2[:point] + ind1[point:]

        return child1, child2

   
    def mutate(self, ind):
        # La mutación consistirá en randomizar hasta n/2 elementos random
        size = len(ind)
        n=random.randint(0,size)//2
        
        elementos=random.sample(range(size),n)
        for i in elementos:
            ind[i] = random.uniform(self.minimo, self.maximo)
        return ind
