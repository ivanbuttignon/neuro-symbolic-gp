# Loop per il Genetic Programming
"""
Questo modulo è il "Direttore d'Orchestra": definisce la popolazione, gli operatori genetici 
(Crossover e Mutazione con le logiche Baldwiniane discusse) e orchestra il ciclo evolutivo chiamando 
la funzione di fitness ibrida che abbiamo creato.
"""
import random
import numpy as np
import torch
import torch.nn as nn
from deap import base, creator, tools, algorithms, gp

# Import dei nostri moduli custom
from src.primitives import create_primitive_set
from src.training import train_hybrid

def setup_gp_toolbox(n_features, X_train, y_train, X_val, y_val, train_config):
    """
    Configura e restituisce il toolbox DEAP pronto per l'evoluzione.
    Incapsula i dati e la configurazione di training dentro la funzione di valutazione.
    
    Args:
        n_features (int): Numero di input del problema.
        X_train, y_train, X_val, y_val: Tensori dei dati.
        train_config (dict): Configurazione per GD (lr, epochs, optimizer).
    
    Returns:
        toolbox: Oggetto DEAP configurato.
        pset: PrimitiveSet utilizzato.
    """
    
    # 1. CREAZIONE TIPI (Fitness e Individuo)
    # Se esistono già nel runtime (es. riesecuzione notebook), non ricrearli per evitare warning
    if not hasattr(creator, "FitnessMin"):
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,)) # Minimizziamo la Loss
    if not hasattr(creator, "Individual"):
        creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMin)

    # 2. DEFINIZIONE PRIMITIVE SET
    pset = create_primitive_set(n_features)
    
    # Aggiungiamo il "Terminale Peso" (Ephemeral Constant)
    # Ogni volta che la GP decide di inserire un peso, chiama questa lambda.
    # Genera un valore casuale iniziale tra -1 e 1.
    # NOTA: Questo valore è solo l'inizializzazione ("seed"). Il GD lo cambierà durante il training.
    pset.addEphemeralConstant("W", lambda: random.uniform(-1, 1), float)

    # 3. CONFIGURAZIONE TOOLBOX
    toolbox = base.Toolbox()
    
    # Generazione della popolazione
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=2) # Alberi iniziali piccoli
    toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)

    # 4. DEFINIZIONE FUNZIONE DI FITNESS (Wrapper)
    def eval_neuro_symbolic(individual):
        # Controllo Bloat (Parsimonia):
        # Se l'albero è troppo grande (es. > 50 nodi), penalizziamo duramente.
        # Questo evita che il GD debba ottimizzare reti inutilmente giganti.
        if len(individual) > 50:
            return 1000.0, # Loss altissima finta
            
        # Chiamata al Core Loop di Training (src/training.py)
        # Nota: Qui implementiamo l'effetto BALDWIN. 
        # Passiamo l'individuo (struttura). La funzione train_hybrid istanzia la rete,
        # ottimizza i pesi (senza scriverli nell'individuo DEAP) e ritorna la loss.
        final_loss = train_hybrid(
            individual, 
            pset, 
            X_train, y_train, 
            X_val, y_val, 
            train_config
        )
        
        # Opzionale: Aggiungere penalità leggera per la lunghezza (Occam's Razor)
        # fitness = loss + 0.001 * len(individual)
        
        return final_loss,

    toolbox.register("evaluate", eval_neuro_symbolic)

    # 5. OPERATORI GENETICI (Strategia Neuro-Simbolica)
    toolbox.register("select", tools.selTournament, tournsize=3)
    
    # Crossover: OnePoint
    toolbox.register("mate", gp.cxOnePoint)
    
    # Mutazione: Strategia Mista
    # DEAP non ha un "mutazione mista" nativa, usiamo un wrapper
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    
    def mixed_mutation(individual):
        """Applica stocasticamente uno di tre tipi di mutazione."""
        r = random.random()
        if r < 0.33:
            # Mutazione Strutturale (Inserisce un sotto-albero)
            return gp.mutInsert(individual, pset=pset)
        elif r < 0.66:
            # Mutazione Puntuale (Cambia primitiva, es. Relu -> Tanh)
            return gp.mutNodeReplacement(individual, pset=pset)
        else:
            # Mutazione Distruttiva (Shrink - riduce bloat)
            return gp.mutShrink(individual)

    toolbox.register("mutate", mixed_mutation)

    # 6. VINCOLI STATICI (Bloat Control)
    # Impediamo la creazione di mostri durante crossover/mutazione
    toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=17))
    toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=17))

    return toolbox, pset

def run_neuro_evolution(X_train, y_train, X_val, y_val, 
                       pop_size=50, n_gens=20, 
                       optimizer="adam", lr=0.01, epochs=20,
                       verbose=True):
    """
    Funzione principale per lanciare l'esperimento dal Notebook.
    
    Args:
        optimizer (str): 'adam' o 'sgd' (per il confronto richiesto).
    """
    import operator # Serve per i vincoli altezza
    
    # Configurazione passata al modulo di training
    train_config = {
        'optimizer': optimizer,
        'lr': lr,
        'epochs': epochs,
        'criterion': nn.BCEWithLogitsLoss() # Fisso per classificazione, modificabile per regressione
    }
    
    n_features = X_train.shape[1]
    
    # Setup ambiente
    toolbox, pset = setup_gp_toolbox(
        n_features, X_train, y_train, X_val, y_val, train_config
    )
    
    # Inizializzazione Popolazione
    pop = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(1) # Tiene traccia del miglior individuo assoluto
    
    # Statistiche per il log
    stats_fit = tools.Statistics(lambda ind: ind.fitness.values)
    stats_size = tools.Statistics(len)
    mstats = tools.MultiStatistics(fitness=stats_fit, size=stats_size)
    mstats.register("avg", np.mean)
    mstats.register("std", np.std)
    mstats.register("min", np.min)
    mstats.register("max", np.max)
    
    # Algoritmo Evolutivo Standard (Generational)
    # MuPlusLambda o EaSimple vanno bene. EaSimple è più pulito per iniziare.
    if verbose:
        print(f"--- Start Neuro-Evolution (Opt: {optimizer}, Epochs/Ind: {epochs}) ---")
        
    pop, log = algorithms.eaSimple(
        pop, toolbox, 
        cxpb=0.6,  # Probabilità Crossover
        mutpb=0.3, # Probabilità Mutazione (più alta del solito per esplorare strutture)
        ngen=n_gens, 
        stats=mstats, 
        halloffame=hof, 
        verbose=verbose
    )
    
    return pop, log, hof