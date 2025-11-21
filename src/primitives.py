# Definizione delle operazioni
"""
Questo modulo gestisce la definizione delle operazioni matematiche e logiche. La particolarità 
qui è che tutte le operazioni devono essere compatibili con i tensori di PyTorch per permettere 
alla backpropagation di fluire attraverso l'albero.
"""

import torch
import operator
import numpy as np
from deap import gp

def protected_div(left, right):
    """
    Divisione protetta per evitare errori di divisione per zero o instabilità numerica.
    Se il denominatore è troppo piccolo, restituisce 1.
    """
    # Usiamo un epsilon per la stabilità numerica
    epsilon = 1e-6
    with torch.no_grad():
        # Maschera per individuare valori vicini a zero
        mask = torch.abs(right) < epsilon
    
    # Dove right è ~0, sommiamo epsilon per evitare inf, o ritorniamo 1 (strategia Koza standard)
    # Qui scegliamo di ritornare 1 dove il divisore è 0 per preservare la continuità del grafo
    # Nota: Per mantenere la differenziabilità, non usiamo if/else scalari ma operazioni sui tensori
    return torch.where(mask, torch.ones_like(right), left / (right + epsilon))

def relu(x):
    return torch.relu(x)

def sigmoid(x):
    return torch.sigmoid(x)

def tanh(x):
    return torch.tanh(x)

def create_primitive_set(n_features):
    """
    Crea e restituisce il PrimitiveSet di DEAP configurato per Neuro-Symbolic Regression.
    
    Args:
        n_features (int): Numero di variabili di input (es. 2 per make_moons).
    """
    # "MAIN" è il nome standard del set in DEAP
    pset = gp.PrimitiveSet("MAIN", n_features)

    # --- OPERATORI MATEMATICI (Arity 2) ---
    pset.addPrimitive(torch.add, 2, name="add")
    pset.addPrimitive(torch.sub, 2, name="sub")
    pset.addPrimitive(torch.mul, 2, name="mul")
    # pset.addPrimitive(protected_div, 2, name="div") # Opzionale: spesso instabile per NN, meglio evitare divisioni profonde

    # --- FUNZIONI DI ATTIVAZIONE (Arity 1) ---
    pset.addPrimitive(relu, 1, name="relu")
    pset.addPrimitive(tanh, 1, name="tanh")
    pset.addPrimitive(sigmoid, 1, name="sigmoid")
    
    # --- OPERATORI LINEARI (Opzionale ma potente) ---
    # Possiamo aggiungere un negativo per facilitare la sottrazione
    pset.addPrimitive(torch.neg, 1, name="neg")

    # --- TERMINALI ---
    # Definiremo i nomi degli argomenti come 'x0', 'x1', etc.
    args_names = {f'ARG{i}': f'x{i}' for i in range(n_features)}
    pset.renameArguments(**args_names)

    # NOTA SUI PESI (WEIGHTS):
    # Non aggiungiamo i pesi qui come "EphemeralConstant" perché vogliamo che siano
    # parametri persistenti di PyTorch, non costanti fisse. 
    # Useremo un trucco nel modulo 'models.py': introdurremo un terminale speciale
    # o interpreteremo i nodi in modo specifico.
    # Per ora, la strategia migliore è usare un nodo terminale fittizio nel pset 
    # che chiameremo "W". Quando il compilatore lo incontra, istanzia un parametro.
    
    # Aggiungiamo un terminale "Placeholder" per i pesi.
    # Usiamo una funzione che non fa nulla a livello simbolico, serve solo come marker.
    # In DEAP, dobbiamo fornirgli un tipo. Lo trattiamo come una funzione a 0 argomenti.
    # Ma per semplicità, useremo la generazione di EphemeralConstants personalizzata
    # nel loop evolutivo o, più robustamente, inseriremo un terminale 'Weight' custom.
    
    return pset