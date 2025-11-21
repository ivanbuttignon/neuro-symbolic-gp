# Rendere la cartella src un package importabile per usarlo nei notebook
# src/__init__.py

# Questo file rende la directory 'src' un package Python.
# Qui esponiamo le componenti principali per facilitare l'importazione nel Notebook.

# Esponiamo la classe della rete (utile per debugging o analisi manuale)
from .models import NeuroSymbolicNetwork

# Esponiamo la funzione principale per lanciare gli esperimenti
from .evolution import run_neuro_evolution

# Esponiamo il setup delle primitive (utile se vogliamo ispezionare il set di funzioni)
from .primitives import create_primitive_set

# Definizione di cosa viene importato con "from src import *"
__all__ = [
    "NeuroSymbolicNetwork",
    "run_neuro_evolution",
    "create_primitive_set"
]