# Loop di training per Gradient Descent
"""
Questo modulo è fondamentale perché definisce come valutiamo la bontà di un individuo. 
In una GP classica, la valutazione è istantanea (inserisco i dati nella formula → misuro l'errore). 
Nel tuo progetto Ibrido, la valutazione è un processo:
1. Istanzio la rete (con pesi casuali).
2. Eseguo N epoche di Gradient Descent (Learning).
3. Misuro l'errore dopo l'apprendimento.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.models import NeuroSymbolicNetwork

def get_optimizer(model, opt_type, lr):
    """
    Factory method per selezionare l'ottimizzatore in base alla configurazione.
    Gestisce la richiesta di confrontare due metodi diversi (Adam vs SGD).
    
    Args:
        model (nn.Module): Il modello PyTorch da ottimizzare.
        opt_type (str): 'adam' o 'sgd'.
        lr (float): Learning rate.
    """
    # Recuperiamo i parametri che richiedono gradiente (i nostri pesi W)
    # Se l'albero non ha pesi (es. è solo x0 + x1), params sarà vuoto.
    params = filter(lambda p: p.requires_grad, model.parameters())
    
    if opt_type.lower() == 'adam':
        # Adam: Adattivo, generalmente converge prima senza tuning fine del LR
        return optim.Adam(params, lr=lr)
    elif opt_type.lower() == 'sgd':
        # SGD con Momentum: Classico, il momentum aiuta a superare minimi locali
        # Impostiamo il momentum a 0.9 come standard industriale
        return optim.SGD(params, lr=lr, momentum=0.9)
    else:
        raise ValueError(f"Ottimizzatore {opt_type} non supportato.")

def train_hybrid(individual, pset, X_train, y_train, X_val, y_val, config):
    """
    Core Loop Ibrido: Costruisce la rete, la allena con GD e restituisce la Loss finale.
    
    Args:
        individual: L'albero DEAP.
        pset: Il PrimitiveSet DEAP.
        X_train, y_train: Tensori PyTorch di training.
        X_val, y_val: Tensori PyTorch di validazione.
        config (dict): Dizionario con iperparametri (epochs, lr, optimizer, loss_fn).
        
    Returns:
        float: La Validation Loss (fitness) dell'individuo post-training.
    """
    
    # 1. GENOTIPO -> FENOTIPO
    # Trasformiamo l'albero in un modello PyTorch differenziabile
    model = NeuroSymbolicNetwork(individual, pset)
    
    # Gestione caso degenere: Albero senza pesi (es. struttura fissa "x0 + x1")
    # Se non ci sono pesi, non possiamo fare Gradient Descent.
    if model.count_parameters() == 0:
        # Valutiamo direttamente senza training
        with torch.no_grad():
            val_preds = model(X_val)
            val_loss = config['criterion'](val_preds, y_val)
        return val_loss.item()

    # 2. SETUP OTTIMIZZAZIONE
    optimizer = get_optimizer(model, config['optimizer'], config['lr'])
    criterion = config['criterion']
    epochs = config['epochs']

    # Mettiamo il modello in modalità training (utile se usassimo Dropout/Batchnorm, 
    # qui formale ma buona pratica)
    model.train()

    # 3. LIFETIME LEARNING (Gradient Descent Loop)
    # Nota: Usiamo Full-Batch Gradient Descent per stabilità e velocità su dataset piccoli
    for epoch in range(epochs):
        optimizer.zero_grad()           # Reset gradienti
        
        predictions = model(X_train)    # Forward pass
        loss = criterion(predictions, y_train) # Calcolo errore
        
        loss.backward()                 # Backpropagation (calcolo gradienti per i pesi W)
        optimizer.step()                # Update dei pesi W

    # 4. VALUTAZIONE FINALE
    # Misuriamo la bontà dell'individuo SOLO sul validation set
    model.eval() # Modalità inferenza
    with torch.no_grad():
        val_predictions = model(X_val)
        final_val_loss = criterion(val_predictions, y_val)
        
        # Calcolo Accuracy (opzionale, per log/debug)
        # Se è classificazione binaria (BCEWithLogitsLoss), applichiamo sigmoide e soglia
        if isinstance(criterion, nn.BCEWithLogitsLoss):
            probs = torch.sigmoid(val_predictions)
            preds = (probs > 0.5).float()
            accuracy = (preds == y_val).float().mean()
            # Possiamo salvare l'accuracy nell'individuo come attributo extra per analisi
            individual.accuracy = accuracy.item()

    return final_val_loss.item()