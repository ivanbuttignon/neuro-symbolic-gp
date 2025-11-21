# Classe che converte Albero GP --> Modello Pytorch
"""
Questo è il cuore dell'innovazione. Qui definiamo la classe NeuroSymbolicNetwork. 
Questa classe eredita da torch.nn.Module. Quando viene inizializzata con un individuo DEAP, 
essa "analizza" l'albero e costruisce una struttura equivalente in PyTorch, 
allocando memoria per i parametri (W) dove necessario.
"""

import torch
import torch.nn as nn
from deap import gp

class NeuroSymbolicNetwork(nn.Module):
    """
    Un modulo PyTorch che incapsula un albero GP.
    Traduce la lista di primitivi DEAP in un grafo computazionale eseguibile.
    Gestisce automaticamente l'instanziazione dei pesi ottimizzabili (Gradient Descent).
    """
    def __init__(self, individual, pset):
        super(NeuroSymbolicNetwork, self).__init__()
        self.func_map = self._build_func_map(pset)
        self.individual = individual
        
        # Lista per tenere traccia dei parametri allenabili creati dall'albero
        # Usiamo nn.ParameterList per assicurarci che PyTorch "veda" questi parametri
        self.weights = nn.ParameterList()
        
        # Compiliamo l'albero in una struttura callable
        # Questo processo popolerà self.weights
        self.executable_tree = self._compile_tree(individual)

    def _build_func_map(self, pset):
        """Crea un dizionario che mappa i nomi delle primitive alle funzioni PyTorch reali."""
        mapping = {}
        for name, primitive in pset.mapping.items():
            if isinstance(primitive, gp.Primitive):
                mapping[primitive.name] = primitive.format # O la funzione stessa se disponibile
            # Per i terminali gestiamo dopo
        return mapping

    def _compile_tree(self, individual):
        """
        Converte la rappresentazione piatta (Polish notation) di DEAP in una 
        struttura ricorsiva di oggetti/chiusure.
        Identifica i nodi 'RandomEphemeralConstant' e li trasforma in nn.Parameter.
        """
        stack = []
        
        # Iteriamo l'individuo al contrario (essendo in notazione prefissa standard di DEAP, 
        # iterare al contrario ci aiuta a ricostruire lo stack facilmente)
        # Nota: DEAP standard è una lista piatta. Esempio: [Add, Mul, x0, W, x1]
        # L'approccio standard per valutare è ricorsivo.
        
        # Usiamo un approccio ricorsivo basato sull'iteratore
        self.iterator = iter(individual)
        return self._build_node()

    def _build_node(self):
        """Metodo ricorsivo per costruire un nodo del grafo."""
        try:
            node = next(self.iterator)
        except StopIteration:
            raise ValueError("L'albero GP è malformato (nodi insufficienti).")

        # CASO 1: IL NODO È UNA PRIMITIVA (Funzione)
        if isinstance(node, gp.Primitive):
            # Richiama ricorsivamente per ottenere i figli (argomenti)
            children = [self._build_node() for _ in range(node.arity)]
            
            # Restituisce una funzione (chiusura) che esegue l'operazione
            # Nota: node.name deve corrispondere a una funzione in src/primitives.py
            # che accetta tensori torch.
            import src.primitives as prims
            func = getattr(prims, node.name, None)
            
            if func is None:
                # Fallback per operatori standard mappati diversamente
                if node.name == 'add': func = torch.add
                elif node.name == 'sub': func = torch.sub
                elif node.name == 'mul': func = torch.mul
                elif node.name == 'neg': func = torch.neg
                else: raise NotImplementedError(f"Primitiva {node.name} non trovata.")

            def executable_node(x):
                # Esegue i figli e poi applica la funzione
                child_results = [child(x) for child in children]
                return func(*child_results)
            
            return executable_node

        # CASO 2: IL NODO È UN TERMINALE (Input Feature o Peso)
        elif isinstance(node, gp.Terminal):
            # Sottocaso A: È una Feature Input (es. ARG0 -> x0)
            if isinstance(node.value, str) and node.value.startswith("ARG"):
                index = int(node.value[3:]) # Estrae l'indice (es. 0 da ARG0)
                def feature_node(x):
                    # x è un batch di dati (Batch, Features)
                    # Selezioniamo la colonna corrispondente
                    return x[:, index]
                return feature_node
            
            # Sottocaso B: È una Costante Effimera (che noi trattiamo come PESO DA OTTIMIZZARE)
            # In DEAP, le costanti effimere sono istanze di gp.Ephemeral
            elif isinstance(node, gp.Ephemeral):
                # CREAZIONE DEL PARAMETRO OTTIMIZZABILE
                # Inizializziamo il peso con il valore corrente della costante (o random)
                # Creiamo un tensore che richiede gradiente
                init_val = float(node.value)
                weight_tensor = torch.tensor([init_val], dtype=torch.float32)
                param = nn.Parameter(weight_tensor)
                
                # Registriamo il parametro nel modulo PyTorch
                self.weights.append(param)
                
                # Catturiamo l'indice corrente per la chiusura
                param_idx = len(self.weights) - 1
                
                def weight_node(x):
                    # Restituisce il valore del peso (broadcasting automatico se necessario)
                    return self.weights[param_idx].expand(x.shape[0]) 
                return weight_node
            
            else:
                 # Fallback per altri terminali
                 pass

        raise ValueError(f"Tipo di nodo non supportato: {type(node)}")

    def forward(self, x):
        """
        Passaggio forward standard di PyTorch.
        x: Tensore di input di forma (Batch_Size, N_Features)
        """
        # Eseguiamo la funzione radice costruita in _compile_tree
        return self.executable_tree(x).unsqueeze(1) # Assicuriamo shape (Batch, 1)

    def count_parameters(self):
        return len(self.weights)