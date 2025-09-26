# -*- coding: utf-8 -*-
"""
Este módulo contiene funciones para calcular métricas de evaluación de modelos
de Machine Learning de forma manual, utilizando principalmente NumPy.
"""

import numpy as np
import pandas as pd

def matriz_confusion_manual(y_verdadero, y_predicho, etiquetas=None):
    """
    Calcula la matriz de confusión de forma manual.

    Args:
        y_verdadero (np.array): Etiquetas verdaderas.
        y_predicho (np.array): Etiquetas predichas por el modelo.
        etiquetas (list, opcional): Lista de etiquetas para ordenar la matriz.
                                    Si no se proporciona, se infiere de los datos.

    Returns:
        np.array: Una matriz de confusión donde las filas representan las clases
                  verdaderas y las columnas las clases predichas.
        list: La lista de etiquetas utilizadas para construir la matriz.
    """
    if etiquetas is None:
        etiquetas = sorted(list(np.unique(np.concatenate((y_verdadero, y_predicho)))))

    mapeo_etiquetas = {etiqueta: i for i, etiqueta in enumerate(etiquetas)}
    num_etiquetas = len(etiquetas)
    matriz = np.zeros((num_etiquetas, num_etiquetas), dtype=int)

    for i in range(len(y_verdadero)):
        idx_verdadero = mapeo_etiquetas.get(y_verdadero[i])
        idx_predicho = mapeo_etiquetas.get(y_predicho[i])
        if idx_verdadero is not None and idx_predicho is not None:
            matriz[idx_verdadero, idx_predicho] += 1

    return matriz, etiquetas

def precision_recall_f1_por_clase(matriz_confusion):
    """
    Calcula la precisión, el recall y el F1-score para cada clase.

    Args:
        matriz_confusion (np.array): La matriz de confusión.

    Returns:
        dict: Un diccionario con las métricas (precisión, recall, f1-score) para cada clase.
    """
    num_clases = matriz_confusion.shape[0]
    metricas = {}

    for i in range(num_clases):
        TP = matriz_confusion[i, i]
        FP = matriz_confusion[:, i].sum() - TP
        FN = matriz_confusion[i, :].sum() - TP

        # Precisión
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0

        # Recall (Sensibilidad)
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0

        # F1-Score
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        metricas[f"clase_{i}"] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score
        }

    return metricas

def macro_f1_score(metricas_por_clase):
    """Calcula el F1-score promedio (macro)."""
    return np.mean([d["f1_score"] for d in metricas_por_clase.values()])

def weighted_f1_score(metricas_por_clase, matriz_confusion):
    """Calcula el F1-score ponderado por el soporte de cada clase."""
    f1s_ponderados = []
    total_muestras = matriz_confusion.sum()
    for i, (clase, metricas) in enumerate(metricas_por_clase.items()):
        soporte_clase = matriz_confusion[i, :].sum()
        f1s_ponderados.append(metricas["f1_score"] * soporte_clase)
    return sum(f1s_ponderados) / total_muestras if total_muestras > 0 else 0.0

def balanced_accuracy_manual(matriz_confusion):
    """Calcula la exactitud balanceada (promedio del recall por clase)."""
    recalls = []
    num_clases = matriz_confusion.shape[0]
    for i in range(num_clases):
        TP = matriz_confusion[i, i]
        FN = matriz_confusion[i, :].sum() - TP
        recall_clase = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        recalls.append(recall_clase)
    return np.mean(recalls)