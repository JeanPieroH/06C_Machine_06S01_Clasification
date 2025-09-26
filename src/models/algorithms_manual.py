# -*- coding: utf-8 -*-
"""
Este módulo contiene las implementaciones manuales de algoritmos de Machine Learning.
El objetivo es replicar la funcionalidad de librerías como scikit-learn desde cero,
utilizando únicamente numpy para las operaciones numéricas.
"""

import numpy as np
from collections import Counter

class RegresionLogisticaManual:
    """
    Implementación de Regresión Logística Multinomial (Softmax) desde cero.
    (El código de esta clase se mantiene como en el paso anterior)
    """

    def __init__(self, tasa_aprendizaje=0.1, epocas=1000, C=1.0, penalizacion='l2', tolerancia=1e-6, semilla_aleatoria=0):
        self.tasa_aprendizaje = tasa_aprendizaje
        self.epocas = epocas
        self.C = C
        self.penalizacion = penalizacion
        self.tolerancia = tolerancia
        self.generador_aleatorio = np.random.RandomState(semilla_aleatoria)
        self.pesos_ = None
        self.sesgo_ = None
        self.clases_ = None

    def _one_hot(self, y, num_clases):
        Y_one_hot = np.zeros((len(y), num_clases))
        for i, val in enumerate(y):
            Y_one_hot[i, val] = 1
        return Y_one_hot

    def _softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def fit(self, X, y):
        n_muestras, n_caracteristicas = X.shape
        self.clases_ = np.unique(y)
        K = len(self.clases_)
        mapeo_clases = {clase: i for i, clase in enumerate(self.clases_)}
        y_mapeado = np.array([mapeo_clases[clase] for clase in y])
        self.pesos_ = self.generador_aleatorio.normal(0, 0.01, size=(K, n_caracteristicas))
        self.sesgo_ = np.zeros(K)
        Y_one_hot = self._one_hot(y_mapeado, K)
        for _ in range(self.epocas):
            logits = X.dot(self.pesos_.T) + self.sesgo_
            probabilidades = self._softmax(logits)
            gradiente_pesos = -( (Y_one_hot - probabilidades).T.dot(X) ) / n_muestras
            gradiente_sesgo = -(Y_one_hot - probabilidades).sum(axis=0) / n_muestras
            if self.penalizacion == 'l2':
                gradiente_pesos += (1.0 / self.C) * self.pesos_
            self.pesos_ -= self.tasa_aprendizaje * gradiente_pesos
            self.sesgo_ -= self.tasa_aprendizaje * gradiente_sesgo

    def predict_proba(self, X):
        if self.pesos_ is None or self.sesgo_ is None:
            raise RuntimeError("El modelo debe ser entrenado antes de realizar predicciones.")
        logits = X.dot(self.pesos_.T) + self.sesgo_
        return self._softmax(logits)

    def predict(self, X):
        probabilidades = self.predict_proba(X)
        indices_predichos = np.argmax(probabilidades, axis=1)
        return np.array([self.clases_[i] for i in indices_predichos])

# --- Implementación de Árbol de Decisión y Random Forest ---

class Nodo:
    """Clase auxiliar para representar un nodo en el árbol de decisión."""
    def __init__(self, indice_feature=None, umbral=None, hijo_izquierdo=None, hijo_derecho=None, *, valor=None):
        self.indice_feature = indice_feature
        self.umbral = umbral
        self.hijo_izquierdo = hijo_izquierdo
        self.hijo_derecho = hijo_derecho
        self.valor = valor # Valor si el nodo es una hoja

    def es_hoja(self):
        return self.valor is not None

class ArbolDecisionManual:
    """Implementación manual de un Árbol de Decisión para clasificación."""
    def __init__(self, min_muestras_division=2, max_profundidad=100, criterio='gini'):
        self.min_muestras_division = min_muestras_division
        self.max_profundidad = max_profundidad
        self.criterio = criterio # 'gini' o 'entropia'
        self.raiz = None

    def _impureza_gini(self, y):
        _, conteos = np.unique(y, return_counts=True)
        probabilidades = conteos / len(y)
        return 1 - np.sum(probabilidades**2)

    def _mejor_division(self, X, y):
        mejor_ganancia = -1
        mejor_feature, mejor_umbral = None, None
        impureza_actual = self._impureza_gini(y)
        n_features = X.shape[1]

        for idx_feature in range(n_features):
            umbrales = np.unique(X[:, idx_feature])
            for umbral in umbrales:
                y_izquierdo = y[X[:, idx_feature] <= umbral]
                y_derecho = y[X[:, idx_feature] > umbral]
                if len(y_izquierdo) == 0 or len(y_derecho) == 0:
                    continue

                p_izquierdo = len(y_izquierdo) / len(y)
                impureza_ponderada = p_izquierdo * self._impureza_gini(y_izquierdo) + \
                                     (1 - p_izquierdo) * self._impureza_gini(y_derecho)
                ganancia = impureza_actual - impureza_ponderada
                if ganancia > mejor_ganancia:
                    mejor_ganancia = ganancia
                    mejor_feature = idx_feature
                    mejor_umbral = umbral
        return mejor_feature, mejor_umbral

    def _construir_arbol(self, X, y, profundidad=0):
        n_muestras, _ = X.shape
        if (profundidad >= self.max_profundidad or
            len(np.unique(y)) == 1 or
            n_muestras < self.min_muestras_division):
            valor_hoja = Counter(y).most_common(1)[0][0]
            return Nodo(valor=valor_hoja)

        idx_feature, umbral = self._mejor_division(X, y)
        if idx_feature is None: # No se encontró una división útil
            valor_hoja = Counter(y).most_common(1)[0][0]
            return Nodo(valor=valor_hoja)

        indices_izquierdos = X[:, idx_feature] <= umbral
        X_izq, y_izq = X[indices_izquierdos], y[indices_izquierdos]
        X_der, y_der = X[~indices_izquierdos], y[~indices_izquierdos]

        hijo_izquierdo = self._construir_arbol(X_izq, y_izq, profundidad + 1)
        hijo_derecho = self._construir_arbol(X_der, y_der, profundidad + 1)
        return Nodo(idx_feature, umbral, hijo_izquierdo, hijo_derecho)

    def fit(self, X, y):
        self.raiz = self._construir_arbol(X, y)

    def _predecir_muestra(self, x, nodo):
        if nodo.es_hoja():
            return nodo.valor
        if x[nodo.indice_feature] <= nodo.umbral:
            return self._predecir_muestra(x, nodo.hijo_izquierdo)
        else:
            return self._predecir_muestra(x, nodo.hijo_derecho)

    def predict(self, X):
        return np.array([self._predecir_muestra(x, self.raiz) for x in X])

class RandomForestManual:
    """Implementación manual de un clasificador Random Forest."""
    def __init__(self, n_estimadores=100, max_profundidad=10, min_muestras_division=2, max_features='sqrt', semilla_aleatoria=0):
        self.n_estimadores = n_estimadores
        self.max_profundidad = max_profundidad
        self.min_muestras_division = min_muestras_division
        self.max_features = max_features
        self.semilla_aleatoria = semilla_aleatoria
        self.arboles = []

    def _bootstrap_sample(self, X, y):
        n_muestras = X.shape[0]
        rng = np.random.RandomState(self.semilla_aleatoria)
        indices = rng.choice(n_muestras, size=n_muestras, replace=True)
        return X[indices], y[indices]

    def fit(self, X, y):
        self.arboles = []
        n_features = X.shape[1]
        if self.max_features == 'sqrt':
            n_features_sub = int(np.sqrt(n_features))
        else:
            n_features_sub = n_features

        rng = np.random.RandomState(self.semilla_aleatoria)

        for i in range(self.n_estimadores):
            arbol = ArbolDecisionManual(max_profundidad=self.max_profundidad, min_muestras_division=self.min_muestras_division)
            X_sample, y_sample = self._bootstrap_sample(X, y)

            # Submuestreo de características
            indices_features = rng.choice(n_features, n_features_sub, replace=False)
            arbol.fit(X_sample[:, indices_features], y_sample)
            self.arboles.append((arbol, indices_features))

    def predict(self, X):
        predicciones_arboles = []
        for arbol, indices_features in self.arboles:
            predicciones_arboles.append(arbol.predict(X[:, indices_features]))

        predicciones_arboles = np.array(predicciones_arboles).T
        # Voto mayoritario
        predicciones_finales = [Counter(preds).most_common(1)[0][0] for preds in predicciones_arboles]
        return np.array(predicciones_finales)

# --- Implementación de SVM ---

class SVMManual:
    """
    Implementación de una Máquina de Vectores de Soporte (SVM) lineal
    utilizando Descenso de Gradiente Estocástico (SGD) y la pérdida Hinge.
    Utiliza una estrategia One-vs-Rest para clasificación multiclase.
    """
    def __init__(self, tasa_aprendizaje=0.01, epocas=100, C=1.0, semilla_aleatoria=0):
        self.tasa_aprendizaje = tasa_aprendizaje
        self.epocas = epocas
        self.C = C # Parámetro de regularización
        self.generador_aleatorio = np.random.RandomState(semilla_aleatoria)
        self.clasificadores_ = {}
        self.clases_ = None

    def fit(self, X, y):
        self.clases_ = np.unique(y)
        n_features = X.shape[1]

        for clase in self.clases_:
            # Convertir a un problema binario (clase actual vs. el resto)
            y_binario = np.where(y == clase, 1, -1)

            # Inicializar pesos y sesgo para este clasificador binario
            pesos = self.generador_aleatorio.normal(0, 0.01, size=n_features)
            sesgo = 0

            for _ in range(self.epocas):
                for i, x_i in enumerate(X):
                    condicion = y_binario[i] * (np.dot(x_i, pesos) + sesgo) >= 1
                    if condicion:
                        # Gradiente de la regularización
                        grad_w = (2 / self.epocas) * pesos
                        pesos -= self.tasa_aprendizaje * grad_w
                    else:
                        # Gradiente de la regularización + gradiente de la pérdida
                        grad_w = (2 / self.epocas) * pesos - self.C * y_binario[i] * x_i
                        grad_b = -self.C * y_binario[i]
                        pesos -= self.tasa_aprendizaje * grad_w
                        sesgo -= self.tasa_aprendizaje * grad_b

            self.clasificadores_[clase] = {'pesos': pesos, 'sesgo': sesgo}

    def predict(self, X):
        # Calcular el score de la función de decisión para cada clasificador
        scores = np.zeros((X.shape[0], len(self.clases_)))
        for i, clase in enumerate(self.clases_):
            pesos = self.clasificadores_[clase]['pesos']
            sesgo = self.clasificadores_[clase]['sesgo']
            scores[:, i] = np.dot(X, pesos) + sesgo

        # La predicción es la clase con el score más alto
        indices_predichos = np.argmax(scores, axis=1)
        return np.array([self.clases_[i] for i in indices_predichos])