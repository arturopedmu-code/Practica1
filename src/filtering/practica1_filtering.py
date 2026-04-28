import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold, SelectFromModel
from sklearn.ensemble import RandomForestClassifier

class Practica1Filtering(BaseEstimator, TransformerMixin):
    def __init__(self, variance_threshold=0.01):
        # 1. Filtro alternativo 1: Por Varianza (elimina constantes y cuasi-constantes)
        self.variance_threshold = variance_threshold
        self.var_filter = VarianceThreshold(threshold=self.variance_threshold)
        
        # 2. Filtro alternativo 2: Por importancia en un modelo Random Forest
        self.model_filter = SelectFromModel(
            RandomForestClassifier(n_estimators=30, random_state=42, n_jobs=-1),
            threshold='median' # Se queda con la mitad de las variables más importantes
        )
        self.selected_columns = []

    def fit(self, X, y=None):
        # Aplicar filtro de varianza
        self.var_filter.fit(X)
        cols_after_var = X.columns[self.var_filter.get_support()]
        X_var = X[cols_after_var]

        # Aplicar filtro por modelo utilizando la Y
        if y is not None:
            self.model_filter.fit(X_var, y)
            cols_after_model = cols_after_var[self.model_filter.get_support()]
            self.selected_columns = cols_after_model.tolist()
        else:
            self.selected_columns = cols_after_var.tolist()

        return self

    def transform(self, X):
        # Devolver un DataFrame solo con las columnas que sobrevivieron a ambos filtros
        return X[self.selected_columns].copy()