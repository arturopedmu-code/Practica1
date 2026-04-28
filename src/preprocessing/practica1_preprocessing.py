import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import TargetEncoder, RobustScaler


class Practica1Preprocess(BaseEstimator, TransformerMixin):
    def __init__(self, variables_filepath='data/variables_withExperts.xlsx'):
        self.variables_filepath = variables_filepath

        self.num_imputer = SimpleImputer(strategy='median')  # En vez de IterativeImputer
        self.cat_imputer = SimpleImputer(strategy='most_frequent')
        self.encoder = TargetEncoder(target_type='binary', random_state=42)
        self.scaler = RobustScaler()

        self.valid_columns = []
        self.num_cols = []
        self.cat_cols = []
        self.final_columns = []

    def _apply_feature_engineering(self, X_temp):
        
        if 'fico_range_low' in X_temp.columns and 'fico_range_high' in X_temp.columns:
            X_temp['fico_medio'] = (X_temp['fico_range_low'] + X_temp['fico_range_high']) / 2
            X_temp.drop(columns=['fico_range_low', 'fico_range_high'], inplace=True)

        if 'installment' in X_temp.columns and 'annual_inc' in X_temp.columns:
            X_temp['cuota_ingreso'] = X_temp['installment'] / ((X_temp['annual_inc'] / 12) + 1)

        if 'revol_bal' in X_temp.columns and 'total_rev_hi_lim' in X_temp.columns:
            X_temp['uso_credito_revolving'] = X_temp['revol_bal'] / (X_temp['total_rev_hi_lim'] + 1)

        # Ratio deuda total sobre ingresos (complementa el dti que ya existe)
        if 'tot_cur_bal' in X_temp.columns and 'annual_inc' in X_temp.columns:
            X_temp['deuda_sobre_ingresos'] = X_temp['tot_cur_bal'] / (X_temp['annual_inc'] + 1)

 
        return X_temp

    def fit(self, X, y=None):
        # 1. Leer el Excel con las variables seleccionadas
        df_vars = pd.read_excel(self.variables_filepath)

        col_var = df_vars.columns[0]
        col_pred = df_vars.columns[3]

        filtro_si = df_vars[col_pred].astype(str).str.lower().str.strip() == 'si'
        self.valid_columns = df_vars.loc[filtro_si, col_var].dropna().astype(str).str.strip().tolist()

        # 2. Filtrar columnas y resetear índice (evita desalineamiento)
        cols_to_keep = [col for col in self.valid_columns if col in X.columns]
        X_temp = X[cols_to_keep].copy().reset_index(drop=True)

        # 3. Feature engineering
        X_temp = self._apply_feature_engineering(X_temp)

        # 4. Separar numéricas y categóricas
        self.num_cols = X_temp.select_dtypes(include=['number']).columns.tolist()
        self.cat_cols = X_temp.select_dtypes(exclude=['number']).columns.tolist()

        # 5. Ajustar imputadores
        if self.num_cols:
            self.num_imputer.fit(X_temp[self.num_cols])
        if self.cat_cols:
            self.cat_imputer.fit(X_temp[self.cat_cols])

        # 6. Ajustar encoder (necesita y, y los datos ya imputados)
        if self.cat_cols and y is not None:
            y_reset = pd.Series(y).reset_index(drop=True)
            cats_imputed = pd.DataFrame(
                self.cat_imputer.transform(X_temp[self.cat_cols]),
                columns=self.cat_cols
            )
            self.encoder.fit(cats_imputed, y_reset)

        # 7. Ajustar scaler sobre todos los datos ya procesados
        num_transformed = pd.DataFrame(
            self.num_imputer.transform(X_temp[self.num_cols]),
            columns=self.num_cols
        ) if self.num_cols else pd.DataFrame()

        cat_transformed = pd.DataFrame(
            self.encoder.transform(
                pd.DataFrame(self.cat_imputer.transform(X_temp[self.cat_cols]), columns=self.cat_cols)
            ),
            columns=self.cat_cols
        ) if self.cat_cols else pd.DataFrame()

        X_for_scaler = pd.concat([num_transformed, cat_transformed], axis=1)
        self.scaler.fit(X_for_scaler)
        self.final_columns = X_for_scaler.columns.tolist()

        return self

    def transform(self, X):
        # Filtrar columnas y resetear índice
        cols_to_keep = [col for col in self.valid_columns if col in X.columns]
        X_temp = X[cols_to_keep].copy().reset_index(drop=True)

        # Feature engineering (misma función que en fit)
        X_temp = self._apply_feature_engineering(X_temp)

        # Imputar numéricas
        num_transformed = pd.DataFrame(
            self.num_imputer.transform(X_temp[self.num_cols]),
            columns=self.num_cols
        ) if self.num_cols else pd.DataFrame()

        # Imputar y encodear categóricas
        if self.cat_cols:
            cats_imputed = pd.DataFrame(
                self.cat_imputer.transform(X_temp[self.cat_cols]),
                columns=self.cat_cols
            )
            cat_transformed = pd.DataFrame(
                self.encoder.transform(cats_imputed),
                columns=self.cat_cols
            )
        else:
            cat_transformed = pd.DataFrame()

        # Juntar y escalar
        X_for_scaler = pd.concat([num_transformed, cat_transformed], axis=1)
        X_scaled = self.scaler.transform(X_for_scaler)

        return pd.DataFrame(X_scaled, columns=self.final_columns, index=X.index)