"""Transformaciones reproducibles para los modelos de riesgo.

Las clases de este módulo viven fuera del script de entrenamiento para que los
objetos serializados con joblib puedan cargarse directamente desde Streamlit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler


FINANCIAL_FEATURES = [
    "DISTRITO",
    "ENTIDAD",
    "Estado de ejecución",
    "PROVINCIA",
    "SUBPROGRAMA",
    "Nuevo Plazo de ejecución (en dias)",
    "AVANCE_FISICO",
    "DEVEN_ACUMUL_ANIO_ANT",
    "COSTO_ACTUALIZADO",
    "DEPARTAMENTO",
    "Plazo de ejecución (en dias)",
    "PROGRAMA",
    "FUNCION",
    "¿Corresponde a un saldo de Obra?",
]

FINANCIAL_NUMERIC = [
    "Nuevo Plazo de ejecución (en dias)",
    "AVANCE_FISICO",
    "DEVEN_ACUMUL_ANIO_ANT",
    "COSTO_ACTUALIZADO",
    "Plazo de ejecución (en dias)",
]

FINANCIAL_CATEGORICAL = [
    column for column in FINANCIAL_FEATURES if column not in FINANCIAL_NUMERIC
]

ECONOMIC_CATEGORICAL_RAW = [
    "NIVEL",
    "SECTOR",
    "ENTIDAD",
    "FUNCION",
    "PROGRAMA",
    "SUBPROGRAMA",
    "TIPO_INVERSION",
    "IND_IOARR_EMERG",
    "DEPARTAMENTO",
    "PROVINCIA",
]

ECONOMIC_RAW_FEATURES = ECONOMIC_CATEGORICAL_RAW + [
    "MONTO_VIABLE",
    "NUM_HABITANTES_BENEF",
    "FECHA_REGISTRO",
    "FECHA_VIABILIDAD",
]

ECONOMIC_CATEGORICAL = ECONOMIC_CATEGORICAL_RAW + [
    "TRIMESTRE_VIABILIDAD",
    "FECHA_INCONSISTENTE",
]

ECONOMIC_NUMERIC = [
    "LOG_MONTO_VIABLE",
    "LOG_BENEFICIARIOS",
    "LOG_MONTO_POR_BENEFICIARIO",
    "LOG_DIAS_REGISTRO_VIABILIDAD",
    "ANIO_VIABILIDAD",
]

OPERATIONAL_FEATURES = [
    "DISTRITO",
    "ENTIDAD",
    "Estado de ejecución",
    "PROVINCIA",
    "SUBPROGRAMA",
    "Nuevo Plazo de ejecución (en dias)",
    "AVANCE_FISICO",
    "DEVEN_ACUMUL_ANIO_ANT",
    "COSTO_ACTUALIZADO",
    "ANTIGUEDAD_PROYECTO_DIAS",
    "DURACION_EJECUCION_FISICA_DIAS",
    "DEPARTAMENTO",
    "Plazo de ejecución (en dias)",
    "PROGRAMA",
    "FUNCION",
    "DIAS_REGISTRO_VIABILIDAD",
    "¿Corresponde a un saldo de Obra?",
]

OPERATIONAL_NUMERIC = [
    "Nuevo Plazo de ejecución (en dias)",
    "AVANCE_FISICO",
    "DEVEN_ACUMUL_ANIO_ANT",
    "COSTO_ACTUALIZADO",
    "ANTIGUEDAD_PROYECTO_DIAS",
    "DURACION_EJECUCION_FISICA_DIAS",
    "Plazo de ejecución (en dias)",
    "DIAS_REGISTRO_VIABILIDAD",
]

OPERATIONAL_CATEGORICAL = [
    column for column in OPERATIONAL_FEATURES if column not in OPERATIONAL_NUMERIC
]

DELAY_NUM_MONEY = [
    "monto_costo_et",
    "monto_contrato_ejec",
    "monto_contrato_superv",
    "monto_viable",
    "costo_actualizado",
]

DELAY_NUM_OTHER = [
    "Plazo de ejecución (en dias)",
    "Porcentaje de terreno entregado",
    "N° Informes de control",
    "N° Comentarios ciudadanos",
    "dias_expediente_a_inicio",
    "dias_terreno_a_inicio",
    "anio_inicio_obra",
    "mes_inicio_obra",
]

DELAY_CAT_LOW = [
    "Modalidad de ejecución de la obra",
    "¿Corresponde a un saldo de Obra?",
    "Naturaleza de la obra",
    "Tipo de obra - Clasificador Nivel 1",
    "Tipo de obra - Clasificador Nivel 2",
    "Marca Reconstrucción con Cambios (Si/No)",
    "Marca Reactivación Economicas (Si/No)",
    "NIVEL",
    "SECTOR",
    "Tipo de ubicación (exacta/referencial)",
    "Tipo de entrega",
]

DELAY_CAT_HIGH = [
    "DEPARTAMENTO",
    "PROVINCIA",
    "DISTRITO",
    "Tipo de obra - Clasificador Nivel 3",
]

DELAY_FEATURES = DELAY_NUM_MONEY + DELAY_NUM_OTHER + DELAY_CAT_LOW + DELAY_CAT_HIGH

CLUSTER_FEATURES = [
    "RATIO_SOBRECOSTO",
    "PCT_EJEC_FIN_MEF",
    "BRECHA_FISICA_FINANCIERA",
    "DIAS_PARALIZADO",
    "N_CONTROVERSIAS",
    "N_MODIFICACIONES",
    "N_ADICIONALES",
    "N_DEDUCTIVOS",
    "N_INFORMES_CONTROL",
]

CLUSTER_RATIOS = [
    "RATIO_SOBRECOSTO",
    "PCT_EJEC_FIN_MEF",
    "BRECHA_FISICA_FINANCIERA",
]

CLUSTER_COUNTS = [
    "DIAS_PARALIZADO",
    "N_CONTROVERSIAS",
    "N_MODIFICACIONES",
    "N_ADICIONALES",
    "N_DEDUCTIVOS",
    "N_INFORMES_CONTROL",
]

CLUSTER_PROFILES = {
    0: "Ejecución estable y baja incidencia",
    1: "Paralización y complejidad operativa",
    2: "Desbalance físico-financiero negativo",
    3: "Alto sobrecosto y complejidad de gestión",
    4: "Baja ejecución financiera y desbalance positivo",
}


def _require_dataframe(X: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("El pipeline requiere un pandas.DataFrame con columnas nominales.")
    return X


def _numeric(X: pd.DataFrame, column: str) -> pd.Series:
    if column not in X:
        return pd.Series(np.nan, index=X.index, dtype=float)
    return pd.to_numeric(X[column], errors="coerce")


def _date(X: pd.DataFrame, column: str) -> pd.Series:
    if column not in X:
        return pd.Series(pd.NaT, index=X.index, dtype="datetime64[ns]")
    return pd.to_datetime(X[column], errors="coerce")


def _category(X: pd.DataFrame, column: str, fill: str | None = None) -> pd.Series:
    if column not in X:
        series = pd.Series(np.nan, index=X.index, dtype=object)
    else:
        series = X[column].astype("string").str.strip()
        series = series.mask(series.eq(""))
        if fill is not None:
            series = series.fillna(fill)
        series = series.astype(object)
        series = series.where(pd.notna(series), np.nan)
    return series


def _normalise_category(X: pd.DataFrame, column: str) -> pd.Series:
    series = _category(X, column, fill="SIN_DATO").astype("string")
    return (
        series.str.normalize("NFKC")
        .str.strip()
        .str.upper()
        .str.replace(r"\s+", " ", regex=True)
        .fillna("SIN_DATO")
        .astype(object)
    )


class FinancialFeatureBuilder(BaseEstimator, TransformerMixin):
    """Replica las 14 variables finales del modelo de baja ejecución."""

    def fit(self, X: pd.DataFrame, y=None):
        _require_dataframe(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = _require_dataframe(X)
        output = pd.DataFrame(index=X.index)
        for column in FINANCIAL_CATEGORICAL:
            output[column] = _category(X, column)
        for column in FINANCIAL_NUMERIC:
            output[column] = _numeric(X, column)
        output["AVANCE_FISICO"] = output["AVANCE_FISICO"] / 100.0
        return output[FINANCIAL_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FINANCIAL_FEATURES, dtype=object)


class EconomicFeatureBuilder(BaseEstimator, TransformerMixin):
    """Ingeniería basal ex-ante del modelo de riesgo económico."""

    def fit(self, X: pd.DataFrame, y=None):
        _require_dataframe(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = _require_dataframe(X)
        output = pd.DataFrame(index=X.index)
        for column in ECONOMIC_CATEGORICAL_RAW:
            output[column] = _normalise_category(X, column)

        registration = _date(X, "FECHA_REGISTRO")
        viability = _date(X, "FECHA_VIABILIDAD")
        elapsed = (viability - registration).dt.days
        valid_elapsed = elapsed.where(elapsed.ge(0))

        quarter = viability.dt.quarter.astype("Int64").astype("string")
        output["TRIMESTRE_VIABILIDAD"] = (
            quarter.fillna("SIN_DATO").astype(object)
        )
        output["FECHA_INCONSISTENTE"] = np.where(elapsed.lt(0), "SI", "NO")

        amount = _numeric(X, "MONTO_VIABLE")
        beneficiaries = _numeric(X, "NUM_HABITANTES_BENEF")
        amount_per_person = amount / beneficiaries.where(beneficiaries.gt(0))

        output["LOG_MONTO_VIABLE"] = np.log1p(amount.clip(lower=0))
        output["LOG_BENEFICIARIOS"] = np.log1p(beneficiaries.clip(lower=0))
        output["LOG_MONTO_POR_BENEFICIARIO"] = np.log1p(
            amount_per_person.clip(lower=0)
        )
        output["LOG_DIAS_REGISTRO_VIABILIDAD"] = np.log1p(valid_elapsed)
        output["ANIO_VIABILIDAD"] = viability.dt.year.astype(float)
        return output[ECONOMIC_CATEGORICAL + ECONOMIC_NUMERIC]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(ECONOMIC_CATEGORICAL + ECONOMIC_NUMERIC, dtype=object)


class OperationalFeatureBuilder(BaseEstimator, TransformerMixin):
    """Variables finales y duraciones del modelo de paralización."""

    def __init__(self, reference_date: str | None = None):
        self.reference_date = reference_date

    def fit(self, X: pd.DataFrame, y=None):
        X = _require_dataframe(X)
        if self.reference_date is None:
            reference = _date(X, "FECHA_REGISTRO").max()
        else:
            reference = pd.Timestamp(self.reference_date)
        self.reference_date_ = reference
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = _require_dataframe(X)
        output = pd.DataFrame(index=X.index)
        for column in OPERATIONAL_CATEGORICAL:
            output[column] = _category(X, column)

        direct_numeric = [
            "Nuevo Plazo de ejecución (en dias)",
            "AVANCE_FISICO",
            "DEVEN_ACUMUL_ANIO_ANT",
            "COSTO_ACTUALIZADO",
            "Plazo de ejecución (en dias)",
        ]
        for column in direct_numeric:
            output[column] = _numeric(X, column)

        registration = _date(X, "FECHA_REGISTRO")
        viability = _date(X, "FECHA_VIABILIDAD")
        physical_start = _date(X, "FEC_INI_EJEC_FISICA")
        physical_end = _date(X, "FEC_FIN_EJEC_FISICA")
        reference = getattr(self, "reference_date_", pd.Timestamp("2024-06-19"))

        output["ANTIGUEDAD_PROYECTO_DIAS"] = (reference - registration).dt.days
        output["DURACION_EJECUCION_FISICA_DIAS"] = (
            physical_end - physical_start
        ).dt.days
        output["DIAS_REGISTRO_VIABILIDAD"] = (viability - registration).dt.days
        return output[OPERATIONAL_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(OPERATIONAL_FEATURES, dtype=object)


class DelayFeatureBuilder(BaseEstimator, TransformerMixin):
    """Limpieza de las 28 variables ex-ante del modelo de atraso."""

    def __init__(self, amount_cap: float = 5e9):
        self.amount_cap = amount_cap

    @staticmethod
    def parse_amount(series: pd.Series, cap: float = 5e9) -> pd.Series:
        text = series.astype(str).str.strip()
        valid = text.str.fullmatch(r"\d{1,10}(\s\d{1,2})?")
        value = pd.to_numeric(
            text.where(valid).str.replace(" ", ".", regex=False), errors="coerce"
        )
        return value.where(value.between(1, cap)).astype(float)

    def fit(self, X: pd.DataFrame, y=None):
        _require_dataframe(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = _require_dataframe(X)
        output = pd.DataFrame(index=X.index)

        amount_map = {
            "monto_costo_et": "Costo de obra en soles según ET en soles",
            "monto_contrato_ejec": "Monto del contrato  en soles",
            "monto_contrato_superv": "Monto del contrato  en soles.1",
        }
        for new_column, raw_column in amount_map.items():
            if raw_column in X:
                output[new_column] = self.parse_amount(X[raw_column], self.amount_cap)
            else:
                output[new_column] = np.nan

        for new_column, raw_column in [
            ("monto_viable", "MONTO_VIABLE"),
            ("costo_actualizado", "COSTO_ACTUALIZADO"),
        ]:
            values = _numeric(X, raw_column)
            output[new_column] = values.where(values.gt(0))

        for column in [
            "Plazo de ejecución (en dias)",
            "Porcentaje de terreno entregado",
            "N° Informes de control",
            "N° Comentarios ciudadanos",
        ]:
            output[column] = _numeric(X, column)

        start = _date(X, "Fecha de inicio de obra")
        approval = _date(X, "Fecha de aprobación del expediente")
        terrain = _date(X, "Fecha de entrega del terreno")
        output["dias_expediente_a_inicio"] = (start - approval).dt.days
        output["dias_terreno_a_inicio"] = (start - terrain).dt.days
        for column in ["dias_expediente_a_inicio", "dias_terreno_a_inicio"]:
            output[column] = output[column].where(output[column].abs().le(365 * 20))
        output["anio_inicio_obra"] = start.dt.year.astype(float)
        output["mes_inicio_obra"] = start.dt.month.astype(float)

        for column in DELAY_CAT_LOW + DELAY_CAT_HIGH:
            output[column] = _category(X, column)
        return output[DELAY_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(DELAY_FEATURES, dtype=object)


def financial_diagnostics(X: pd.DataFrame, cutoff: str = "2024-01-01") -> pd.DataFrame:
    """Target proxy y razones utilizadas por el modelo financiero."""

    X = _require_dataframe(X)
    start = _date(X, "FEC_INI_EJECUCION")
    end = _date(X, "FEC_FIN_EJECUCION")
    duration = (end - start).dt.days
    elapsed = (pd.Timestamp(cutoff) - start).dt.days
    pct_time = (elapsed / duration).clip(0, 1)
    total_accrued = _numeric(X, "DEVEN_ACUMUL_ANIO_ANT").fillna(0) + _numeric(
        X, "DEV_ANIO_ACTUAL"
    ).fillna(0)
    updated_cost = _numeric(X, "COSTO_ACTUALIZADO")
    pct_financial = (total_accrued / updated_cost).replace([np.inf, -np.inf], 0).clip(0, 1)
    physical = _numeric(X, "AVANCE_FISICO") / 100.0
    target = ((pct_time >= 0.50) & (pct_financial <= 0.15)).astype("int8")
    return pd.DataFrame(
        {
            "PCT_TIEMPO_TRANSCURRIDO": pct_time,
            "PCT_EJECUCION_FINANCIERA": pct_financial,
            "BRECHA_FISICA_FINANCIERA_M1": physical - pct_financial,
            "RIESGO_FINANCIERO_OBSERVADO": target,
        },
        index=X.index,
    )


def economic_diagnostics(X: pd.DataFrame) -> pd.DataFrame:
    viable = _numeric(X, "MONTO_VIABLE")
    updated = _numeric(X, "COSTO_ACTUALIZADO")
    variation = (updated - viable) / viable.where(viable.gt(0))
    target = variation.ge(0.20).astype("int8")
    return pd.DataFrame(
        {
            "VARIACION_COSTO": variation,
            "RIESGO_ECONOMICO_OBSERVADO": target,
        },
        index=X.index,
    )


def delay_diagnostics(X: pd.DataFrame) -> pd.DataFrame:
    actual = _numeric(X, "Avance Físico Real Acumulado (%)")
    planned = _numeric(X, "Avance Físico Programado Acumulado (%)")
    eligible = actual.notna() & planned.notna()
    target = pd.Series(np.nan, index=X.index)
    target.loc[eligible] = actual.loc[eligible].lt(planned.loc[eligible]).astype(int)
    return pd.DataFrame(
        {
            "BRECHA_AVANCE_FISICO": actual - planned,
            "ATRASO_OBSERVADO": target,
        },
        index=X.index,
    )


def build_cluster_features(X: pd.DataFrame) -> pd.DataFrame:
    X = _require_dataframe(X)
    viable = _numeric(X, "MONTO_VIABLE")
    updated = _numeric(X, "COSTO_ACTUALIZADO")
    accrued = _numeric(X, "DEVEN_ACUMUL_ANIO_ANT").fillna(0) + _numeric(
        X, "DEV_ANIO_ACTUAL"
    ).fillna(0)
    physical = _numeric(X, "Avance Físico Real Acumulado (%)")
    valid_cost = updated.gt(0) & viable.gt(0) & updated.ge(0.10 * viable)
    financial_pct = pd.Series(
        np.where(valid_cost, accrued / updated * 100, np.nan), index=X.index
    )

    output = pd.DataFrame(index=X.index)
    output["RATIO_SOBRECOSTO"] = np.where(
        viable.gt(0), (updated - viable) / viable, np.nan
    )
    output["PCT_EJEC_FIN_MEF"] = financial_pct
    output["BRECHA_FISICA_FINANCIERA"] = physical - financial_pct
    raw_map = {
        "DIAS_PARALIZADO": "Número de dias paralizado",
        "N_CONTROVERSIAS": "N° de controversias",
        "N_MODIFICACIONES": "N° de modificaciones",
        "N_ADICIONALES": "N° de adicionales de obra",
        "N_DEDUCTIVOS": "N° de deductivos de obra",
        "N_INFORMES_CONTROL": "N° Informes de control",
    }
    for new_column, raw_column in raw_map.items():
        output[new_column] = _numeric(X, raw_column).fillna(0).clip(lower=0)
    return output[CLUSTER_FEATURES]


class InvestmentClusterModel(BaseEstimator):
    """Pipeline K-Means completo: winsorización, RobustScaler, PCA y k=5."""

    def __init__(
        self,
        n_clusters: int = 5,
        n_components: int = 4,
        random_state: int = 42,
    ):
        self.n_clusters = n_clusters
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y=None):
        features = build_cluster_features(X)
        eligible = features.notna().all(axis=1)
        if not eligible.any():
            raise ValueError("No hay inversiones elegibles para entrenar la clusterización.")
        prepared = features.loc[eligible].copy()
        self.bounds_ = {}
        for column in CLUSTER_RATIOS:
            lower, upper = prepared[column].quantile([0.01, 0.99])
            self.bounds_[column] = (float(lower), float(upper))
            prepared[column] = prepared[column].clip(lower=lower, upper=upper)
        for column in CLUSTER_COUNTS:
            prepared[column] = np.log1p(prepared[column].clip(lower=0))

        self.scaler_ = RobustScaler().fit(prepared)
        scaled = self.scaler_.transform(prepared)
        self.pca_ = PCA(
            n_components=self.n_components, random_state=self.random_state
        ).fit(scaled)
        projected = self.pca_.transform(scaled)
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters,
            n_init=20,
            random_state=self.random_state,
        ).fit(projected)

        labels = self.kmeans_.labels_
        profiled = features.loc[eligible].copy()
        profiled["CLUSTER_ID"] = labels
        profile = profiled.groupby("CLUSTER_ID")[CLUSTER_FEATURES].median()
        profile["N_INVERSIONES"] = profiled.groupby("CLUSTER_ID").size()
        self.profile_table_ = profile
        self.profile_map_ = CLUSTER_PROFILES.copy()
        self.training_rows_ = int(eligible.sum())
        self.explained_variance_ = float(self.pca_.explained_variance_ratio_.sum())
        return self

    def _prepare(self, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        features = build_cluster_features(X)
        eligible = features.notna().all(axis=1)
        prepared = features.loc[eligible].copy()
        for column, (lower, upper) in self.bounds_.items():
            prepared[column] = prepared[column].clip(lower=lower, upper=upper)
        for column in CLUSTER_COUNTS:
            prepared[column] = np.log1p(prepared[column].clip(lower=0))
        return prepared, eligible

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = _require_dataframe(X)
        prepared, eligible = self._prepare(X)
        result = np.full(len(X), np.nan)
        if eligible.any():
            scaled = self.scaler_.transform(prepared)
            projected = self.pca_.transform(scaled)
            result[np.flatnonzero(eligible.to_numpy())] = self.kmeans_.predict(projected)
        return result

    def profile(self, labels: Iterable[float]) -> list[str | None]:
        return [
            self.profile_map_.get(int(label)) if pd.notna(label) else None
            for label in labels
        ]


def assign_risk_level(
    probabilities: Iterable[float], medium_threshold: float, high_threshold: float
) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=float)
    return np.select(
        [probabilities >= high_threshold, probabilities >= medium_threshold],
        ["ALTO", "MEDIO"],
        default="BAJO",
    )


def normalised_risk_score(
    probabilities: Iterable[float], medium_threshold: float, high_threshold: float
) -> np.ndarray:
    """Convierte probabilidades heterogéneas a severidad comparable 0-100."""

    p = np.clip(np.asarray(probabilities, dtype=float), 0, 1)
    medium = max(float(medium_threshold), 1e-6)
    high = min(max(float(high_threshold), medium + 1e-6), 1.0)
    score = np.empty_like(p)
    low_mask = p <= medium
    middle_mask = (p > medium) & (p <= high)
    high_mask = p > high
    score[low_mask] = 50.0 * p[low_mask] / medium
    score[middle_mask] = 50.0 + 25.0 * (
        (p[middle_mask] - medium) / (high - medium)
    )
    score[high_mask] = 75.0 + 25.0 * (
        (p[high_mask] - high) / max(1.0 - high, 1e-6)
    )
    return np.clip(score, 0, 100)

