"""Entrena una vez y serializa los cuatro modelos y la clusterización.

Uso:
    python train_models.py

La aplicación Streamlit nunca ejecuta este archivo: consulta la tabla Parquet
y los metadatos livianos generados aquí. Los .pkl quedan disponibles para
reproducibilidad y validación offline sin cargarse durante una consulta normal.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
import warnings
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    TargetEncoder,
)

from model_utils import (
    CLUSTER_FEATURES,
    DELAY_CAT_HIGH,
    DELAY_CAT_LOW,
    DELAY_FEATURES,
    DELAY_NUM_MONEY,
    DELAY_NUM_OTHER,
    ECONOMIC_CATEGORICAL,
    ECONOMIC_NUMERIC,
    ECONOMIC_RAW_FEATURES,
    FINANCIAL_CATEGORICAL,
    FINANCIAL_NUMERIC,
    OPERATIONAL_CATEGORICAL,
    OPERATIONAL_NUMERIC,
    DelayFeatureBuilder,
    EconomicFeatureBuilder,
    FinancialFeatureBuilder,
    InvestmentClusterModel,
    OperationalFeatureBuilder,
    assign_risk_level,
    build_cluster_features,
    delay_diagnostics,
    economic_diagnostics,
    financial_diagnostics,
    normalised_risk_score,
)

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
)


RANDOM_STATE = 42
APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
DATA_PATH = PROJECT_DIR / "Dataset_Maestro_92v.csv"
ARTIFACT_DIR = APP_DIR / "artifacts"
APP_DATA_PATH = ARTIFACT_DIR / "inversiones_app.parquet"
MODEL_METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
CLUSTER_RESULTS_PATH = (
    APP_DIR / "data" / "clustering" / "resultado_clustering_detallado.csv"
)

MODEL_METADATA_KEYS = (
    "key",
    "name",
    "model_family",
    "threshold",
    "statistical_threshold",
    "policy",
    "level_thresholds",
    "notebook_metrics",
    "target_definition",
    "scope_note",
    "maturity_days",
    "portfolio_threshold",
    "training_rows",
    "explained_variance",
)


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: dict) -> None:
    """Publica JSON completo; el manifiesto nunca queda escrito a medias."""
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def bundle_metadata(bundle: dict) -> dict:
    """Extrae la parte pequeña y serializable que consume la interfaz."""
    return {key: bundle[key] for key in MODEL_METADATA_KEYS if key in bundle}


def artifact_integrity(path: Path) -> dict[str, object]:
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def metrics(y_true, probability, threshold: float) -> dict[str, float]:
    probability = np.asarray(probability, dtype=float)
    prediction = probability >= threshold
    return {
        "n": int(len(y_true)),
        "prevalencia": float(np.mean(y_true)),
        "average_precision": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "brier": float(brier_score_loss(y_true, probability)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
    }


def numeric_transformer() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def categorical_transformer(min_frequency=None) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist"
                    if min_frequency is not None
                    else "ignore",
                    min_frequency=min_frequency,
                    dtype=np.float32,
                ),
            ),
        ]
    )


def fit_frozen_calibrator(
    base_pipeline: Pipeline,
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_cal: pd.DataFrame,
    y_cal: pd.Series,
    method: str,
) -> CalibratedClassifierCV:
    base_pipeline.fit(X_fit, y_fit)
    calibrated = CalibratedClassifierCV(
        estimator=FrozenEstimator(base_pipeline), method=method
    )
    calibrated.fit(X_cal, y_cal)
    return calibrated


def save_bundle(filename: str, bundle: dict) -> None:
    path = ARTIFACT_DIR / filename
    temporary = path.with_name(f"{path.name}.tmp")
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(path)
    log(f"Guardado {path.name} ({path.stat().st_size / 1024**2:.1f} MB)")


def train_financial(data: pd.DataFrame) -> dict:
    log("Entrenando riesgo 1/4: baja ejecución financiera")
    diagnostics = financial_diagnostics(data)
    target = diagnostics["RIESGO_FINANCIERO_OBSERVADO"].astype(int)
    indices = np.arange(len(data))
    idx_dev, idx_test = train_test_split(
        indices,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    preprocessor = ColumnTransformer(
        [
            ("num", numeric_transformer(), FINANCIAL_NUMERIC),
            ("cat", categorical_transformer(), FINANCIAL_CATEGORICAL),
        ]
    )
    pipeline = Pipeline(
        [
            ("features", FinancialFeatureBuilder()),
            ("preprocessor", preprocessor),
            (
                "classifier",
                LGBMClassifier(
                    n_estimators=800,
                    learning_rate=0.08,
                    num_leaves=127,
                    min_child_samples=10,
                    subsample=0.85,
                    subsample_freq=1,
                    colsample_bytree=1.0,
                    reg_lambda=5.0,
                    n_jobs=1,
                    verbosity=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    # El notebook v2 calibra el LightGBM candidato con tres pliegues sobre el
    # 70 % de entrenamiento. La prueba estratificada del 30 % queda intacta.
    model = CalibratedClassifierCV(
        estimator=pipeline,
        method="isotonic",
        cv=3,
        n_jobs=-1,
    )
    model.fit(data.iloc[idx_dev], target.iloc[idx_dev])
    probability_test = model.predict_proba(data.iloc[idx_test])[:, 1]
    bundle = {
        "key": "riesgo_financiero",
        "name": "Riesgo de baja ejecución financiera",
        "model": model,
        "model_family": "LightGBM optimizado y calibrado (isotónica, CV=3)",
        "threshold": 0.1204,
        "statistical_threshold": 0.31,
        "level_thresholds": {"medium": 0.1204, "high": 0.31},
        "features": FINANCIAL_NUMERIC + FINANCIAL_CATEGORICAL,
        "metrics": metrics(target.iloc[idx_test], probability_test, 0.1204),
        "notebook_metrics": {
            "roc_auc": 0.9659,
            "brier": 0.0326,
            "precision_operativa": 0.3403,
            "recall_operativo": 0.9615,
            "f1_operativo": 0.5027,
        },
        "target_definition": (
            "Al menos 50% del plazo transcurrido y ejecución financiera no mayor a 15%."
        ),
        "scope_note": "Diagnóstico del corte histórico; no es una calificación oficial.",
    }
    save_bundle("riesgo_financiero.pkl", bundle)
    return bundle


def train_economic(data: pd.DataFrame) -> dict:
    log("Entrenando riesgo 2/4: sobrecosto del proyecto")
    diagnostics = economic_diagnostics(data)
    viability = pd.to_datetime(data["FECHA_VIABILIDAD"], errors="coerce")
    registration = pd.to_datetime(data["FECHA_REGISTRO"], errors="coerce")
    eligible_amount = (
        pd.to_numeric(data["MONTO_VIABLE"], errors="coerce").gt(0)
        & pd.to_numeric(data["COSTO_ACTUALIZADO"], errors="coerce").notna()
    )
    valid_dates = viability.notna() & registration.notna()
    reference_date = max(registration[valid_dates].max(), viability[valid_dates].max())
    maturity_cutoff = reference_date - pd.Timedelta(days=730)
    eligible = eligible_amount & valid_dates & viability.le(maturity_cutoff)
    indices = data.index[eligible]
    cut_train = viability.loc[indices].quantile(0.56)
    cut_test = viability.loc[indices].quantile(0.80)
    idx_train = data.index[eligible & viability.lt(cut_train)]
    idx_test = data.index[eligible & viability.ge(cut_test)]
    target = diagnostics["RIESGO_ECONOMICO_OBSERVADO"].astype(int)

    preprocessor = ColumnTransformer(
        [
            (
                "cat",
                Pipeline(
                    [
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="infrequent_if_exist",
                                min_frequency=50,
                                dtype=np.float32,
                            ),
                        )
                    ]
                ),
                ECONOMIC_CATEGORICAL,
            ),
            (
                "num",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="median", add_indicator=True),
                        ),
                        ("scaler", StandardScaler()),
                    ]
                ),
                ECONOMIC_NUMERIC,
            ),
        ]
    )
    pipeline = Pipeline(
        [
            ("features", EconomicFeatureBuilder()),
            ("preprocessor", preprocessor),
            (
                "classifier",
                LGBMClassifier(
                    n_estimators=250,
                    learning_rate=0.05,
                    num_leaves=31,
                    min_child_samples=50,
                    subsample=0.80,
                    subsample_freq=1,
                    colsample_bytree=0.80,
                    reg_lambda=1.0,
                    n_jobs=-1,
                    verbosity=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    pipeline.fit(data.loc[idx_train], target.loc[idx_train])
    probability_test = pipeline.predict_proba(data.loc[idx_test])[:, 1]
    bundle = {
        "key": "riesgo_economico",
        "name": "Riesgo económico por sobrecosto",
        "model": pipeline,
        "model_family": "LightGBM",
        "threshold": 0.33,
        "statistical_threshold": 0.33,
        "policy": "Top 20% exploratorio de la cartera",
        "level_thresholds": {"medium_percentile": 0.80, "high_percentile": 0.90},
        "features": ECONOMIC_RAW_FEATURES,
        "metrics": metrics(target.loc[idx_test], probability_test, 0.33),
        "notebook_metrics": {
            "average_precision_test": 0.4966,
            "roc_auc_test": 0.6065,
            "brier_test": 0.2428,
            "precision_top20": 0.5508,
            "recall_top20": 0.2744,
            "lift_top20": 1.3716,
        },
        "target_definition": "Costo actualizado al menos 20% mayor que el monto viable.",
        "scope_note": (
            "Resultado exploratorio: el notebook no aprueba un umbral de decisión operativo."
        ),
        "maturity_days": 730,
    }
    save_bundle("riesgo_economico.pkl", bundle)
    return bundle


def train_operational(data: pd.DataFrame) -> dict:
    log("Entrenando riesgo 3/4: paralización de obras")
    reference_date = pd.to_datetime(data["FECHA_REGISTRO"], errors="coerce").max()
    target = (
        data["Existe Paralización"]
        .astype("string")
        .str.strip()
        .str.normalize("NFKD")
        .str.encode("ascii", errors="ignore")
        .str.decode("ascii")
        .str.upper()
        .eq("SI")
        .astype(int)
    )
    indices = np.arange(len(data))
    idx_dev, idx_test = train_test_split(
        indices,
        test_size=0.20,
        stratify=target,
        random_state=RANDOM_STATE,
    )
    preprocessor = ColumnTransformer(
        [
            ("num", numeric_transformer(), OPERATIONAL_NUMERIC),
            ("cat", categorical_transformer(), OPERATIONAL_CATEGORICAL),
        ]
    )
    pipeline = Pipeline(
        [
            (
                "features",
                OperationalFeatureBuilder(
                    reference_date=reference_date.strftime("%Y-%m-%d")
                ),
            ),
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=None,
                    min_samples_leaf=1,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    # El notebook v2 compara calibradores con tres pliegues y selecciona la
    # regresión isotónica sobre el 80 % reservado para entrenamiento.
    model = CalibratedClassifierCV(
        estimator=pipeline,
        method="isotonic",
        cv=3,
        n_jobs=1,
    )
    model.fit(data.iloc[idx_dev], target.iloc[idx_dev])
    probability_test = model.predict_proba(data.iloc[idx_test])[:, 1]
    bundle = {
        "key": "riesgo_operativo",
        "name": "Riesgo operativo de paralización",
        "model": model,
        "model_family": "Random Forest optimizado y calibrado (isotónica, CV=3)",
        "threshold": 0.1032,
        "statistical_threshold": 0.24,
        "level_thresholds": {"medium": 0.1032, "high": 0.24},
        "features": OPERATIONAL_NUMERIC + OPERATIONAL_CATEGORICAL,
        "metrics": metrics(target.iloc[idx_test], probability_test, 0.1032),
        "notebook_metrics": {
            "roc_auc": 0.8983,
            "brier": 0.0498,
            "precision_operativa": 0.2878,
            "recall_operativo": 0.7745,
            "f1_operativo": 0.4197,
        },
        "target_definition": "Existe al menos una obra paralizada asociada al CUI.",
        "scope_note": "Modelo diagnóstico del estado observado en INFOBRAS.",
    }
    save_bundle("riesgo_operativo.pkl", bundle)
    return bundle


def train_delay(data: pd.DataFrame) -> dict:
    log("Entrenando riesgo 4/4: atraso físico")
    diagnostics = delay_diagnostics(data)
    start_date = pd.to_datetime(data["Fecha de inicio de obra"], errors="coerce")
    eligible = diagnostics["ATRASO_OBSERVADO"].notna() & start_date.notna()
    # Un DataFrame explicita el orden temporal y resuelve empates por índice.
    ordering = pd.DataFrame(
        {"index": data.index[eligible], "date": start_date.loc[eligible].to_numpy()}
    ).sort_values(["date", "index"], kind="mergesort")
    idx_ordered = ordering["index"].to_numpy()
    n_train = int(np.floor(len(idx_ordered) * 0.80))
    idx_train = idx_ordered[:n_train]
    idx_test = idx_ordered[n_train:]
    n_fit = int(np.floor(len(idx_train) * 0.85))
    idx_fit = idx_train[:n_fit]
    idx_cal = idx_train[n_fit:]
    target = diagnostics["ATRASO_OBSERVADO"].astype("Int64")

    money_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="median", add_indicator=True),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    other_numeric_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="median", add_indicator=True),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    low_category_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="__NA__")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=20,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    high_category_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="__NA__")),
            (
                "target_encoder",
                TargetEncoder(
                    smooth=10.0,
                    target_type="binary",
                    cv=5,
                    shuffle=True,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("money", money_pipeline, DELAY_NUM_MONEY),
            ("num", other_numeric_pipeline, DELAY_NUM_OTHER),
            ("catlow", low_category_pipeline, DELAY_CAT_LOW),
            ("cathigh", high_category_pipeline, DELAY_CAT_HIGH),
        ]
    )
    pipeline = Pipeline(
        [
            ("features", DelayFeatureBuilder()),
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=500,
                    max_depth=None,
                    min_samples_leaf=1,
                    max_features="sqrt",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    model = fit_frozen_calibrator(
        pipeline,
        data.loc[idx_fit],
        target.loc[idx_fit].astype(int),
        data.loc[idx_cal],
        target.loc[idx_cal].astype(int),
        method="sigmoid",
    )
    probability_test = model.predict_proba(data.loc[idx_test])[:, 1]
    bundle = {
        "key": "riesgo_atraso",
        "name": "Riesgo de atraso físico",
        "model": model,
        "model_family": "Random Forest calibrado (Platt/sigmoide)",
        "threshold": 0.3548,
        "statistical_threshold": 0.3548,
        "level_thresholds": {"medium": 0.3548, "high": 0.60},
        "features": DELAY_FEATURES,
        "metrics": metrics(target.loc[idx_test].astype(int), probability_test, 0.3548),
        "notebook_metrics": {
            "average_precision": 0.6483,
            "roc_auc": 0.6991,
            "brier": 0.2212,
            "precision_operativa": 0.587,
            "recall_operativo": 0.807,
            "f1_operativo": 0.680,
        },
        "target_definition": "Avance físico real acumulado menor que el programado.",
        "scope_note": "Alerta temprana para revisión humana; no determina responsabilidad.",
    }
    save_bundle("riesgo_atraso.pkl", bundle)
    return bundle


def train_clustering(data: pd.DataFrame) -> dict:
    log("Entrenando clusterización K-Means")
    model = InvestmentClusterModel().fit(data)
    bundle = {
        "key": "clusterizacion",
        "name": "Tipología multidimensional de inversiones",
        "model": model,
        "model_family": "RobustScaler + PCA (4) + K-Means (k=5)",
        "features": CLUSTER_FEATURES,
        "profiles": model.profile_map_,
        "profile_table": model.profile_table_,
        "training_rows": model.training_rows_,
        "explained_variance": model.explained_variance_,
        "target_definition": (
            "Agrupamiento descriptivo sobre nueve indicadores físico-financieros "
            "y operativos."
        ),
        "scope_note": "Segmento descriptivo; el ID no es ordinal ni un nivel de riesgo.",
    }
    save_bundle("clusterizacion.pkl", bundle)
    return bundle


def build_app_data(
    data: pd.DataFrame,
    financial: dict,
    economic: dict,
    operational: dict,
    delay: dict,
    clustering: dict,
) -> tuple[pd.DataFrame, dict]:
    log("Calculando probabilidades por CUI para apertura instantánea")
    scored = data.copy()
    scored = pd.concat(
        [
            scored,
            financial_diagnostics(data),
            economic_diagnostics(data),
            delay_diagnostics(data),
            build_cluster_features(data).add_prefix("CLUSTER_FEATURE_"),
        ],
        axis=1,
    )

    scored["PROB_RIESGO_FINANCIERO"] = financial["model"].predict_proba(data)[:, 1]
    scored["PROB_RIESGO_ECONOMICO"] = economic["model"].predict_proba(data)[:, 1]
    scored["PROB_RIESGO_OPERATIVO"] = operational["model"].predict_proba(data)[:, 1]
    scored["PROB_RIESGO_ATRASO"] = delay["model"].predict_proba(data)[:, 1]

    scored["PERCENTIL_RIESGO_ECONOMICO"] = scored["PROB_RIESGO_ECONOMICO"].rank(
        pct=True, method="average"
    )
    economic_portfolio_threshold = float(scored["PROB_RIESGO_ECONOMICO"].quantile(0.80))
    economic["portfolio_threshold"] = economic_portfolio_threshold
    save_bundle("riesgo_economico.pkl", economic)

    scored["NIVEL_RIESGO_FINANCIERO"] = assign_risk_level(
        scored["PROB_RIESGO_FINANCIERO"],
        financial["level_thresholds"]["medium"],
        financial["level_thresholds"]["high"],
    )
    scored["NIVEL_RIESGO_ECONOMICO"] = np.select(
        [
            scored["PERCENTIL_RIESGO_ECONOMICO"].ge(0.90),
            scored["PERCENTIL_RIESGO_ECONOMICO"].ge(0.80),
        ],
        ["ALTO", "MEDIO"],
        default="BAJO",
    )
    scored["NIVEL_RIESGO_OPERATIVO"] = assign_risk_level(
        scored["PROB_RIESGO_OPERATIVO"],
        operational["level_thresholds"]["medium"],
        operational["level_thresholds"]["high"],
    )
    scored["NIVEL_RIESGO_ATRASO"] = assign_risk_level(
        scored["PROB_RIESGO_ATRASO"],
        delay["level_thresholds"]["medium"],
        delay["level_thresholds"]["high"],
    )

    severity_columns = []
    definitions = [
        (
            "FINANCIERO",
            scored["PROB_RIESGO_FINANCIERO"],
            financial["level_thresholds"]["medium"],
            financial["level_thresholds"]["high"],
        ),
        (
            "ECONOMICO",
            scored["PERCENTIL_RIESGO_ECONOMICO"],
            0.80,
            0.90,
        ),
        (
            "OPERATIVO",
            scored["PROB_RIESGO_OPERATIVO"],
            operational["level_thresholds"]["medium"],
            operational["level_thresholds"]["high"],
        ),
        (
            "ATRASO",
            scored["PROB_RIESGO_ATRASO"],
            delay["level_thresholds"]["medium"],
            delay["level_thresholds"]["high"],
        ),
    ]
    for key, values, medium, high in definitions:
        column = f"SEVERIDAD_{key}"
        scored[column] = normalised_risk_score(values, medium, high)
        severity_columns.append(column)

    scored["INDICE_RIESGO_GLOBAL"] = scored[severity_columns].mean(axis=1)
    level_columns = [
        "NIVEL_RIESGO_FINANCIERO",
        "NIVEL_RIESGO_ECONOMICO",
        "NIVEL_RIESGO_OPERATIVO",
        "NIVEL_RIESGO_ATRASO",
    ]
    alerts = scored[level_columns].isin(["MEDIO", "ALTO"]).sum(axis=1)
    any_high = scored[level_columns].eq("ALTO").any(axis=1)
    scored["NUM_ALERTAS_RIESGO"] = alerts
    scored["NIVEL_RIESGO_GLOBAL"] = np.select(
        [any_high | alerts.ge(2), alerts.eq(1)], ["ALTO", "MEDIO"], default="BAJO"
    )

    cluster_labels = clustering["model"].predict(data)
    scored["CLUSTER_ID"] = pd.array(cluster_labels, dtype="Int64")
    scored["CLUSTER_PROFILE"] = clustering["model"].profile(cluster_labels)

    # Se conserva solo lo necesario para la interfaz y para inferencia directa.
    display_columns = {
        "CODIGO_UNICO",
        "CODIGO_SNIP",
        "NOMBRE_INVERSION",
        "NOMBRE_UEI",
        "NOMBRE_UEP",
        "NIVEL",
        "SECTOR",
        "ENTIDAD",
        "SITUACION",
        "FUNCION",
        "PROGRAMA",
        "SUBPROGRAMA",
        "TIPO_INVERSION",
        "DES_MODALIDAD",
        "DEPARTAMENTO",
        "PROVINCIA",
        "DISTRITO",
        "MONTO_VIABLE",
        "COSTO_ACTUALIZADO",
        "DEVEN_ACUMUL_ANIO_ANT",
        "DEV_ANIO_ACTUAL",
        "AVANCE_FISICO",
        "AVANCE_EJECUCION",
        "REGISTRADO_PMI",
        "EXPEDIENTE_TECNICO",
        "TIENE_F8",
        "TIENE_F12B",
        "TIENE_AVAN_FISICO",
        "ETAPA_F8",
        "Estado de ejecución",
        "Estado del proyecto",
        "Existe Paralización",
        "Causal de paralización",
        "Número de dias paralizado",
        "N° de controversias",
        "N° de modificaciones",
        "N° de adicionales de obra",
        "N° de deductivos de obra",
        "N° Informes de control",
        "N° Comentarios ciudadanos",
        "Avance Físico Real Acumulado (%)",
        "Avance Físico Programado Acumulado (%)",
        "Plazo de ejecución (en dias)",
        "Nuevo Plazo de ejecución (en dias)",
        "Porcentaje de terreno entregado",
        "Fecha de inicio de obra",
        "Fecha de aprobación del expediente",
        "Fecha de entrega del terreno",
        "Fecha finalización reprogramada de obra",
        "FEC_INI_EJECUCION",
        "FEC_FIN_EJECUCION",
        "FEC_INI_EJEC_FISICA",
        "FEC_FIN_EJEC_FISICA",
        "FECHA_REGISTRO",
        "FECHA_VIABILIDAD",
        "NUM_HABITANTES_BENEF",
        "Modalidad de ejecución de la obra",
        "¿Corresponde a un saldo de Obra?",
        "Naturaleza de la obra",
        "Tipo de obra - Clasificador Nivel 1",
        "Tipo de obra - Clasificador Nivel 2",
        "Tipo de obra - Clasificador Nivel 3",
        "Marca Reconstrucción con Cambios (Si/No)",
        "Marca Reactivación Economicas (Si/No)",
        "Tipo de ubicación (exacta/referencial)",
        "Tipo de entrega",
        "IND_IOARR_EMERG",
        "Costo de obra en soles según ET en soles",
        "Monto del contrato  en soles",
        "Monto del contrato  en soles.1",
        "ULTIMO_DEVENGADO",
    }
    generated_columns = {
        column
        for column in scored.columns
        if column.startswith(
            (
                "PROB_",
                "NIVEL_",
                "SEVERIDAD_",
                "PERCENTIL_",
                "CLUSTER_FEATURE_",
            )
        )
    } | {
        "PCT_TIEMPO_TRANSCURRIDO",
        "PCT_EJECUCION_FINANCIERA",
        "BRECHA_FISICA_FINANCIERA_M1",
        "RIESGO_FINANCIERO_OBSERVADO",
        "VARIACION_COSTO",
        "RIESGO_ECONOMICO_OBSERVADO",
        "BRECHA_AVANCE_FISICO",
        "ATRASO_OBSERVADO",
        "INDICE_RIESGO_GLOBAL",
        "NUM_ALERTAS_RIESGO",
        "CLUSTER_ID",
        "CLUSTER_PROFILE",
    }
    keep = [
        column
        for column in scored.columns
        if column in display_columns or column in generated_columns
    ]
    app_data = scored[keep].copy()

    complete = app_data["CLUSTER_ID"].notna() & app_data["NOMBRE_INVERSION"].notna()
    if complete.any():
        default_index = app_data.loc[complete, "INDICE_RIESGO_GLOBAL"].idxmax()
    else:
        default_index = app_data["INDICE_RIESGO_GLOBAL"].idxmax()
    default_cui = int(app_data.loc[default_index, "CODIGO_UNICO"])

    portfolio = {
        "default_cui": default_cui,
        "rows": int(len(app_data)),
        "columns_source": int(data.shape[1]),
        "cui_unique": int(data["CODIGO_UNICO"].nunique()),
        "economic_top20_threshold": economic_portfolio_threshold,
        "global_method": (
            "Índice 0-100: promedio de cuatro severidades normalizadas. Nivel global "
            "conservador: alto si existe un riesgo alto o dos alertas; medio si hay "
            "una alerta; bajo si no hay alertas. El componente económico usa cortes "
            "percentiles exploratorios, no un umbral operativo aprobado."
        ),
    }
    return app_data, portfolio


def validate_detailed_clustering(app_data: pd.DataFrame) -> None:
    """Impide publicar una corrida mezclada con un CSV detallado desactualizado."""
    if not CLUSTER_RESULTS_PATH.is_file():
        raise FileNotFoundError(
            "Falta el resultado detallado de clustering: "
            f"{CLUSTER_RESULTS_PATH}. Genérelo antes de publicar la corrida."
        )
    detailed = pd.read_csv(
        CLUSTER_RESULTS_PATH,
        usecols=["CODIGO_UNICO", "CLUSTER_ID", "CLUSTER_PROFILE"],
    )
    expected = app_data.loc[
        app_data["CLUSTER_ID"].notna(),
        ["CODIGO_UNICO", "CLUSTER_ID", "CLUSTER_PROFILE"],
    ].copy()
    expected["CODIGO_UNICO"] = expected["CODIGO_UNICO"].astype("int64")
    expected["CLUSTER_ID"] = expected["CLUSTER_ID"].astype("int64")
    detailed["CODIGO_UNICO"] = detailed["CODIGO_UNICO"].astype("int64")
    detailed["CLUSTER_ID"] = detailed["CLUSTER_ID"].astype("int64")
    expected = expected.sort_values("CODIGO_UNICO").reset_index(drop=True)
    detailed = detailed.sort_values("CODIGO_UNICO").reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(expected, detailed, check_dtype=False)
    except AssertionError as exc:
        raise ValueError(
            "El CSV detallado de clustering no corresponde a la corrida actual. "
            "Regénerelo antes de publicar los artefactos."
        ) from exc


def main() -> None:
    start = time.perf_counter()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"No se encontró el dataset: {DATA_PATH}")
    log(f"Leyendo {DATA_PATH.name}")
    data = pd.read_csv(DATA_PATH, encoding="utf-8-sig", low_memory=False)
    data.columns = [column.replace("\ufeff", "") for column in data.columns]
    if data["CODIGO_UNICO"].duplicated().any():
        raise ValueError("CODIGO_UNICO debe ser único para el aplicativo.")

    financial = train_financial(data)
    economic = train_economic(data)
    operational = train_operational(data)
    delay = train_delay(data)
    clustering = train_clustering(data)
    app_data, portfolio = build_app_data(
        data, financial, economic, operational, delay, clustering
    )
    validate_detailed_clustering(app_data)

    temporary_app_data = APP_DATA_PATH.with_name("inversiones_app.tmp.parquet")
    app_data.to_parquet(temporary_app_data, index=False, compression="zstd")
    temporary_app_data.replace(APP_DATA_PATH)
    log(
        f"Guardado {APP_DATA_PATH.name} "
        f"({APP_DATA_PATH.stat().st_size / 1024**2:.1f} MB)"
    )

    model_metadata = {
        "financiero": bundle_metadata(financial),
        "economico": bundle_metadata(economic),
        "operativo": bundle_metadata(operational),
        "atraso": bundle_metadata(delay),
        "cluster": bundle_metadata(clustering),
    }
    atomic_write_json(MODEL_METADATA_PATH, model_metadata)

    artifact_paths = {
        "riesgo_financiero": ARTIFACT_DIR / "riesgo_financiero.pkl",
        "riesgo_economico": ARTIFACT_DIR / "riesgo_economico.pkl",
        "riesgo_operativo": ARTIFACT_DIR / "riesgo_operativo.pkl",
        "riesgo_atraso": ARTIFACT_DIR / "riesgo_atraso.pkl",
        "clusterizacion": ARTIFACT_DIR / "clusterizacion.pkl",
        "app_data": APP_DATA_PATH,
        "model_metadata": MODEL_METADATA_PATH,
        "cluster_results": CLUSTER_RESULTS_PATH,
    }
    integrity = {
        key: artifact_integrity(path) for key, path in artifact_paths.items()
    }

    generated_at = datetime.now(ZoneInfo("America/Lima")).isoformat(timespec="seconds")
    manifest = {
        "app_name": "Riesgo de Inversiones Públicas",
        "deployment_version": "v2",
        "source_notebook": "Modelo_Consolidado_Riesgo_Inversiones Publicas_v2.ipynb",
        "generated_at": generated_at,
        "dataset": {
            "file": DATA_PATH.name,
            "sha256": sha256_file(DATA_PATH),
            "rows": int(data.shape[0]),
            "columns": int(data.shape[1]),
            "cui_unique": int(data["CODIGO_UNICO"].nunique()),
            "year_process": 2026,
        },
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "joblib": joblib.__version__,
        },
        "artifacts": {
            "riesgo_financiero": "riesgo_financiero.pkl",
            "riesgo_economico": "riesgo_economico.pkl",
            "riesgo_operativo": "riesgo_operativo.pkl",
            "riesgo_atraso": "riesgo_atraso.pkl",
            "clusterizacion": "clusterizacion.pkl",
            "app_data": APP_DATA_PATH.name,
            "model_metadata": MODEL_METADATA_PATH.name,
            "cluster_results": str(CLUSTER_RESULTS_PATH.relative_to(APP_DIR)),
        },
        "integrity": integrity,
        "portfolio": portfolio,
        "elapsed_training_seconds": round(time.perf_counter() - start, 2),
    }
    atomic_write_json(ARTIFACT_DIR / "manifest.json", manifest)
    log(
        f"Proceso completo en {manifest['elapsed_training_seconds'] / 60:.1f} min. "
        "La app ya no necesita reentrenar."
    )


if __name__ == "__main__":
    main()
