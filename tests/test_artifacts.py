from __future__ import annotations

import ast
import hashlib
import json
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


APP_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = APP_DIR / "artifacts"
CLUSTER_DATA_PATH = (
    APP_DIR / "data" / "clustering" / "resultado_clustering_detallado.csv"
)
MEF_SOURCE_URL = (
    "https://datosabiertos.mef.gob.pe/dataset/detalle-de-inversiones/"
    "resource/f9cc4ba0-931a-4b70-86c9-eacbd8c68596"
)
INFOBRAS_SOURCE_URL = "https://infobras.contraloria.gob.pe/InfobrasWeb/DataSets"
EXPECTED_CLUSTER_PROFILES = {
    0: "Ejecución estable y baja incidencia",
    1: "Paralización y complejidad operativa",
    2: "Desbalance físico-financiero negativo",
    3: "Alto sobrecosto y complejidad de gestión",
    4: "Baja ejecución financiera y desbalance positivo",
}
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import model_utils  # noqa: E402,F401


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ArtifactContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(
            (ARTIFACT_DIR / "manifest.json").read_text(encoding="utf-8")
        )
        cls.data = pd.read_parquet(ARTIFACT_DIR / "inversiones_app.parquet")
        cls.cluster_data = pd.read_csv(
            CLUSTER_DATA_PATH,
            usecols=["CODIGO_UNICO", "CLUSTER_ID", "CLUSTER_PROFILE"],
        )
        cls._bundle_cache = {}

    @classmethod
    def load_bundle(cls, filename: str) -> dict:
        if filename not in cls._bundle_cache:
            cls._bundle_cache[filename] = joblib.load(ARTIFACT_DIR / filename)
        return cls._bundle_cache[filename]

    def test_inventory_and_portfolio_contract(self):
        expected = {
            "riesgo_financiero.pkl",
            "riesgo_economico.pkl",
            "riesgo_operativo.pkl",
            "riesgo_atraso.pkl",
            "clusterizacion.pkl",
            "model_metadata.json",
        }
        self.assertTrue(all((ARTIFACT_DIR / name).exists() for name in expected))
        self.assertEqual(len(self.data), 64_466)
        self.assertEqual(self.data["CODIGO_UNICO"].nunique(), 64_466)
        self.assertFalse(self.data["CODIGO_UNICO"].isna().any())

    def test_manifest_integrity_matches_every_artifact(self):
        paths = {
            "riesgo_financiero": ARTIFACT_DIR / "riesgo_financiero.pkl",
            "riesgo_economico": ARTIFACT_DIR / "riesgo_economico.pkl",
            "riesgo_operativo": ARTIFACT_DIR / "riesgo_operativo.pkl",
            "riesgo_atraso": ARTIFACT_DIR / "riesgo_atraso.pkl",
            "clusterizacion": ARTIFACT_DIR / "clusterizacion.pkl",
            "app_data": ARTIFACT_DIR / "inversiones_app.parquet",
            "model_metadata": ARTIFACT_DIR / "model_metadata.json",
            "cluster_results": CLUSTER_DATA_PATH,
        }
        self.assertEqual(set(self.manifest["integrity"]), set(paths))
        for key, path in paths.items():
            contract = self.manifest["integrity"][key]
            self.assertEqual(path.stat().st_size, contract["bytes"], key)
            self.assertEqual(
                file_sha256(path),
                contract["sha256"],
                key,
            )

    def test_precomputed_probabilities_and_levels(self):
        probability_columns = [
            "PROB_RIESGO_FINANCIERO",
            "PROB_RIESGO_ECONOMICO",
            "PROB_RIESGO_OPERATIVO",
            "PROB_RIESGO_ATRASO",
        ]
        for column in probability_columns:
            self.assertTrue(self.data[column].between(0, 1).all(), column)
        allowed = {"ALTO", "MEDIO", "BAJO"}
        self.assertTrue(set(self.data["NIVEL_RIESGO_GLOBAL"]).issubset(allowed))
        self.assertTrue(self.data["INDICE_RIESGO_GLOBAL"].between(0, 100).all())

    def test_detailed_clustering_matches_parquet_exactly(self):
        detailed = self.cluster_data
        self.assertEqual(len(detailed), 44_407)
        self.assertEqual(detailed["CODIGO_UNICO"].nunique(), 44_407)
        self.assertFalse(detailed["CODIGO_UNICO"].isna().any())
        self.assertEqual(set(detailed["CLUSTER_ID"].astype(int)), set(range(5)))

        profiles_per_cluster = detailed.groupby("CLUSTER_ID")[
            "CLUSTER_PROFILE"
        ].nunique(dropna=False)
        self.assertTrue(profiles_per_cluster.eq(1).all())
        profile_mapping = (
            detailed.groupby("CLUSTER_ID")["CLUSTER_PROFILE"].first().to_dict()
        )
        self.assertEqual(profile_mapping, EXPECTED_CLUSTER_PROFILES)

        expected = detailed.sort_values("CODIGO_UNICO").reset_index(drop=True)
        actual = self.data.loc[
            self.data["CLUSTER_ID"].notna(),
            ["CODIGO_UNICO", "CLUSTER_ID", "CLUSTER_PROFILE"],
        ].copy()
        actual["CLUSTER_ID"] = actual["CLUSTER_ID"].astype(int)
        actual = actual.sort_values("CODIGO_UNICO").reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False)

    def test_v2_financial_and_operational_bundle_contract(self):
        financial = self.load_bundle("riesgo_financiero.pkl")
        operational = self.load_bundle("riesgo_operativo.pkl")

        self.assertEqual(
            financial["model_family"],
            "LightGBM optimizado y calibrado (isotónica, CV=3)",
        )
        self.assertAlmostEqual(financial["threshold"], 0.1204)
        self.assertAlmostEqual(financial["statistical_threshold"], 0.31)
        self.assertEqual(
            financial["level_thresholds"], {"medium": 0.1204, "high": 0.31}
        )

        self.assertEqual(
            operational["model_family"],
            "Random Forest optimizado y calibrado (isotónica, CV=3)",
        )
        self.assertAlmostEqual(operational["threshold"], 0.1032)
        self.assertAlmostEqual(operational["statistical_threshold"], 0.24)
        self.assertEqual(
            operational["level_thresholds"], {"medium": 0.1032, "high": 0.24}
        )

    def test_direct_model_inference_for_default_cui(self):
        default_cui = self.manifest["portfolio"]["default_cui"]
        row = self.data.loc[self.data["CODIGO_UNICO"].eq(default_cui)].head(1)
        mapping = {
            "riesgo_financiero.pkl": "PROB_RIESGO_FINANCIERO",
            "riesgo_economico.pkl": "PROB_RIESGO_ECONOMICO",
            "riesgo_operativo.pkl": "PROB_RIESGO_OPERATIVO",
            "riesgo_atraso.pkl": "PROB_RIESGO_ATRASO",
        }
        for filename, column in mapping.items():
            bundle = self.load_bundle(filename)
            probability = float(bundle["model"].predict_proba(row)[:, 1][0])
            self.assertGreaterEqual(probability, 0)
            self.assertLessEqual(probability, 1)
            self.assertAlmostEqual(probability, float(row.iloc[0][column]), places=8)

    def test_cluster_bundle_predicts_or_returns_missing(self):
        bundle = self.load_bundle("clusterizacion.pkl")
        clustered = self.data[self.data["CLUSTER_ID"].notna()].head(1)
        prediction = bundle["model"].predict(clustered)[0]
        self.assertTrue(np.isfinite(prediction))
        self.assertEqual(int(prediction), int(clustered.iloc[0]["CLUSTER_ID"]))

    def test_streamlit_app_never_fits_models(self):
        source = (APP_DIR / "app.py").read_text(encoding="utf-8")
        self.assertNotIn(".fit(", source)
        self.assertNotIn("joblib.load", source)
        self.assertIn("model_metadata.json", source)
        self.assertIn("show_thresholds=False", source)
        self.assertIn("level_override=global_level", source)
        self.assertEqual(source.count("st.tabs("), 1)
        labels = [
            "01 · Resumen ejecutivo",
            "02 · Riesgo Financiero",
            "03 · Riesgo Económico",
            "04 · Riesgo Operativo",
            "05 · Riesgo de Gestión",
            "06 · Clusterización",
            "07 · Información",
        ]
        for label in labels:
            self.assertIn(label, source)

    def test_streamlit_source_contains_official_links_and_index_method(self):
        source = (APP_DIR / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        constants = {}
        for node in tree.body:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, ast.Name):
                continue
            try:
                constants[target.id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue

        self.assertEqual(constants.get("MEF_SOURCE_URL"), MEF_SOURCE_URL)
        self.assertEqual(constants.get("INFOBRAS_SOURCE_URL"), INFOBRAS_SOURCE_URL)
        for phrase in (
            "¿Cómo se calcula el índice global normalizado?",
            "el umbral medio a 50",
            "el umbral alto a 75",
            "cortes de 0.80 y 0.90",
            "promedio simple, con igual peso",
            "No es una quinta probabilidad",
            "El nivel global se asigna por una regla aparte",
            "no es un umbral operativo aprobado",
        ):
            self.assertIn(phrase, source)

        cluster_source = (APP_DIR / "cluster_view.py").read_text(encoding="utf-8")
        self.assertNotIn("44,407", cluster_source)


if __name__ == "__main__":
    unittest.main()
