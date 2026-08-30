from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
MEF_SOURCE_URL = (
    "https://datosabiertos.mef.gob.pe/dataset/detalle-de-inversiones/"
    "resource/f9cc4ba0-931a-4b70-86c9-eacbd8c68596"
)
INFOBRAS_SOURCE_URL = "https://infobras.contraloria.gob.pe/InfobrasWeb/DataSets"


class StreamlitSmokeTest(unittest.TestCase):
    def test_seven_tabs_and_cui_search(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=120).run(timeout=120)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.tabs), 7)
        self.assertEqual(
            [tab.label for tab in app.tabs],
            [
                "01 · Resumen ejecutivo",
                "02 · Riesgo Financiero",
                "03 · Riesgo Económico",
                "04 · Riesgo Operativo",
                "05 · Riesgo de Gestión",
                "06 · Clusterización",
                "07 · Información",
            ],
        )

        rendered_html = [element.value for element in app.markdown]
        self.assertEqual(
            sum("Objetivo del modelo" in block for block in rendered_html),
            4,
        )
        for label in ("Monto viable", "Costo actualizado", "Devengado acumulado"):
            self.assertTrue(
                any(label in block and " MM" in block for block in rendered_html),
                f"{label} debe mostrarse en millones de soles",
            )

        for source_url in (MEF_SOURCE_URL, INFOBRAS_SOURCE_URL):
            self.assertTrue(
                any(source_url in block for block in rendered_html),
                f"La fuente oficial debe renderizarse: {source_url}",
            )
        index_method = [
            block
            for block in rendered_html
            if "¿Cómo se calcula el índice global normalizado?" in block
        ]
        self.assertEqual(len(index_method), 1)
        for phrase in (
            "el umbral medio a 50",
            "el umbral alto a 75",
            "cortes de 0.80 y 0.90",
            "promedio simple, con igual peso",
            "No es una quinta probabilidad",
        ):
            self.assertIn(phrase, index_method[0])

        app.text_input[0].set_value("2233850")
        app.button[0].click()
        app.run(timeout=120)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.text_input[0].value, "2233850")
        self.assertEqual(len(app.warning), 0)
        self.assertEqual(len(app.error), 0)

        app.text_input[0].set_value("2623129")
        app.button[0].click()
        app.run(timeout=120)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.text_input[0].value, "2623129")
        self.assertEqual(len(app.error), 0)
        rendered_html = [element.value for element in app.markdown]
        self.assertTrue(
            any(
                "Sin señales relevantes de riesgo operativo" in block
                for block in rendered_html
            )
        )


if __name__ == "__main__":
    unittest.main()
