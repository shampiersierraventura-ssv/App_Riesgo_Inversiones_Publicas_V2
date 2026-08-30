"""Vista integrada de clusterización para el aplicativo Streamlit."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
CLUSTER_DATA_PATH = (
    APP_DIR / "data" / "clustering" / "resultado_clustering_detallado.csv"
)

FEATURES = (
    "RATIO_SOBRECOSTO",
    "PCT_EJEC_FIN_MEF",
    "BRECHA_FISICA_FINANCIERA",
    "DIAS_PARALIZADO",
    "N_CONTROVERSIAS",
    "N_MODIFICACIONES",
    "N_ADICIONALES",
    "N_DEDUCTIVOS",
    "N_INFORMES_CONTROL",
)

FEATURE_LABELS = {
    "RATIO_SOBRECOSTO": "Sobrecosto relativo",
    "PCT_EJEC_FIN_MEF": "Ejecución financiera",
    "BRECHA_FISICA_FINANCIERA": "Brecha físico-financiera",
    "DIAS_PARALIZADO": "Días paralizado",
    "N_CONTROVERSIAS": "Controversias",
    "N_MODIFICACIONES": "Modificaciones",
    "N_ADICIONALES": "Adicionales",
    "N_DEDUCTIVOS": "Deductivos",
    "N_INFORMES_CONTROL": "Informes de control",
}

PROFILE_DETAILS = {
    0: {
        "name": "Ejecución estable y baja incidencia",
        "description": (
            "Perfil mayoritario con ejecución financiera alta, brecha físico-financiera "
            "cercana al equilibrio y baja presencia de paralización."
        ),
        "recommendation": (
            "Mantener seguimiento regular y verificar que la estabilidad observada se "
            "sostenga durante la ejecución."
        ),
    },
    1: {
        "name": "Paralización y complejidad operativa",
        "description": (
            "Perfil asociado principalmente a inversiones con paralización y mayor "
            "presencia de modificaciones y acciones de control."
        ),
        "recommendation": (
            "Priorizar la revisión de las causas de paralización, las modificaciones "
            "contractuales y el seguimiento de acciones de control."
        ),
    },
    2: {
        "name": "Desbalance físico-financiero negativo",
        "description": (
            "Perfil en el que la ejecución financiera se encuentra considerablemente "
            "por encima del avance físico registrado."
        ),
        "recommendation": (
            "Revisar la consistencia entre avance físico, ejecución financiera, "
            "devengado y valorizaciones registradas."
        ),
    },
    3: {
        "name": "Alto sobrecosto y complejidad de gestión",
        "description": (
            "Perfil caracterizado por elevados sobrecostos y mayor presencia de "
            "modificaciones, adicionales e informes de control."
        ),
        "recommendation": (
            "Priorizar el seguimiento de costos, adicionales, modificaciones y "
            "observaciones derivadas de acciones de control."
        ),
    },
    4: {
        "name": "Baja ejecución financiera y desbalance positivo",
        "description": (
            "Perfil caracterizado por baja ejecución financiera y un avance físico "
            "reportado superior al nivel de ejecución presupuestal."
        ),
        "recommendation": (
            "Revisar el ritmo de ejecución presupuestal y su coherencia con el "
            "avance físico registrado."
        ),
    },
}

REQUIRED_COLUMNS = {
    "CODIGO_UNICO",
    "CLUSTER_ID",
    "CLUSTER_PROFILE",
    *FEATURES,
}

__all__ = [
    "CLUSTER_DATA_PATH",
    "load_cluster_results",
    "render_cluster_view",
]


@st.cache_data(show_spinner=False)
def load_cluster_results() -> pd.DataFrame:
    """Carga y normaliza los resultados precalculados del clustering."""
    if not CLUSTER_DATA_PATH.is_file():
        raise FileNotFoundError(
            f"No se encontró el resultado de clustering en {CLUSTER_DATA_PATH}."
        )

    results = pd.read_csv(CLUSTER_DATA_PATH, low_memory=False)
    missing_columns = REQUIRED_COLUMNS.difference(results.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"El resultado de clustering no contiene: {missing}.")

    results = results.copy()
    results["CODIGO_UNICO"] = pd.to_numeric(
        results["CODIGO_UNICO"], errors="coerce"
    ).astype("Int64")
    results["CLUSTER_ID"] = pd.to_numeric(
        results["CLUSTER_ID"], errors="coerce"
    ).astype("Int64")
    for feature in FEATURES:
        results[feature] = pd.to_numeric(results[feature], errors="coerce")
    return results


def _display_text(value: Any, fallback: str = "Sin registro") -> str:
    if value is None:
        return fallback
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        missing = False
    if isinstance(missing, (bool, np.bool_)) and missing:
        return fallback
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "nat", "<na>"}:
        return fallback
    return text


def _html_text(value: Any, fallback: str = "Sin registro") -> str:
    return html.escape(_display_text(value, fallback), quote=True)


def _finite_number(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return np.nan
    return numeric if np.isfinite(numeric) else np.nan


def _format_feature(feature: str, value: Any) -> str:
    numeric = _finite_number(value)
    if np.isnan(numeric):
        return "N/D"
    if feature == "RATIO_SOBRECOSTO":
        return f"{numeric * 100:,.1f}%"
    if feature in {"PCT_EJEC_FIN_MEF", "BRECHA_FISICA_FINANCIERA"}:
        return f"{numeric:,.1f}%"
    return f"{numeric:,.0f}"


def _format_money(value: Any) -> str:
    numeric = _finite_number(value)
    return "Sin dato" if np.isnan(numeric) else f"S/ {numeric:,.0f}"


def _percentile_rank(series: pd.Series, value: Any) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    numeric = _finite_number(value)
    if values.empty or np.isnan(numeric):
        return np.nan
    less = values.lt(numeric).sum()
    equal = values.eq(numeric).sum()
    return float((less + 0.5 * equal) / len(values) * 100)


def _first_available(investment: pd.Series, *columns: str) -> str:
    for column in columns:
        value = _display_text(investment.get(column), "")
        if value:
            return value
    return "Sin registro"


def _render_investment_sheet(selected_cui: int, investment: pd.Series) -> None:
    st.markdown("### Ficha descriptiva de la inversión")

    fields = [
        ("CUI", selected_cui),
        ("Inversión", investment.get("NOMBRE_INVERSION")),
        ("Entidad", investment.get("ENTIDAD")),
        ("Sector", investment.get("SECTOR")),
        ("Nivel", investment.get("NIVEL")),
        ("Tipo de inversión", investment.get("TIPO_INVERSION")),
        (
            "Modalidad",
            _first_available(
                investment,
                "Modalidad de ejecución de la obra",
                "DES_MODALIDAD",
            ),
        ),
        ("Departamento", investment.get("DEPARTAMENTO")),
        ("Provincia", investment.get("PROVINCIA")),
        ("Distrito", investment.get("DISTRITO")),
        ("Situación", investment.get("SITUACION")),
    ]
    items = "".join(
        (
            '<div class="data-item">'
            f'<div class="k">{_html_text(label)}</div>'
            f'<div class="v">{_html_text(value)}</div>'
            "</div>"
        )
        for label, value in fields
    )
    st.markdown(
        f'<div class="data-strip">{items}</div>',
        unsafe_allow_html=True,
    )

    amount_columns = st.columns(2)
    amount_columns[0].metric(
        "Monto viable",
        _format_money(investment.get("MONTO_VIABLE")),
    )
    amount_columns[1].metric(
        "Costo actualizado",
        _format_money(investment.get("COSTO_ACTUALIZADO")),
    )


def _render_methodology_note(cluster_count: int) -> None:
    st.markdown(
        f"""
        <div class="notice">
          <strong>Segmento descriptivo, no nivel de riesgo.</strong>
          El clustering fue construido sobre {cluster_count:,} inversiones con información válida.
          Los IDs 0–4 son etiquetas nominales y no expresan una jerarquía de riesgo.
          A diferencia de los modelos supervisados, este modelo no utiliza un umbral de
          clasificación, no genera probabilidades y no usa SHAP para interpretar el perfil.
          La clusterización no participa en el cálculo del nivel global.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_cluster_view(
    selected_cui: int,
    investment: pd.Series,
    plot_config: dict,
) -> None:
    """Renderiza el perfil de clustering asociado al CUI seleccionado."""
    try:
        cui = int(selected_cui)
    except (TypeError, ValueError, OverflowError):
        st.warning("No fue posible identificar un CUI válido para la clusterización.")
        return

    if not isinstance(investment, pd.Series):
        try:
            investment = pd.Series(investment)
        except (TypeError, ValueError):
            st.warning("No fue posible leer la ficha descriptiva de la inversión.")
            return

    _render_investment_sheet(cui, investment)
    st.divider()

    try:
        clusters = load_cluster_results()
    except (FileNotFoundError, OSError, ValueError, pd.errors.ParserError) as exc:
        st.error(
            "No fue posible cargar los resultados de clusterización. "
            f"Detalle: {_display_text(exc)}"
        )
        return

    selected = clusters.loc[clusters["CODIGO_UNICO"].eq(cui)].head(1)
    if selected.empty or pd.isna(selected.iloc[0]["CLUSTER_ID"]):
        st.markdown(
            """
            <div class="notice warning">
              <strong>Perfil de clustering no disponible para este CUI.</strong>
              La inversión existe en el Dataset Maestro, pero no cuenta con información
              válida suficiente en los nueve indicadores requeridos por el modelo.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            f"El clustering fue aplicado a {len(clusters):,} inversiones que cumplieron "
            "los criterios de calidad y disponibilidad de datos."
        )
        _render_methodology_note(len(clusters))
        return

    cluster_row = selected.iloc[0]
    cluster_id = int(cluster_row["CLUSTER_ID"])
    same_cluster = clusters.loc[clusters["CLUSTER_ID"].eq(cluster_id)]
    cluster_share = len(same_cluster) / len(clusters) if len(clusters) else 0.0

    details = PROFILE_DETAILS.get(cluster_id)
    if details is None:
        details = {
            "name": _display_text(
                cluster_row.get("CLUSTER_PROFILE"),
                f"Perfil {cluster_id}",
            ),
            "description": (
                "Perfil multidimensional identificado por el modelo de clustering."
            ),
            "recommendation": (
                "Contrastar sus indicadores con las medianas del perfil y del universo."
            ),
        }

    banner_meta = (
        f"Cluster {cluster_id} · {len(same_cluster):,} inversiones · "
        f"{cluster_share:.2%} del universo clusterizado"
    )
    st.markdown(
        f"""
        <div class="cluster-banner">
          <div class="cluster-id">{_html_text(banner_meta)}</div>
          <div class="cluster-name">{_html_text(details['name'])}</div>
          <div class="cluster-copy">{_html_text(details['description'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_columns = st.columns(4)
    metric_columns[0].metric("Cluster", str(cluster_id))
    metric_columns[1].metric(
        "Ejecución financiera",
        _format_feature("PCT_EJEC_FIN_MEF", cluster_row["PCT_EJEC_FIN_MEF"]),
    )
    metric_columns[2].metric(
        "Sobrecosto",
        _format_feature("RATIO_SOBRECOSTO", cluster_row["RATIO_SOBRECOSTO"]),
    )
    metric_columns[3].metric(
        "Días paralizado",
        _format_feature("DIAS_PARALIZADO", cluster_row["DIAS_PARALIZADO"]),
    )

    st.markdown("### Posición del CUI dentro de su perfil")
    st.caption(
        "El percentil indica la posición relativa del CUI frente a las inversiones "
        "de su mismo perfil. No representa una probabilidad ni un nivel de riesgo."
    )
    percentiles = pd.DataFrame(
        [
            {
                "Indicador": FEATURE_LABELS[feature],
                "Percentil": _percentile_rank(
                    same_cluster[feature],
                    cluster_row[feature],
                ),
            }
            for feature in FEATURES
        ]
    ).dropna(subset=["Percentil"])

    if percentiles.empty:
        st.info("No hay valores suficientes para calcular percentiles en este perfil.")
    else:
        percentile_figure = px.bar(
            percentiles,
            x="Percentil",
            y="Indicador",
            orientation="h",
            text="Percentil",
            range_x=[0, 100],
            color_discrete_sequence=["#168fa3"],
        )
        percentile_figure.update_traces(
            texttemplate="%{text:.0f}",
            textposition="outside",
            cliponaxis=False,
        )
        percentile_figure.update_layout(
            height=430,
            xaxis_title="Percentil dentro del perfil",
            yaxis=dict(title="", autorange="reversed"),
            showlegend=False,
            margin=dict(l=10, r=38, t=10, b=38),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,.65)",
            font_family="Segoe UI",
        )
        st.plotly_chart(
            percentile_figure,
            width="stretch",
            config=plot_config or {},
        )

    st.markdown("### Indicadores del CUI frente a su perfil y al universo")
    profile_median = same_cluster[list(FEATURES)].median(numeric_only=True)
    universe_median = clusters[list(FEATURES)].median(numeric_only=True)
    comparison = pd.DataFrame(
        [
            {
                "Indicador": FEATURE_LABELS[feature],
                "Inversión": _format_feature(feature, cluster_row[feature]),
                "Mediana del perfil": _format_feature(
                    feature,
                    profile_median.get(feature),
                ),
                "Mediana del universo": _format_feature(
                    feature,
                    universe_median.get(feature),
                ),
            }
            for feature in FEATURES
        ]
    )
    st.dataframe(comparison, width="stretch", hide_index=True)

    st.markdown("### Distribución de perfiles")
    distribution = (
        clusters.dropna(subset=["CLUSTER_ID"])
        .groupby(["CLUSTER_ID", "CLUSTER_PROFILE"], dropna=False)
        .size()
        .reset_index(name="Inversiones")
    )
    distribution["Porcentaje"] = distribution["Inversiones"].div(len(clusters)).mul(100)
    distribution["Perfil"] = distribution.apply(
        lambda item: (
            f"Cluster {int(item['CLUSTER_ID'])} · "
            f"{_display_text(item['CLUSTER_PROFILE'])}"
        ),
        axis=1,
    )
    distribution = distribution.sort_values("Inversiones", ascending=True)

    distribution_figure = px.bar(
        distribution,
        x="Inversiones",
        y="Perfil",
        orientation="h",
        text="Porcentaje",
        hover_data={
            "CLUSTER_ID": True,
            "CLUSTER_PROFILE": True,
            "Inversiones": ":,",
            "Porcentaje": ":.2f",
            "Perfil": False,
        },
        color_discrete_sequence=["#1769a5"],
    )
    distribution_figure.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        cliponaxis=False,
    )
    distribution_figure.update_layout(
        height=390,
        xaxis_title="Número de inversiones",
        yaxis_title="",
        showlegend=False,
        margin=dict(l=10, r=58, t=10, b=38),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,.65)",
        font_family="Segoe UI",
    )
    st.plotly_chart(
        distribution_figure,
        width="stretch",
        config=plot_config or {},
    )

    st.markdown("### Interpretación y recomendación de seguimiento")
    st.info(details["description"])
    st.markdown(
        (
            '<div class="notice"><strong>Recomendación asociada al perfil:</strong><br>'
            f"{_html_text(details['recommendation'])}</div>"
        ),
        unsafe_allow_html=True,
    )
    _render_methodology_note(len(clusters))
