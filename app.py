"""Aplicativo Streamlit para priorización de inversiones públicas por riesgo."""

from __future__ import annotations

import html
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = APP_DIR / "artifacts"
MODEL_METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from cluster_view import CLUSTER_DATA_PATH, render_cluster_view  # noqa: E402


st.set_page_config(
    page_title="Riesgo de Inversiones Públicas",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


RISK_NAMES = {
    "financiero": "Riesgo Financiero",
    "economico": "Riesgo Económico",
    "operativo": "Riesgo Operativo",
    "atraso": "Riesgo de Gestión",
}

RISK_OBJECTIVES = {
    "financiero": (
        "Identificar inversiones con deficiencias en su ritmo de absorción presupuestal, "
        "estimando el riesgo de baja ejecución financiera a partir de la relación entre el "
        "porcentaje de ejecución financiera y el tiempo transcurrido del proyecto."
    ),
    "economico": (
        "Estimar, al momento de la viabilidad o aprobación de una inversión, la probabilidad "
        "de que su costo actualizado supere en al menos 20% el monto viable, con el fin de "
        "priorizar revisiones preventivas."
    ),
    "operativo": (
        "Predecir el riesgo operativo de una inversión pública, definido por la existencia de "
        "al menos una obra paralizada asociada a su Código Único de Inversión (CUI), para "
        "apoyar la toma de decisiones de seguimiento y ejecución."
    ),
    "atraso": (
        "Predecir ex ante, con información disponible antes o al inicio de la ejecución, si "
        "una obra pública se atrasará o no, para facilitar la supervisión y la alerta temprana."
    ),
}

LEVEL_COLORS = {
    "ALTO": "#dc3545",
    "MEDIO": "#f5a524",
    "BAJO": "#16865d",
    "SIN DATO": "#7b8794",
}

LEVEL_CLASSES = {
    "ALTO": "level-alto",
    "MEDIO": "level-medio",
    "BAJO": "level-bajo",
    "SIN DATO": "level-sin-dato",
}

PLOT_CONFIG = {
    "displayModeBar": False,
    "responsive": True,
}

MEF_SOURCE_URL = (
    "https://datosabiertos.mef.gob.pe/dataset/detalle-de-inversiones/"
    "resource/f9cc4ba0-931a-4b70-86c9-eacbd8c68596"
)
INFOBRAS_SOURCE_URL = "https://infobras.contraloria.gob.pe/InfobrasWeb/DataSets"


def inject_styles() -> None:
    css_path = APP_DIR / "assets" / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_manifest() -> dict:
    path = ARTIFACT_DIR / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_portfolio() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACT_DIR / "inversiones_app.parquet")


@st.cache_data(show_spinner=False)
def load_model_metadata() -> dict:
    """Carga solo la ficha de los modelos; las predicciones ya están en el Parquet."""
    return json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


@st.cache_data(show_spinner=False)
def verify_runtime_integrity(manifest: dict) -> list[str]:
    """Detecta mezclas de corridas en los archivos que realmente lee Streamlit."""
    runtime_paths = {
        "app_data": ARTIFACT_DIR / "inversiones_app.parquet",
        "model_metadata": MODEL_METADATA_PATH,
        "cluster_results": CLUSTER_DATA_PATH,
    }
    integrity = manifest.get("integrity", {})
    problems = []
    for key, path in runtime_paths.items():
        expected = integrity.get(key)
        if not expected:
            problems.append(f"{path.name}: sin firma en el manifiesto")
            continue
        if path.stat().st_size != int(expected.get("bytes", -1)):
            problems.append(f"{path.name}: tamaño inesperado")
            continue
        if sha256_file(path) != expected.get("sha256"):
            problems.append(f"{path.name}: firma SHA-256 distinta")
    return problems


def safe(value, fallback: str = "Sin registro") -> str:
    if value is None or (not isinstance(value, (list, tuple, dict)) and pd.isna(value)):
        return fallback
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "nat", "<na>"}:
        return fallback
    return html.escape(text)


def number(value, decimals: int = 0, fallback: str = "Sin dato") -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return fallback
    if not np.isfinite(numeric):
        return fallback
    return f"{numeric:,.{decimals}f}"


def money(value, compact: bool = True) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "Sin dato"
    if not np.isfinite(numeric):
        return "Sin dato"
    if compact and abs(numeric) >= 1_000_000_000:
        return f"S/ {numeric / 1_000_000_000:,.2f} mil MM"
    if compact and abs(numeric) >= 1_000_000:
        return f"S/ {numeric / 1_000_000:,.2f} MM"
    return f"S/ {numeric:,.0f}"


def money_mm(value) -> str:
    """Render a monetary value consistently in millions of soles."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "Sin dato"
    if not np.isfinite(numeric):
        return "Sin dato"
    return f"S/ {numeric / 1_000_000:,.2f} MM"


def percentage(value, scale: float = 100.0, decimals: int = 1) -> str:
    try:
        numeric = float(value) * scale
    except (TypeError, ValueError):
        return "Sin dato"
    if not np.isfinite(numeric):
        return "Sin dato"
    return f"{numeric:.{decimals}f}%"


def clipped_float(value, default: float = 0.0) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if np.isfinite(numeric) else default


def format_date(value) -> str:
    if value is None or pd.isna(value):
        return "Sin registro"
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return safe(value)
    return parsed.strftime("%d/%m/%Y")


def section_heading(kicker: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f"""
        <div class="section-kicker">{html.escape(kicker)}</div>
        <div class="section-title">{html.escape(title)}</div>
        <div class="section-subtitle">{html.escape(subtitle)}</div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, note: str = "") -> str:
    return f"""
    <div class="metric-card">
      <div class="metric-label">{html.escape(label)}</div>
      <div class="metric-value">{html.escape(value)}</div>
      <div class="metric-note">{html.escape(note)}</div>
    </div>
    """


def level_badge(level: str) -> str:
    level = level if level in LEVEL_CLASSES else "SIN DATO"
    return f'<span class="level-badge {LEVEL_CLASSES[level]}">{html.escape(level)}</span>'


def risk_card(
    index: int,
    title: str,
    probability: float,
    level: str,
    footnote: str,
) -> str:
    color = LEVEL_COLORS.get(level, LEVEL_COLORS["SIN DATO"])
    probability_text = percentage(probability)
    return f"""
    <div class="risk-card" style="--risk-color:{color}">
      <div class="risk-head">
        <div>
          <div class="risk-number">RIESGO {index:02d}</div>
          <div class="risk-title">{html.escape(title)}</div>
        </div>
        {level_badge(level)}
      </div>
      <div class="risk-prob">{html.escape(probability_text)} <small>probabilidad</small></div>
      <div class="risk-foot">{html.escape(footnote)}</div>
    </div>
    """


def gauge(
    value: float,
    title: str,
    medium: float,
    high: float,
    suffix: str = "%",
    scale: float = 100.0,
    height: int = 285,
    level_override: str | None = None,
    show_thresholds: bool = True,
) -> go.Figure:
    display_value = float(np.clip(value, 0, 1)) * scale
    max_value = scale
    medium_display = medium * scale
    high_display = high * scale
    if level_override is not None:
        bar_color = LEVEL_COLORS.get(level_override, LEVEL_COLORS["SIN DATO"])
    else:
        bar_color = (
            LEVEL_COLORS["ALTO"]
            if value >= high
            else LEVEL_COLORS["MEDIO"]
            if value >= medium
            else LEVEL_COLORS["BAJO"]
        )
    gauge_style = {
        "axis": {
            "range": [0, max_value],
            "tickwidth": 0,
            "tickcolor": "rgba(0,0,0,0)",
            "tickfont": {"size": 9, "color": "#8a99a8"},
        },
        "bar": {"color": bar_color, "thickness": 0.34},
        "bgcolor": "white",
        "borderwidth": 0,
        "steps": (
            [
                {"range": [0, medium_display], "color": "#e9f7f1"},
                {"range": [medium_display, high_display], "color": "#fff4dc"},
                {"range": [high_display, max_value], "color": "#fdebed"},
            ]
            if show_thresholds
            else [{"range": [0, max_value], "color": "#edf3f8"}]
        ),
    }
    if show_thresholds:
        gauge_style["threshold"] = {
            "line": {"color": "#26384c", "width": 2},
            "thickness": 0.72,
            "value": medium_display,
        }
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=display_value,
            number={"suffix": suffix, "font": {"size": 38, "color": "#102d4d"}},
            title={"text": title, "font": {"size": 14, "color": "#62758a"}},
            gauge=gauge_style,
        )
    )
    figure.update_layout(
        height=height,
        margin=dict(l=24, r=24, t=54, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font_family="Segoe UI",
    )
    return figure


def project_location(row: pd.Series) -> str:
    parts = [safe(row.get("DISTRITO"), ""), safe(row.get("PROVINCIA"), ""), safe(row.get("DEPARTAMENTO"), "")]
    parts = [part for part in parts if part]
    return " · ".join(parts) if parts else "Ubicación no registrada"


def data_strip(items: list[tuple[str, str]]) -> str:
    content = "".join(
        f'<div class="data-item"><div class="k">{html.escape(label)}</div>'
        f'<div class="v">{html.escape(value)}</div></div>'
        for label, value in items
    )
    return f'<div class="data-strip">{content}</div>'


def model_metric_cards(bundle: dict, keys: list[tuple[str, str]]) -> None:
    metrics_source = bundle.get("notebook_metrics", {})
    columns = st.columns(len(keys))
    for column, (key, label) in zip(columns, keys):
        value = metrics_source.get(key)
        rendered = percentage(value) if value is not None else "—"
        column.markdown(metric_card(label, rendered, "Resultado reportado en el notebook"), unsafe_allow_html=True)


def action_copy(level: str, risk_name: str) -> str:
    if level == "ALTO":
        return f"Priorizar revisión técnica de {risk_name.lower()} y contrastar la alerta con el expediente y el registro fuente."
    if level == "MEDIO":
        return f"Incorporar {risk_name.lower()} al seguimiento focalizado y verificar sus indicadores en la próxima actualización."
    return f"Mantener seguimiento estándar de {risk_name.lower()}; un nivel bajo no elimina la necesidad de supervisión."


def detail_header(number_: int, title: str, bundle: dict, objective: str | None = None) -> None:
    if objective:
        description = f"""
          <div class="objective-panel">
            <div class="objective-label"><span>◎</span> Objetivo del modelo</div>
            <p>{html.escape(objective)}</p>
            <div class="target-definition">
              <strong>Variable evaluada:</strong> {html.escape(bundle.get('target_definition', ''))}
            </div>
          </div>
        """
    else:
        description = f"<p>{html.escape(bundle.get('target_definition', ''))}</p>"
    st.markdown(
        f"""
        <div class="detail-hero">
          <div class="model">Modelo {number_:02d} · {safe(bundle.get('model_family'))}</div>
          <h2>{html.escape(title)}</h2>
          {description}
        </div>
        """,
        unsafe_allow_html=True,
    )


inject_styles()

required = [
    ARTIFACT_DIR / "manifest.json",
    ARTIFACT_DIR / "inversiones_app.parquet",
    MODEL_METADATA_PATH,
    CLUSTER_DATA_PATH,
]
missing = [path.name for path in required if not path.exists()]
if missing:
    st.error(
        "Faltan artefactos de producción: "
        + ", ".join(missing)
        + ". Restaure los archivos de despliegue documentados en el README."
    )
    st.stop()

manifest = load_manifest()
integrity_problems = verify_runtime_integrity(manifest)
if integrity_problems:
    st.error(
        "Los archivos de despliegue no pertenecen a la misma corrida: "
        + "; ".join(integrity_problems)
        + ". Regenere o restaure el conjunto completo de artefactos."
    )
    st.stop()
portfolio = load_portfolio()
models = load_model_metadata()

st.markdown(
    f"""
    <div class="app-topline">
      <div class="brand-lockup"><span class="brand-mark">◈</span> Inteligencia para la inversión pública</div>
      <div class="status-pill"><span class="status-dot"></span> Resultados listos · {manifest['dataset']['rows']:,} CUI</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_summary, tab_financial, tab_economic, tab_operational, tab_delay, tab_cluster, tab_info = st.tabs(
    [
        "01 · Resumen ejecutivo",
        "02 · Riesgo Financiero",
        "03 · Riesgo Económico",
        "04 · Riesgo Operativo",
        "05 · Riesgo de Gestión",
        "06 · Clusterización",
        "07 · Información",
    ]
)

default_cui = int(manifest["portfolio"]["default_cui"])
if "selected_cui" not in st.session_state:
    st.session_state.selected_cui = default_cui
if "cui_query" not in st.session_state:
    st.session_state.cui_query = str(st.session_state.selected_cui)

with tab_summary:
    st.markdown(
        """
        <section class="hero">
          <div class="hero-content">
            <div class="eyebrow">◈ Sistema inteligente de priorización</div>
            <h1>RIESGO DE<br>INVERSIONES PÚBLICAS</h1>
            <p>Consulta integrada de cuatro dimensiones de riesgo y una segmentación descriptiva por clúster para orientar el seguimiento de la cartera pública del Perú.</p>
            <div class="hero-meta">
              <span class="hero-chip">4 modelos supervisados</span>
              <span class="hero-chip">5 perfiles de inversión</span>
              <span class="hero-chip">Fuentes MEF + INFOBRAS</span>
              <span class="hero-chip">Corte de proceso 2026</span>
            </div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="search-label">Buscar inversión por CUI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="search-help">Ingrese el Código Único de Inversión. La consulta utiliza resultados precalculados por los modelos para responder con rapidez.</div>',
        unsafe_allow_html=True,
    )
    with st.form("cui_search", clear_on_submit=False):
        search_col, button_col = st.columns([5, 1])
        with search_col:
            query = st.text_input(
                "Código Único de Inversión",
                key="cui_query",
                placeholder="Ejemplo: 2233850",
                label_visibility="collapsed",
            )
        with button_col:
            submitted = st.form_submit_button("Consultar CUI", width="stretch")

    search_error = ""
    if submitted:
        normalised_query = "".join(character for character in query if character.isdigit())
        if not normalised_query:
            search_error = "Ingrese un CUI numérico válido."
        else:
            candidate = int(normalised_query)
            if candidate in set(portfolio["CODIGO_UNICO"].astype(int)):
                st.session_state.selected_cui = candidate
            else:
                search_error = f"El CUI {candidate} no se encuentra en la cartera de {len(portfolio):,} inversiones."
    if search_error:
        st.warning(search_error)

    selected_cui = int(st.session_state.selected_cui)
    row_frame = portfolio.loc[portfolio["CODIGO_UNICO"].astype(int).eq(selected_cui)].head(1)
    if row_frame.empty:
        selected_cui = default_cui
        st.session_state.selected_cui = default_cui
        row_frame = portfolio.loc[portfolio["CODIGO_UNICO"].astype(int).eq(default_cui)].head(1)
    row = row_frame.iloc[0]

    probability_columns = {
        "financiero": "PROB_RIESGO_FINANCIERO",
        "economico": "PROB_RIESGO_ECONOMICO",
        "operativo": "PROB_RIESGO_OPERATIVO",
        "atraso": "PROB_RIESGO_ATRASO",
    }
    live_probability = {
        key: clipped_float(row.get(column), np.nan)
        for key, column in probability_columns.items()
    }

    levels = {
        "financiero": safe(row.get("NIVEL_RIESGO_FINANCIERO"), "SIN DATO"),
        "economico": safe(row.get("NIVEL_RIESGO_ECONOMICO"), "SIN DATO"),
        "operativo": safe(row.get("NIVEL_RIESGO_OPERATIVO"), "SIN DATO"),
        "atraso": safe(row.get("NIVEL_RIESGO_ATRASO"), "SIN DATO"),
    }
    global_level = safe(row.get("NIVEL_RIESGO_GLOBAL"), "SIN DATO")
    global_index = clipped_float(row.get("INDICE_RIESGO_GLOBAL"))

    project_col, context_col = st.columns([1.75, 1], gap="large")
    with project_col:
        st.markdown(
            f"""
            <div class="project-card">
              <div class="cui">CUI {selected_cui}</div>
              <h2>{safe(row.get('NOMBRE_INVERSION'))}</h2>
              <p><strong>{safe(row.get('ENTIDAD'))}</strong><br>{project_location(row)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with context_col:
        st.markdown(
            f"""
            <div class="global-banner">
              <div class="label">Nivel global de priorización</div>
              <div class="level">{html.escape(global_level)}</div>
              <div class="copy">Índice compuesto {global_index:.1f}/100 · {int(clipped_float(row.get('NUM_ALERTAS_RIESGO')))} alertas activas entre cuatro riesgos evaluados.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    section_heading(
        "Ficha de inversión",
        "Principales datos",
        "Lectura rápida de alcance, situación y ejecución del proyecto seleccionado.",
    )
    metric_columns = st.columns(5)
    metric_values = [
        ("Monto viable", money_mm(row.get("MONTO_VIABLE")), safe(row.get("TIPO_INVERSION"))),
        ("Costo actualizado", money_mm(row.get("COSTO_ACTUALIZADO")), f"Variación {percentage(row.get('VARIACION_COSTO'))}"),
        ("Devengado acumulado", money_mm(row.get("DEVEN_ACUMUL_ANIO_ANT")), "Hasta el año anterior"),
        ("Ejecución financiera", percentage(row.get("PCT_EJECUCION_FINANCIERA")), "Devengado / costo actualizado"),
        ("Avance físico", percentage(row.get("Avance Físico Real Acumulado (%)", np.nan), scale=1), safe(row.get("Estado de ejecución"))),
    ]
    for column, values in zip(metric_columns, metric_values):
        column.markdown(metric_card(*values), unsafe_allow_html=True)

    section_heading(
        "Mapa de alertas",
        "Cuatro riesgos, una sola lectura ejecutiva",
        "Las probabilidades corresponden a fenómenos distintos; por ello cada alerta utiliza su propio umbral metodológico.",
    )
    risk_columns = st.columns(4)
    risk_footnotes = {
        "financiero": f"Umbral operativo {models['financiero']['threshold']:.3f}",
        "economico": f"Percentil {percentage(row.get('PERCENTIL_RIESGO_ECONOMICO'))} · corte exploratorio top 20%",
        "operativo": f"Umbral operativo {models['operativo']['threshold']:.3f}",
        "atraso": f"Umbral calibrado {models['atraso']['threshold']:.3f}",
    }
    for index, (column, key) in enumerate(zip(risk_columns, RISK_NAMES), start=1):
        column.markdown(
            risk_card(index, RISK_NAMES[key], live_probability[key], levels[key], risk_footnotes[key]),
            unsafe_allow_html=True,
        )

    section_heading(
        "Síntesis",
        "Resumen ejecutivo de riesgos",
        "Conclusión automática, explicable y trazable a las cuatro evaluaciones individuales.",
    )
    active_risks = [RISK_NAMES[key] for key, level in levels.items() if level in {"MEDIO", "ALTO"}]
    high_risks = [RISK_NAMES[key] for key, level in levels.items() if level == "ALTO"]
    if high_risks:
        conclusion = (
            f"La inversión presenta prioridad global <strong>ALTA</strong>. Destaca "
            f"{', '.join(html.escape(name) for name in high_risks)} en nivel alto. "
            "Se recomienda contrastar inmediatamente las alertas con el expediente técnico y los registros fuente."
        )
    elif active_risks:
        conclusion = (
            f"La inversión presenta prioridad global <strong>{html.escape(global_level)}</strong>, "
            f"con señal activa en {', '.join(html.escape(name) for name in active_risks)}. "
            "Corresponde un seguimiento focalizado antes de adoptar decisiones operativas."
        )
    else:
        conclusion = (
            "La inversión no supera los umbrales operativos de los cuatro modelos y presenta prioridad "
            "global <strong>BAJA</strong>. Este resultado no equivale a ausencia de riesgo ni sustituye la supervisión regular."
        )
    st.markdown(f'<div class="executive-summary">{conclusion}</div>', unsafe_allow_html=True)

    global_chart_col, cluster_preview_col = st.columns([1, 1.35], gap="large")
    with global_chart_col:
        global_figure = gauge(
            global_index / 100,
            "Índice global normalizado",
            0.40,
            0.65,
            height=300,
            level_override=global_level,
            show_thresholds=False,
        )
        st.plotly_chart(global_figure, width="stretch", config=PLOT_CONFIG)
    with cluster_preview_col:
        cluster_id = row.get("CLUSTER_ID")
        if pd.notna(cluster_id):
            st.markdown(
                f"""
                <div class="cluster-banner">
                  <div class="cluster-id">Perfil descriptivo · Cluster {int(cluster_id)}</div>
                  <div class="cluster-name">{safe(row.get('CLUSTER_PROFILE'))}</div>
                  <div class="cluster-copy">La clusterización complementa los riesgos con una tipología multidimensional. El número de cluster no expresa una jerarquía de riesgo.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="notice warning"><strong>Cluster no disponible.</strong> La inversión no cuenta con todos los indicadores físico-financieros exigidos por la segmentación.</div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="index-method">
          <div class="index-method-title">¿Cómo se calcula el índice global normalizado?</div>
          <p>Cada riesgo se lleva primero a una severidad comparable de 0 a 100 mediante tramos lineales:
          una salida de 0 equivale a 0 puntos, el umbral medio a 50, el umbral alto a 75 y una salida de 1 a 100.
          Financiero, Operativo y Gestión usan sus probabilidades y umbrales propios; Económico usa el percentil
          de la cartera, con cortes de 0.80 y 0.90 (exploratorios). El índice es el promedio simple, con igual peso,
          de las cuatro severidades. El top 20% económico no es un umbral operativo aprobado en el notebook.</p>
          <p><strong>No es una quinta probabilidad.</strong> El nivel global se asigna por una regla aparte:
          ALTO si existe un riesgo alto o al menos dos alertas; MEDIO si hay una alerta; BAJO si no hay alertas.
          La clusterización no interviene. En el tacómetro, la posición representa el índice y el color de la barra,
          el nivel global obtenido con esta regla.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        data_strip(
            [
                ("Severidad financiera", f"{clipped_float(row.get('SEVERIDAD_FINANCIERO')):.1f}/100"),
                ("Severidad económica", f"{clipped_float(row.get('SEVERIDAD_ECONOMICO')):.1f}/100"),
                ("Severidad operativa", f"{clipped_float(row.get('SEVERIDAD_OPERATIVO')):.1f}/100"),
                ("Severidad de gestión", f"{clipped_float(row.get('SEVERIDAD_ATRASO')):.1f}/100"),
            ]
        ),
        unsafe_allow_html=True,
    )
with tab_financial:
    detail_header(1, RISK_NAMES["financiero"], models["financiero"], RISK_OBJECTIVES["financiero"])
    section_heading(
        "Resultado del CUI",
        "Ritmo financiero frente al plazo",
        action_copy(levels["financiero"], "la baja ejecución financiera"),
    )
    chart_col, result_col = st.columns([1, 1.15], gap="large")
    with chart_col:
        st.plotly_chart(
            gauge(
                live_probability["financiero"],
                "Probabilidad de baja ejecución",
                models["financiero"]["level_thresholds"]["medium"],
                models["financiero"]["level_thresholds"]["high"],
            ),
            width="stretch",
            config=PLOT_CONFIG,
        )
    with result_col:
        st.markdown(
            f"""
            <div class="detail-hero">
              <div class="model">Diagnóstico para CUI {selected_cui}</div>
              <h2>{level_badge(levels['financiero'])} &nbsp; {percentage(live_probability['financiero'])}</h2>
              <p>{html.escape(action_copy(levels['financiero'], 'la baja ejecución financiera'))}</p>
              {data_strip([
                  ('Tiempo transcurrido', percentage(row.get('PCT_TIEMPO_TRANSCURRIDO'))),
                  ('Ejecución financiera', percentage(row.get('PCT_EJECUCION_FINANCIERA'))),
                  ('Umbral tiempo', '50%'),
                  ('Umbral ejecución', '15%'),
              ])}
            </div>
            """,
            unsafe_allow_html=True,
        )

    progress_values = {
        "Tiempo transcurrido": 100 * clipped_float(row.get("PCT_TIEMPO_TRANSCURRIDO")),
        "Ejecución financiera": 100 * clipped_float(row.get("PCT_EJECUCION_FINANCIERA")),
        "Avance físico": clipped_float(row.get("AVANCE_FISICO")),
    }
    progress_figure = go.Figure(
        go.Bar(
            x=list(progress_values.values()),
            y=list(progress_values.keys()),
            orientation="h",
            marker_color=["#1256a0", "#16a4b5", "#f5a524"],
            text=[f"{value:.1f}%" for value in progress_values.values()],
            textposition="outside",
        )
    )
    progress_figure.update_layout(
        title="Progreso comparado",
        xaxis=dict(title="Porcentaje", range=[0, max(105, max(progress_values.values()) * 1.18)]),
        yaxis=dict(autorange="reversed"),
        height=320,
        margin=dict(l=20, r=40, t=55, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,.65)",
        font_family="Segoe UI",
    )
    st.plotly_chart(progress_figure, width="stretch", config=PLOT_CONFIG)

    section_heading("Desempeño", "Evidencia del modelo", "Métricas documentadas para la estrategia operativa seleccionada en el notebook.")
    model_metric_cards(
        models["financiero"],
        [("roc_auc", "ROC-AUC"), ("brier", "Brier"), ("precision_operativa", "Precisión"), ("recall_operativo", "Recall"), ("f1_operativo", "F1")],
    )
    st.markdown(
        '<div class="notice warning"><strong>Lectura responsable.</strong> El target usa una fecha de corte fija (01/01/2024) y el modelo incorpora datos de ejecución del mismo corte. Debe interpretarse como diagnóstico histórico, no como pronóstico causal.</div>',
        unsafe_allow_html=True,
    )


with tab_economic:
    detail_header(2, RISK_NAMES["economico"], models["economico"], RISK_OBJECTIVES["economico"])
    section_heading(
        "Resultado del CUI",
        "Posición relativa en la cartera",
        "La regla exploratoria identifica el 20% de inversiones con mayor puntaje y recalcula el corte en cada cartera.",
    )
    economic_percentile = clipped_float(row.get("PERCENTIL_RIESGO_ECONOMICO"))
    chart_col, result_col = st.columns([1, 1.15], gap="large")
    with chart_col:
        st.plotly_chart(
            gauge(economic_percentile, "Percentil de riesgo económico", 0.80, 0.90),
            width="stretch",
            config=PLOT_CONFIG,
        )
    with result_col:
        variation = clipped_float(row.get("VARIACION_COSTO"), np.nan)
        st.markdown(
            f"""
            <div class="detail-hero">
              <div class="model">Probabilidad estimada · {percentage(live_probability['economico'])}</div>
              <h2>{level_badge(levels['economico'])} &nbsp; Percentil {percentage(economic_percentile)}</h2>
              <p>{html.escape(action_copy(levels['economico'], 'el sobrecosto del proyecto'))}</p>
              {data_strip([
                  ('Monto viable', money(row.get('MONTO_VIABLE'))),
                  ('Costo actualizado', money(row.get('COSTO_ACTUALIZADO'))),
                  ('Variación observada', percentage(variation)),
                  ('Proxy de alto costo', '≥ 20%'),
              ])}
            </div>
            """,
            unsafe_allow_html=True,
        )

    viable = clipped_float(row.get("MONTO_VIABLE"), 0) / 1_000_000
    updated = clipped_float(row.get("COSTO_ACTUALIZADO"), 0) / 1_000_000
    amount_figure = go.Figure(
        go.Bar(
            x=["Monto viable", "Costo actualizado"],
            y=[viable, updated],
            marker_color=["#1d6fb8", "#f2693a"],
            text=[f"S/ {viable:,.1f} MM", f"S/ {updated:,.1f} MM"],
            textposition="outside",
        )
    )
    amount_figure.update_layout(
        title="Evolución del costo registrado",
        yaxis_title="Millones de soles",
        height=350,
        margin=dict(l=25, r=25, t=55, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,.65)",
        font_family="Segoe UI",
    )
    st.plotly_chart(amount_figure, width="stretch", config=PLOT_CONFIG)
    section_heading("Desempeño", "Validación temporal", "Resultados prospectivos reportados sobre el 20% de cohortes más recientes.")
    model_metric_cards(
        models["economico"],
        [("average_precision_test", "Average precision"), ("roc_auc_test", "ROC-AUC"), ("brier_test", "Brier"), ("precision_top20", "Precisión top 20%"), ("recall_top20", "Recall top 20%")],
    )
    st.markdown(
        '<div class="notice warning"><strong>Resultado exploratorio.</strong> El top 20% es una regla ilustrativa del notebook, no un umbral operativo aprobado. Su aporte al índice global es un criterio analítico del aplicativo. El modelo estima la probabilidad de que el costo actualizado supere en 20% al monto viable; no estima el costo final, el monto futuro del sobrecosto ni sus causas.</div>',
        unsafe_allow_html=True,
    )


with tab_operational:
    operational_probability = clipped_float(live_probability["operativo"], np.nan)
    operational_threshold = float(models["operativo"]["level_thresholds"]["medium"])
    observed_paralysis = str(row.get("Existe Paralización", "")).strip().casefold() in {
        "1",
        "si",
        "sí",
        "true",
        "yes",
    }
    observed_paralysis = observed_paralysis or clipped_float(
        row.get("Número de dias paralizado")
    ) > 0
    operational_has_signal = (
        np.isfinite(operational_probability)
        and operational_probability >= operational_threshold
    ) or observed_paralysis
    if operational_has_signal:
        operational_heading = "Señales de complejidad operativa"
        operational_summary = action_copy(
            levels["operativo"], "la paralización de obras"
        )
    else:
        operational_heading = "Sin señales relevantes de riesgo operativo"
        operational_summary = (
            f"La probabilidad estimada ({percentage(operational_probability)}) está por debajo "
            f"del umbral de alerta ({percentage(operational_threshold)}) y no se registra "
            "paralización; corresponde mantener el seguimiento estándar."
        )

    detail_header(3, RISK_NAMES["operativo"], models["operativo"], RISK_OBJECTIVES["operativo"])
    section_heading(
        "Resultado del CUI",
        operational_heading,
        operational_summary,
    )
    chart_col, result_col = st.columns([1, 1.15], gap="large")
    with chart_col:
        st.plotly_chart(
            gauge(
                operational_probability,
                "Probabilidad de paralización",
                models["operativo"]["level_thresholds"]["medium"],
                models["operativo"]["level_thresholds"]["high"],
            ),
            width="stretch",
            config=PLOT_CONFIG,
        )
    with result_col:
        st.markdown(
            f"""
            <div class="detail-hero">
              <div class="model">Diagnóstico para CUI {selected_cui}</div>
              <h2>{level_badge(levels['operativo'])} &nbsp; {percentage(operational_probability)}</h2>
              <p>{html.escape(operational_summary)}</p>
              {data_strip([
                  ('Paralización observada', safe(row.get('Existe Paralización'))),
                  ('Días paralizado', number(row.get('Número de dias paralizado'))),
                  ('Estado de ejecución', safe(row.get('Estado de ejecución'))),
                  ('Causal registrada', safe(row.get('Causal de paralización'))),
              ])}
            </div>
            """,
            unsafe_allow_html=True,
        )

    incident_map = {
        "Días paralizado": clipped_float(row.get("Número de dias paralizado")),
        "Controversias": clipped_float(row.get("N° de controversias")),
        "Modificaciones": clipped_float(row.get("N° de modificaciones")),
        "Adicionales": clipped_float(row.get("N° de adicionales de obra")),
        "Deductivos": clipped_float(row.get("N° de deductivos de obra")),
        "Informes control": clipped_float(row.get("N° Informes de control")),
    }
    incident_figure = go.Figure(
        go.Bar(
            x=list(incident_map.keys()),
            y=list(incident_map.values()),
            marker_color=["#d9485a", "#f2693a", "#f5a524", "#168fa3", "#246ab0", "#5b5eb8"],
            text=[number(value) for value in incident_map.values()],
            textposition="outside",
        )
    )
    incident_figure.update_layout(
        title="Indicadores operativos registrados",
        yaxis_title="Cantidad / días",
        height=350,
        margin=dict(l=25, r=25, t=55, b=55),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,.65)",
        font_family="Segoe UI",
    )
    st.plotly_chart(incident_figure, width="stretch", config=PLOT_CONFIG)
    section_heading("Desempeño", "Modelo calibrado", "Métricas reportadas para la priorización basada en beneficio relativo.")
    model_metric_cards(
        models["operativo"],
        [("roc_auc", "ROC-AUC"), ("brier", "Brier"), ("precision_operativa", "Precisión"), ("recall_operativo", "Recall"), ("f1_operativo", "F1")],
    )
    st.markdown(
        '<div class="notice warning"><strong>Uso diagnóstico.</strong> El modelo incluye estado, avance, costo y plazos actuales; estas variables pueden ser consecuencias de una paralización. La matriz de beneficio usa puntos relativos, no soles.</div>',
        unsafe_allow_html=True,
    )


with tab_delay:
    detail_header(4, RISK_NAMES["atraso"], models["atraso"], RISK_OBJECTIVES["atraso"])
    section_heading(
        "Resultado del CUI",
        "Avance real frente al programado",
        action_copy(levels["atraso"], "el atraso físico"),
    )
    chart_col, result_col = st.columns([1, 1.15], gap="large")
    with chart_col:
        st.plotly_chart(
            gauge(
                live_probability["atraso"],
                "Probabilidad calibrada de atraso",
                models["atraso"]["level_thresholds"]["medium"],
                models["atraso"]["level_thresholds"]["high"],
            ),
            width="stretch",
            config=PLOT_CONFIG,
        )
    with result_col:
        actual_progress = clipped_float(row.get("Avance Físico Real Acumulado (%)"), np.nan)
        planned_progress = clipped_float(row.get("Avance Físico Programado Acumulado (%)"), np.nan)
        gap_progress = actual_progress - planned_progress if np.isfinite(actual_progress) and np.isfinite(planned_progress) else np.nan
        st.markdown(
            f"""
            <div class="detail-hero">
              <div class="model">Probabilidad calibrada · Platt scaling</div>
              <h2>{level_badge(levels['atraso'])} &nbsp; {percentage(live_probability['atraso'])}</h2>
              <p>{html.escape(action_copy(levels['atraso'], 'el atraso físico'))}</p>
              {data_strip([
                  ('Avance real', percentage(actual_progress, scale=1)),
                  ('Avance programado', percentage(planned_progress, scale=1)),
                  ('Brecha real − programado', percentage(gap_progress, scale=1)),
                  ('Inicio de obra', format_date(row.get('Fecha de inicio de obra'))),
              ])}
            </div>
            """,
            unsafe_allow_html=True,
        )

    progress_delay_figure = go.Figure(
        go.Bar(
            x=["Avance real", "Avance programado"],
            y=[max(actual_progress, 0) if np.isfinite(actual_progress) else 0, max(planned_progress, 0) if np.isfinite(planned_progress) else 0],
            marker_color=["#1596aa", "#f2693a"],
            text=[percentage(actual_progress, scale=1), percentage(planned_progress, scale=1)],
            textposition="outside",
        )
    )
    progress_delay_figure.update_layout(
        title="Cumplimiento del programa físico",
        yaxis=dict(title="Porcentaje", range=[0, 110]),
        height=340,
        margin=dict(l=25, r=25, t=55, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,.65)",
        font_family="Segoe UI",
    )
    st.plotly_chart(progress_delay_figure, width="stretch", config=PLOT_CONFIG)
    st.markdown(
        data_strip(
            [
                ("Aprobación de expediente", format_date(row.get("Fecha de aprobación del expediente"))),
                ("Entrega de terreno", format_date(row.get("Fecha de entrega del terreno"))),
                ("Plazo original", f"{number(row.get('Plazo de ejecución (en dias)'))} días"),
                ("Nuevo plazo", f"{number(row.get('Nuevo Plazo de ejecución (en dias)'))} días"),
                ("Modalidad", safe(row.get("Modalidad de ejecución de la obra"))),
            ]
        ),
        unsafe_allow_html=True,
    )
    section_heading("Desempeño", "Holdout temporal calibrado", "Evaluación sobre obras iniciadas después del corte temporal del entrenamiento.")
    model_metric_cards(
        models["atraso"],
        [("average_precision", "PR-AUC"), ("roc_auc", "ROC-AUC"), ("brier", "Brier"), ("precision_operativa", "Precisión"), ("recall_operativo", "Recall")],
    )
    st.markdown(
        '<div class="notice"><strong>Factores generales.</strong> Ubicación, costos, año de inicio, informes de control, tipo de obra, plazo y antigüedad del expediente aportaron señal en el análisis. La alerta no atribuye responsabilidad ni sustituye una revisión técnica.</div>',
        unsafe_allow_html=True,
    )


with tab_cluster:
    detail_header(5, "Clusterización de perfiles de inversión", models["cluster"])
    section_heading(
        "Tipología multidimensional",
        "¿A qué perfil pertenece esta inversión?",
        "El agrupamiento compara comportamiento financiero, físico, operativo y de control sin utilizar una variable objetivo, umbral ni probabilidad.",
    )
    render_cluster_view(selected_cui, row, PLOT_CONFIG)


with tab_info:
    section_heading(
        "Transparencia",
        "Información del sistema",
        "Fuentes, metodología, autoría, trazabilidad técnica y límites de uso del aplicativo.",
    )
    source_col_1, source_col_2 = st.columns(2, gap="large")
    with source_col_1:
        st.markdown(
            f"""
            <div class="detail-hero">
              <div class="model">Fuente 01 · MEF</div>
              <div class="source-title-row">
                <h2>Detalle de inversiones</h2>
                <a class="source-link" href="{MEF_SOURCE_URL}" target="_blank" rel="noopener noreferrer" title="Abrir fuente oficial del MEF" aria-label="Abrir fuente oficial Detalle de inversiones">↗</a>
              </div>
              <p>Información administrativa, funcional, territorial, financiera y de seguimiento del banco de inversiones públicas.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with source_col_2:
        st.markdown(
            f"""
            <div class="detail-hero">
              <div class="model">Fuente 02 · CGR</div>
              <div class="source-title-row">
                <h2>INFOBRAS</h2>
                <a class="source-link" href="{INFOBRAS_SOURCE_URL}" target="_blank" rel="noopener noreferrer" title="Abrir datos abiertos de INFOBRAS" aria-label="Abrir fuente oficial INFOBRAS">↗</a>
              </div>
              <p>Información de ejecución de obras, avances físicos, plazos, paralizaciones, contratos e incidencias de control.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown(
        data_strip(
            [
                ("Registros", f"{manifest['dataset']['rows']:,}"),
                ("Variables fuente", f"{manifest['dataset']['columns']}"),
                ("CUI únicos", f"{manifest['dataset']['cui_unique']:,}"),
                ("Año de proceso", str(manifest["dataset"]["year_process"])),
                ("Dataset", manifest["dataset"]["file"]),
            ]
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="notice warning"><strong>Metadatos pendientes de validación.</strong> El aplicativo enlaza los portales oficiales de consulta; el notebook no consigna fecha exacta de extracción, licencia ni contacto responsable de la actualización.</div>',
        unsafe_allow_html=True,
    )

    section_heading(
        "Metodología",
        "Arquitectura analítica",
        "La interfaz lee resultados precalculados y metadatos livianos; los cinco modelos reproducibles permanecen disponibles sin cargarse en memoria.",
    )
    methodology_rows = []
    for key in ["financiero", "economico", "operativo", "atraso", "cluster"]:
        bundle = models[key]
        methodology_rows.append(
            {
                "Componente": RISK_NAMES.get(key, bundle["name"]),
                "Modelo": bundle["model_family"],
                "Regla": bundle.get("policy", f"Umbral {bundle.get('threshold', 'No aplica')}") if key != "cluster" else "5 perfiles nominales",
                "Alcance": bundle.get("scope_note", ""),
            }
        )
    st.dataframe(pd.DataFrame(methodology_rows), width="stretch", hide_index=True)

    st.markdown(
        f"""
        <div class="executive-summary">
          <strong>Nivel global: criterio propio del aplicativo.</strong> {html.escape(manifest['portfolio']['global_method'])}
          Las cuatro salidas no se presentan como una quinta probabilidad validada. El componente económico usa
          percentiles exploratorios y la clusterización queda expresamente excluida.
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_heading("Equipo", "Elaboración", "Autores declarados en el notebook consolidado.")
    authors = [
        ("OR", "Oksana Ricra Tambra"),
        ("SS", "Shampier Sierra Ventura"),
        ("SL", "Sebastián Lazo Olivera"),
        ("LJ", "Leonardo Jave Andrade"),
        ("EM", "Edwin Mendoza Cartolin"),
    ]
    author_columns = st.columns(5)
    for column, (initials, author) in zip(author_columns, authors):
        column.markdown(
            f'<div class="author-card"><span class="author-initials">{initials}</span><div class="author-name">{html.escape(author)}</div></div>',
            unsafe_allow_html=True,
        )

    section_heading("Uso responsable", "Limitaciones y salvaguardas", "Condiciones que deben acompañar cualquier interpretación o decisión.")
    limitation_columns = st.columns(3)
    limitations = [
        ("◌", "Apoyo, no decisión", "Las alertas priorizan revisión humana; no califican oficialmente una inversión ni atribuyen responsabilidad."),
        ("⌁", "Calidad del dato", "Existen faltantes, fechas anómalas y montos INFOBRAS concatenados; la ausencia de registro puede afectar el resultado."),
        ("↻", "Monitoreo", "Prevalencia, calibración, cobertura y corte top 20% deben recalcularse cuando cambie la cartera o la fuente."),
    ]
    for column, (icon, title, copy) in zip(limitation_columns, limitations):
        column.markdown(
            f'<div class="insight-card"><div class="insight-icon">{icon}</div><div class="insight-title">{html.escape(title)}</div><div class="insight-copy">{html.escape(copy)}</div></div>',
            unsafe_allow_html=True,
        )

    with st.expander("Trazabilidad técnica de artefactos"):
        trace_rows = [
            {"Artefacto": key, "Archivo": filename}
            for key, filename in manifest["artifacts"].items()
        ]
        st.dataframe(pd.DataFrame(trace_rows), width="stretch", hide_index=True)
        st.code(
            json.dumps(
                {
                    "generado": manifest["generated_at"],
                    "sha256_dataset": manifest["dataset"]["sha256"],
                    "versiones": manifest["versions"],
                    "segundos_entrenamiento_unico": manifest["elapsed_training_seconds"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            language="json",
        )

    st.markdown(
        '<div class="footer-note">Sistema inteligente para la priorización de inversiones públicas según su nivel de riesgo en el Perú · Uso académico y de apoyo analítico</div>',
        unsafe_allow_html=True,
    )
