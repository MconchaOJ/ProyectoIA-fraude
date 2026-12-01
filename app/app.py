"""
Sistema de Monitoreo y Detección de Fraude Bancario
Proyecto Semestral - Inteligencia Artificial 2026-2 (UBB)
Equipo: Daniel Canto · Diego Figueroa · Maximiliano Concha
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Ruta raíz para importar módulos de src/
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from src.config import COLUMNA_OBJETIVO, DIR_DATOS, DIR_DOCS, DIR_MODELOS  # noqa: E402
from src.evaluacion import evaluar, graficar_curva_pr, graficar_matriz_confusion  # noqa: E402

MODELOS = {
    "⭐ Random Forest (Balanceado)": "random_forest.joblib",
    "Híbrido (RF + Isol. Forest)": "hibrido_rf_if.joblib",
    "Reg. Logística (Baseline)": "logistica_sin_balanceo.joblib",
    "Reg. Logística (class_weight)": "logistica_balanceada.joblib",
    "Reg. Logística (SMOTE)": "logistica_smote.joblib",
    "Isolation Forest (Anomalías)": "isolation_forest.joblib",
    "Naive Bayes Gaussiano": "naive_bayes.joblib",
}
RUTA_EJEMPLO = DIR_DATOS / "ejemplo_transacciones.csv"

# ------------------------------------------------------------------ Funciones con caché
@st.cache_resource
def cargar_modelo(nombre_archivo: str):
    """Carga modelo y metadatos una sola vez en memoria."""
    return joblib.load(DIR_MODELOS / nombre_archivo)


@st.cache_data
def calcular_puntajes(nombre_archivo: str, X: pd.DataFrame):
    """Calcula las probabilidades de fraude y las almacena en caché."""
    modelo = cargar_modelo(nombre_archivo)["modelo"]
    return modelo.predict_proba(X)[:, 1]


def validar_columnas(df: pd.DataFrame, columnas_esperadas: list):
    """Verifica que el lote cumpla con el esquema requerido."""
    problemas = []
    faltantes = [c for c in columnas_esperadas if c not in df.columns]
    if faltantes:
        problemas.append(f"Faltan {len(faltantes)} columnas requeridas: {', '.join(faltantes[:5])}{'...' if len(faltantes) > 5 else ''}")
        return problemas
    no_numericas = [c for c in columnas_esperadas if not pd.api.types.is_numeric_dtype(df[c])]
    if no_numericas:
        problemas.append(f"Columnas con formato no numérico: {', '.join(no_numericas[:4])}")
    con_nulos = [c for c in columnas_esperadas if df[c].isna().any()]
    if con_nulos:
        problemas.append(f"Columnas con registros vacíos: {', '.join(con_nulos[:4])}")
    if COLUMNA_OBJETIVO in df.columns and not df[COLUMNA_OBJETIVO].isin([0, 1]).all():
        problemas.append(f"La columna {COLUMNA_OBJETIVO} debe contener exclusivamente 0 (legítima) o 1 (fraude).")
    return problemas


# ------------------------------------------------------------------ Configuración de la interfaz
st.set_page_config(
    page_title="Detección de fraude",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilo minimalista (mantiene aviso superior y tamaño de métricas)
st.markdown("""
<style>
    .alerta-box {
        background-color: rgba(245, 158, 11, 0.12);
        border-left: 4px solid #f59e0b;
        border-radius: 6px;
        padding: 10px 14px;
        font-size: 0.9rem;
        margin-bottom: 15px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.6rem !important;
    }
</style>
""", unsafe_allow_html=True)

# Barra lateral
with st.sidebar:
    st.markdown("### 🏦 Panel de Control")
    seccion = st.radio(
        "Navegación",
        ["Monitoreo de transacciones", "Desempeño del modelo", "Ficha técnica y ética"]
    )
    st.markdown("---")
    
    disponibles = {n: f for n, f in MODELOS.items() if (DIR_MODELOS / f).exists()}
    if not disponibles:
        st.error("⚠️ No se encontraron modelos entrenados. Ejecuta: `python -m src.entrenar_modelos`")
        st.stop()
    
    nombre_modelo = st.selectbox("Modelo", list(disponibles.keys()))
    archivo_modelo = disponibles[nombre_modelo]
    paquete_modelo = cargar_modelo(archivo_modelo)
    metadatos = paquete_modelo["metadatos"]
    validacion = paquete_modelo.get("validacion")
    
    nombre_completo = metadatos.get("nombre", nombre_modelo)
    desc_modelo = metadatos.get("descripcion", "")
    metricas_val = metadatos.get("metricas_val", {})
    auprc_val = metricas_val.get("AUPRC")
    f1_val = metricas_val.get("F1")
    resumen_val = ""
    if auprc_val is not None:
        resumen_val = f" | AUPRC Val: **{auprc_val:.4f}**"
        if f1_val is not None:
            resumen_val += f" · F1: **{f1_val:.4f}**"
    if desc_modelo:
        st.caption(f"**{nombre_completo}** — {desc_modelo}")
    st.caption(f"**Versión:** {metadatos.get('fecha_entrenamiento', 'Avance 1')[:10]}{resumen_val}")


# ------------------------------------------------------------------ Sección 1: Monitoreo (Dashboard 2 columnas)
def seccion_analizar():
    st.markdown("## 💳 Detección de fraude en transacciones bancarias")
    
    # Barra de alerta ética compacta
    st.markdown(
        '<div class="alerta-box">⚠️ <b>Entorno Académico:</b> Las clasificaciones emitidas representan estimaciones estadísticas con fines de evaluación docente.</div>',
        unsafe_allow_html=True
    )

    # 1. Selector de fuente de datos (a la izquierda, check debajo de subir CSV)
    c_carga, _ = st.columns([1, 1])
    with c_carga:
        archivo = st.file_uploader(
            "Subir archivo CSV con transacciones",
            type=["csv"],
            help=(
                "Acepta archivos CSV con el esquema ULB/Kaggle: 30 columnas numéricas obligatorias sin valores vacíos "
                "(`Time`, `V1`–`V28` en componentes PCA y `Amount`). "
                "La columna `Class` (`0` = legítima, `1` = fraude) es opcional: si viene, muestra métricas reales; "
                "si no viene, igual asigna scores de riesgo. "
                "No acepta CSVs con otras columnas, texto en campos numéricos ni datos crudos sin la transformación PCA del modelo."
            ),
        )
        usar_ejemplo = st.checkbox("Usar lote de demostración (2.000 tx validadas)", value=False)

    if archivo is not None and not usar_ejemplo:
        try:
            df = pd.read_csv(archivo)
        except Exception as err_csv:
            st.error(f"No se pudo leer el archivo CSV subido: {err_csv}")
            return
    elif usar_ejemplo and RUTA_EJEMPLO.exists():
        df = pd.read_csv(RUTA_EJEMPLO)
    else:
        st.info("👋 Para comenzar, sube un archivo CSV o marca la casilla del lote de demostración.")
        return

    # 2. Validación de estructura
    columnas = metadatos["columnas"]
    problemas = validar_columnas(df, columnas)
    if problemas:
        st.error("El formato del lote no coincide con el modelo:")
        for p in problemas:
            st.write(f"- {p}")
        return

    tiene_clase = COLUMNA_OBJETIVO in df.columns
    puntajes = calcular_puntajes(archivo_modelo, df[columnas])

    # ------------------ LAYOUT EN 2 COLUMNAS ------------------
    col_izq, col_der = st.columns([5, 6], gap="large")

    with col_izq:
        st.markdown("### ⚙️ Ajuste de Política de Riesgo")
        umbral_inicial = float(metadatos.get("umbral_por_defecto", 0.5))
        umbral = st.slider(
            "Umbral de decisión (Score de fraude mínimo para activar alerta)",
            min_value=0.01,
            max_value=0.99,
            value=umbral_inicial,
            step=0.01,
            help="Un umbral bajo prioriza capturar más fraudes (mayor Recall) asumiendo más revisiones manuales."
        )
        
        alerta = puntajes >= umbral
        total_alertas = int(alerta.sum())
        total_aprobadas = int((~alerta).sum())
        tasa_alerta = (total_alertas / len(df)) * 100

        # Tarjetas de decisión
        k1, k2, k3 = st.columns(3)
        k1.metric("Transacciones", f"{len(df):,}".replace(",", "."))
        k2.metric("🚨 Bloqueadas / Alerta", f"{total_alertas:,}".replace(",", "."), delta=f"{tasa_alerta:.1f}% del lote", delta_color="inverse")
        k3.metric("✅ Aprobadas", f"{total_aprobadas:,}".replace(",", "."))

        # Métricas de efectividad si se dispone de etiquetas reales
        if tiene_clase:
            st.markdown("---")
            st.markdown("### 🎯 Métricas de Clasificación")
            res = evaluar(df[COLUMNA_OBJETIVO], puntajes, umbral=umbral)
            
            m1, m2 = st.columns(2)
            m1.metric("Precisión (Efectividad)", f"{res['precision']*100:.1f}%", help="Porcentaje de alertas que efectivamente resultaron ser fraude.")
            m2.metric("Recall (Cobertura)", f"{res['recall']*100:.1f}%", help="Porcentaje de fraudes totales capturados por el sistema.")

            tab_matriz, tab_comparativa, tab_costo = st.tabs([
                "Matriz de Confusión",
                "Comparativa Poblacional",
                "Impacto Financiero"
            ])
            
            with tab_matriz:
                fig, ax = plt.subplots(figsize=(4, 3.2))
                graficar_matriz_confusion(res["matriz"], titulo=f"Matriz con umbral {umbral:.2f}", ax=ax)
                plt.tight_layout()
                st.pyplot(fig, width="content")
                plt.close(fig)
                st.caption(f"**AUPRC del modelo:** {res['AUPRC']:.3f} | **Aciertos:** {res['TP']} fraudes detectados y {res['TN']:,} legítimas aprobadas.".replace(",", "."))

            with tab_comparativa:
                if validacion is not None:
                    rv = evaluar(validacion["y"], validacion["puntaje"], umbral=umbral)
                    tabla_comp = pd.DataFrame([
                        {
                            "Población": f"Lote actual ({len(df):,} tx)",
                            "Fraudes Hallados (TP)": res["TP"],
                            "Falsas Alarmas (FP)": res["FP"],
                            "Precisión": f"{res['precision']*100:.1f}%",
                            "Recall": f"{res['recall']*100:.1f}%"
                        },
                        {
                            "Población": f"Validación Real ({len(validacion['y']):,} tx)",
                            "Fraudes Hallados (TP)": rv["TP"],
                            "Falsas Alarmas (FP)": rv["FP"],
                            "Precisión": f"{rv['precision']*100:.1f}%",
                            "Recall": f"{rv['recall']*100:.1f}%"
                        }
                    ])
                    st.dataframe(tabla_comp, hide_index=True)
                    if usar_ejemplo:
                        st.caption("ℹ️ *Nota: El lote de muestra contiene una densidad sintética mayor de fraudes (3,55%) para probar la interfaz; la segunda fila proyecta el resultado real sobre todo el conjunto de validación.*")
                    else:
                        st.caption("ℹ️ *Nota: La primera fila evalúa el CSV subido; la segunda mantiene como referencia el conjunto real sellado de validación del modelo.*")

            with tab_costo:
                cf1, cf2 = st.columns(2)
                c_fn = cf1.number_input("Pérdida por fraude omitido (€)", min_value=1.0, value=117.0, step=5.0)
                c_fp = cf2.number_input("Costo revisión falsa alarma (€)", min_value=0.5, value=5.0, step=1.0)
                total_fraudes = int(res["TP"] + res["FN"])
                perdida_sin_modelo = total_fraudes * c_fn
                costo_actual = res["FN"] * c_fn + res["FP"] * c_fp
                ahorro = perdida_sin_modelo - costo_actual
                pct_ahorro = (ahorro / perdida_sin_modelo * 100) if perdida_sin_modelo > 0 else 0.0

                fc1, fc2, fc3 = st.columns(3)
                fc1.metric("Sin modelo", f"{perdida_sin_modelo:,.0f} €".replace(",", "."))
                fc2.metric("Pérdida actual", f"{costo_actual:,.0f} €".replace(",", "."))
                fc3.metric("Ahorro neto", f"{ahorro:,.0f} €".replace(",", "."), delta=f"{pct_ahorro:.1f}%")
                if archivo_modelo in ("random_forest.joblib", "hibrido_rf_if.joblib"):
                    st.caption("💡 En calibración sobre Validación, el umbral **0,30** minimiza la pérdida financiera para este modelo.")
                else:
                    st.caption("💡 Ajusta los costos estimados en euros y el umbral operativo para simular distintos escenarios.")

    with col_der:
        tab_bandeja, tab_radio = st.tabs([
            "📋 Bandeja de Operaciones Priorizadas",
            "🔬 Radiografía Multi-Modelo",
        ])

        df_operacion = df.copy()
        df_operacion["Score Riesgo"] = puntajes
        df_operacion["Dictamen"] = ["🚨 ALERTA" if a else "✅ Aprobada" for a in alerta]
        df_ordenadas = df_operacion.sort_values(by="Score Riesgo", ascending=False)

        with tab_bandeja:
            # Filtros rápidos para la tabla
            filtro_vista = st.radio(
                "Ver en bandeja:",
                ["Solo alertas sospechosas", "Todas las transacciones"],
                horizontal=True
            )

            if filtro_vista == "Solo alertas sospechosas":
                df_mostrar = df_ordenadas[df_ordenadas["Score Riesgo"] >= umbral]
            else:
                df_mostrar = df_ordenadas

            cols_mostrar = ["Dictamen", "Score Riesgo", "Amount", "Time"]
            if tiene_clase:
                cols_mostrar.append(COLUMNA_OBJETIVO)
            # Mostrar algunas variables PCA clave si existen
            for col_v in ["V17", "V14", "V12", "V4"]:
                if col_v in df_mostrar.columns:
                    cols_mostrar.append(col_v)

            st.dataframe(
                df_mostrar[cols_mostrar],
                column_config={
                    "Score Riesgo": st.column_config.ProgressColumn(
                        "Score",
                        help="Probabilidad calculada entre 0 y 1",
                        format="%.3f",
                        min_value=0.0,
                        max_value=1.0,
                    ),
                    "Amount": st.column_config.NumberColumn("Monto ($)", format="$%.2f"),
                    "Time": st.column_config.NumberColumn("Segundos"),
                    "Class": st.column_config.TextColumn("Real")
                },
                height=580,
                width="stretch"
            )
            st.caption(f"Mostrando {len(df_mostrar):,} operaciones ordenadas por nivel de riesgo decreciente.".replace(",", "."))

        with tab_radio:
            st.markdown(
                "Inspecciona **una transacción individual** y compara el score de riesgo `[0, 1]` "
                "que le asignan simultáneamente todos los modelos frente al umbral actual."
            )

            if len(df_ordenadas) == 0:
                st.info("No hay transacciones cargadas para inspeccionar.")
            else:
                top_idx = list(df_ordenadas.head(150).index)
                extra_idx = []
                if len(df_ordenadas) > 150:
                    aprobadas_extra = df_ordenadas.iloc[150:]
                    aprobadas_extra = aprobadas_extra[aprobadas_extra["Score Riesgo"] < umbral]
                    extra_idx = list(aprobadas_extra.tail(20).index)
                opciones_idx = list(dict.fromkeys(top_idx + extra_idx))

                def _formatear_tx(idx_row):
                    fila_r = df_operacion.loc[idx_row]
                    sc_r = float(fila_r["Score Riesgo"])
                    monto_r = float(fila_r["Amount"]) if "Amount" in df_operacion.columns else 0.0
                    est_r = "ALERTA" if sc_r >= umbral else "Aprobada"
                    real_r = ""
                    if tiene_clase:
                        real_r = " | Real: Fraude" if int(fila_r[COLUMNA_OBJETIVO]) == 1 else " | Real: Legítima"
                    return f"Tx #{idx_row} — Score: {sc_r:.3f} ({est_r}) | ${monto_r:.2f}{real_r}"

                idx_sel = st.selectbox(
                    "Transacción a inspeccionar (ordenadas por riesgo decreciente):",
                    options=opciones_idx,
                    format_func=_formatear_tx,
                    key="selector_radiografia_tx",
                )

                fila_sel = df_operacion.loc[idx_sel]
                c_r1, c_r2, c_r3, c_r4 = st.columns(4)
                c_r1.metric("Transacción", f"#{idx_sel}")
                c_r2.metric(
                    "Monto",
                    f"${float(fila_sel['Amount']):,.2f}" if "Amount" in df_operacion.columns else "N/A"
                )
                c_r3.metric(
                    "Tiempo (seg)",
                    f"{int(fila_sel['Time']):,}".replace(",", ".") if "Time" in df_operacion.columns else "N/A"
                )
                if tiene_clase:
                    etq_real = "Fraude (1)" if int(fila_sel[COLUMNA_OBJETIVO]) == 1 else "Legítima (0)"
                    c_r4.metric("Etiqueta Real", etq_real)
                else:
                    c_r4.metric("Modelo Activo", f"{float(fila_sel['Score Riesgo']):.3f}")

                pca_clave = [v for v in ["V14", "V10", "V4", "V12", "V17"] if v in df_operacion.columns]
                if pca_clave:
                    resumen_pca = " · ".join([f"**{v}**: `{float(fila_sel[v]):.2f}`" for v in pca_clave])
                    etq_pca = (
                        "Variables PCA más influyentes (según Random Forest)"
                        if archivo_modelo == "random_forest.joblib"
                        else "Principales componentes PCA de la operación"
                    )
                    st.caption(f"{etq_pca}: {resumen_pca}")

                filas_comp = []
                for n_m, arch_m in disponibles.items():
                    paq_m = cargar_modelo(arch_m)
                    cols_m = paq_m["metadatos"].get("columnas", columnas)
                    sc_m = float(calcular_puntajes(arch_m, df.loc[[idx_sel], cols_m])[0])
                    dispara = sc_m >= umbral
                    filas_comp.append({
                        "Modelo": n_m,
                        "Score": sc_m,
                        "Dictamen": "🚨 ALERTA" if dispara else "✅ Aprobada",
                        "Dif. vs Umbral": sc_m - umbral,
                    })

                df_radio = pd.DataFrame(filas_comp)
                n_alertas_m = int((df_radio["Score"] >= umbral).sum())
                st.markdown(
                    f"**Consenso de modelos (umbral `{umbral:.2f}`):** "
                    f"`{n_alertas_m}` de `{len(df_radio)}` modelos generan alerta."
                )

                df_plot = df_radio.sort_values("Score", ascending=True).copy()
                df_plot["Etiqueta"] = df_plot["Modelo"].str.replace("⭐ ", "★ ", regex=False)
                fig_r, ax_r = plt.subplots(figsize=(7.6, 3.7))
                colores = ["#dc2626" if s >= umbral else "#2563eb" for s in df_plot["Score"]]
                barras = ax_r.barh(df_plot["Etiqueta"], df_plot["Score"], color=colores, alpha=0.88, height=0.62)
                ax_r.axvline(
                    umbral,
                    color="#b91c1c",
                    linestyle="--",
                    linewidth=1.6,
                    label=f"Umbral actual ({umbral:.2f})",
                )
                ax_r.set_xlim(0.0, 1.13)
                ax_r.set_xlabel("Score de Riesgo de Fraude [0, 1]")
                ax_r.set_title(f"Radiografía Multi-Modelo — Transacción #{idx_sel}", fontsize=11, fontweight="bold")
                ax_r.grid(axis="x", linestyle=":", alpha=0.45)
                ax_r.legend(loc="lower right", fontsize=8.5)
                for barra, sc_val in zip(barras, df_plot["Score"]):
                    ax_r.text(
                        sc_val + 0.015,
                        barra.get_y() + barra.get_height() / 2,
                        f"{sc_val:.3f}",
                        va="center",
                        fontsize=8.5,
                        fontweight="bold",
                    )
                plt.tight_layout()
                st.pyplot(fig_r)
                plt.close(fig_r)


# ------------------------------------------------------------------ Sección 2: Resultados del modelo
def seccion_resultados():
    st.markdown("## 📊 Evaluación Técnica y Comparativa de Modelos")
    st.write(f"**Arquitectura activa:** {metadatos['descripcion']}")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Curva Precisión-Recall",
        "Análisis de Sensibilidad (Umbrales)",
        "Ficha de Entrenamiento",
        "Evaluación Final (Test)"
    ])

    with tab1:
        c_graf, c_info = st.columns([3, 2])
        with c_graf:
            if validacion is not None:
                fig, ax = plt.subplots(figsize=(6, 4))
                graficar_curva_pr(
                    validacion["y"],
                    {metadatos["descripcion"]: validacion["puntaje"]},
                    titulo="Curva PR — Conjunto de Validación",
                    ax=ax
                )
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
        with c_info:
            st.markdown("#### ¿Por qué la Curva PR?")
            st.write(
                "En escenarios donde el fraude representa menos del 0,2% del volumen total, la curva ROC suele ser engañosa "
                "por el enorme peso de los verdaderos negativos. La curva **Precisión-Recall** y su área bajo la curva (**AUPRC**) "
                "evalúan directamente la capacidad de rescatar transacciones fraudulentas sin inundar al equipo con falsas alarmas."
            )
            mv = metadatos.get("metricas_val", {})
            st.metric("AUPRC", f"{mv.get('AUPRC', 0.0):.4f}")
            st.metric("Precisión (umbral 0.5)", f"{mv.get('precision', 0.0)*100:.1f}%")
            st.metric("Recall (umbral 0.5)", f"{mv.get('recall', 0.0)*100:.1f}%")

    with tab2:
        st.markdown("#### Desempeño según el Umbral Operativo")
        st.write("Evaluación proyectada sobre la totalidad del conjunto de validación (42.559 operaciones reales):")
        df_u = pd.DataFrame(metadatos.get("umbrales_val", []))
        if not df_u.empty:
            st.dataframe(
                df_u,
                column_config={
                    "umbral": st.column_config.NumberColumn("Umbral", format="%.2f"),
                    "precision": st.column_config.NumberColumn("Precisión", format="%.3f"),
                    "recall": st.column_config.NumberColumn("Recall", format="%.3f")
                },
                hide_index=True
            )
        st.info("💡 **Observación:** Al ajustar el umbral de corte, se calibra la tasa de detección de fraudes (Recall) frente al volumen de falsas alarmas operativas.")

    with tab3:
        st.markdown("#### Parámetros del Entorno")
        particion_info = metadatos.get("particion", {})
        if particion_info:
            muestras_txt = f"{particion_info.get('train', 198608):,} transacciones ({particion_info.get('fraudes_train', 331)} fraudes en Train)"
        else:
            muestras_txt = "198.608 transacciones (331 fraudes en Train - 70%)"

        info_dict = {
            "Modelo": metadatos.get("nombre", nombre_modelo),
            "Tipo": metadatos.get("tipo", "Supervisado"),
            "Estrategia de Balanceo": metadatos.get("balanceo", "Ninguno"),
            "Muestras de Entrenamiento": muestras_txt,
            "Tiempo de Ajuste": f"{metadatos.get('tiempo_entrenamiento_s', 0):.2f} segundos",
            "Semilla Aleatoria": metadatos.get("random_state", 42),
            "Versión scikit-learn": metadatos.get("version_sklearn", "1.9.1")
        }
        if "hiperparametros" in metadatos:
            info_dict["Hiperparámetros"] = metadatos["hiperparametros"]
        st.json(info_dict)

    with tab4:
        import json as _json_mod

        st.markdown("#### Desempeño Ciego en Conjunto de Prueba (Test: 42.559 tx, 71 fraudes)")
        ruta_test_csv = DIR_DOCS / "resultados_test_final.csv"
        ruta_err_json = DIR_DOCS / "analisis_errores_test.json"
        es_rf = (archivo_modelo == "random_forest.joblib")

        if ruta_test_csv.exists():
            df_test_res = pd.read_csv(ruta_test_csv)
            st.dataframe(df_test_res, hide_index=True, width="stretch")

            ruta_pr_test = DIR_DOCS / "capturas" / "04_curvas_pr_test_final.png"
            ruta_mat_test = DIR_DOCS / "capturas" / "04_matriz_rf_test_final.png"
            ruta_imp_rf = DIR_DOCS / "capturas" / "04_importancia_variables_rf.png"

            if es_rf:
                c_t1, c_t2 = st.columns(2)
                if ruta_pr_test.exists():
                    c_t1.image(str(ruta_pr_test), caption="Curvas Precisión-Recall en Test Final")
                if ruta_mat_test.exists():
                    c_t2.image(str(ruta_mat_test), caption="Matrices de Confusión Random Forest en Test (0,50 vs 0,30)")

                if ruta_err_json.exists():
                    with open(ruta_err_json, "r", encoding="utf-8") as f_err:
                        err_test = _json_mod.load(f_err)

                    p_costo = err_test.get("parametros_costo", {})
                    u05 = err_test.get("umbral_050", {})
                    uopt = err_test.get("umbral_optimo", {})
                    total_fr_eur = err_test.get("test_total_fraudes_eur", 0.0)

                    st.markdown("---")
                    st.markdown("#### Diagnóstico de Errores y Severidad Económica en Test (Random Forest)")
                    st.caption(
                        f"Parámetros calibrados sin fuga de Test: c_FN medio (Train) = € {p_costo.get('c_fn_media_train_eur', 0.0):.2f} · "
                        f"c_FP operativo = € {p_costo.get('c_fp_operativo_eur', 0.0):.2f} · "
                        f"Umbral óptimo (Val) = {p_costo.get('umbral_optimo_rf_val', 0.3):.2f} · "
                        f"Total fraude real en Test = € {total_fr_eur:,.2f}"
                    )

                    col_u05, col_uopt = st.columns(2)
                    with col_u05:
                        st.markdown(f"**Umbral Estándar (`{u05.get('umbral', 0.5):.2f}`)**")
                        m1, m2, m3 = st.columns(3)
                        m1.metric("TP (Detectados)", int(u05.get("TP", 0)))
                        m2.metric("FN (Omitidos)", int(u05.get("FN", 0)))
                        m3.metric("FP (Falsas Alarmas)", int(u05.get("FP", 0)))
                        m4, m5 = st.columns(2)
                        m4.metric("Monto FN omitido", f"€ {u05.get('monto_fn_total_eur', 0.0):,.2f}")
                        m5.metric(
                            "Media FN vs TP",
                            f"€ {u05.get('monto_fn_media_eur', 0.0):.2f} / € {u05.get('monto_tp_media_eur', 0.0):.2f}",
                        )

                    with col_uopt:
                        ahorro_fn = float(u05.get("monto_fn_total_eur", 0.0)) - float(uopt.get("monto_fn_total_eur", 0.0))
                        d_tp = int(uopt.get("TP", 0)) - int(u05.get("TP", 0))
                        d_fn = int(uopt.get("FN", 0)) - int(u05.get("FN", 0))
                        d_fp = int(uopt.get("FP", 0)) - int(u05.get("FP", 0))

                        st.markdown(f"**Umbral Óptimo Financiero (`{uopt.get('umbral', 0.3):.2f}`)**")
                        o1, o2, o3 = st.columns(3)
                        o1.metric("TP (Detectados)", int(uopt.get("TP", 0)), delta=f"{d_tp:+d} casos")
                        o2.metric("FN (Omitidos)", int(uopt.get("FN", 0)), delta=f"{d_fn:+d} casos", delta_color="inverse")
                        o3.metric("FP (Falsas Alarmas)", int(uopt.get("FP", 0)), delta=f"{d_fp:+d} alertas", delta_color="inverse")
                        o4, o5 = st.columns(2)
                        o4.metric(
                            "Monto FN omitido",
                            f"€ {uopt.get('monto_fn_total_eur', 0.0):,.2f}",
                            delta=f"-€ {ahorro_fn:,.2f} pérdida" if ahorro_fn >= 0 else f"+€ {abs(ahorro_fn):,.2f}",
                            delta_color="inverse",
                        )
                        o5.metric(
                            "Media FN vs TP",
                            f"€ {uopt.get('monto_fn_media_eur', 0.0):.2f} / € {uopt.get('monto_tp_media_eur', 0.0):.2f}",
                        )

                    st.info(
                        f"Hallazgo clave: con el umbral óptimo calibrado en Validación ({uopt.get('umbral', 0.3):.2f}), "
                        f"Random Forest captura {d_tp} fraudes adicionales en Test y reduce las pérdidas por falsos negativos en "
                        f"€ {ahorro_fn:,.2f} respecto a 0,50, manteniendo apenas {int(uopt.get('FP', 0))} falsas alarmas sobre 42.559 operaciones."
                    )

                if ruta_imp_rf.exists():
                    c_i1, c_i2 = st.columns([1.4, 1.0])
                    c_i1.image(str(ruta_imp_rf), caption="Top 12 Variables más influyentes (Importancia Gini en Random Forest)")
                    with c_i2:
                        st.markdown("##### Interpretabilidad de Variables")
                        st.markdown(
                            "Random Forest concentra la mayor parte de su capacidad discriminativa en componentes PCA específicas "
                            "(`V14`, `V10`, `V4`, `V12`, `V17`), reflejando patrones anómalos latentes capturados en el espacio transformado "
                            "sin depender únicamente del monto bruto."
                        )
            else:
                if ruta_pr_test.exists():
                    c_pr1, c_pr2 = st.columns([1.45, 1.0])
                    c_pr1.image(str(ruta_pr_test), caption="Curvas Precisión-Recall en Test Final (comparativa global)")
                    with c_pr2:
                        st.info(
                            "Esta vista muestra la comparativa general sobre el conjunto de prueba sellado (Test). "
                            "Los diagnósticos detallados, matrices de confusión e importancia de variables específicas de **Random Forest** "
                            "solo se muestran cuando **`⭐ Random Forest (Balanceado)`** está seleccionado en el panel lateral."
                        )
        else:
            st.info("Ejecuta `python -m src.evaluacion_final` para generar los resultados en Test.")


# ------------------------------------------------------------------ Sección 3: Acerca de
def seccion_acerca():
    st.markdown("## 🏛️ Contexto del Proyecto y Consideraciones Éticas")
    st.markdown("""
    **Asignatura:** Inteligencia Artificial (2026-2) — Universidad del Bío-Bío  
    **Docente:** Danelys Brito González  
    **Integrantes:** Daniel Canto · Diego Figueroa · Maximiliano Concha  

    ---
    ### 🛡️ Compromiso Ético y Uso Responsable
    1. **Entorno Académico:** El sistema ha sido concebido para el análisis técnico de algoritmos de clasificación ante severo desbalance de clases. No debe utilizarse para bloquear operaciones financieras reales sin supervisión humana.
    2. **Privacidad de Datos:** El dataset utilizado corresponde al benchmark internacional del *Machine Learning Group (ULB)*, donde las características personales se encuentran protegidas mediante transformaciones de Componentes Principales (PCA).
    3. **Impacto Operativo:** El diseño pone especial énfasis en el control de falsos positivos para evitar la discriminación o retención arbitraria de transacciones a clientes legítimos.
    """)


# Enrutamiento
if seccion == "Monitoreo de transacciones":
    seccion_analizar()
elif seccion == "Desempeño del modelo":
    seccion_resultados()
else:
    seccion_acerca()
