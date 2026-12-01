"""
Evaluación Final (Etapa 3 / Entrega Final):
1. Calibración de umbral óptimo mediante Curva de Costo Financiero Bancario sobre VALIDACIÓN
   (usando únicamente parámetros de pérdida estimados en Train para evitar data leakage).
2. Descongelamiento y evaluación ciega ÚNICA sobre el conjunto de PRUEBA sellado (42.559 tx, 71 fraudes).
3. Análisis de importancia de variables (Random Forest) y diagnóstico de errores (FP/FN) en Test.

Uso:
    python -m src.evaluacion_final
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DIR_CAPTURAS, DIR_DOCS, DIR_MODELOS
from src.datos import cargar_datos, particionar
from src.evaluacion import evaluar, graficar_curva_pr, graficar_matriz_confusion


COSTO_FP_OPERATIVO = 5.0   # Costo estimado (€) de verificación SMS/llamada y fricción al cliente
COSTO_FP_ALTO = 10.0       # Escenario conservador de sensibilidad


def calibrar_umbral_costo(y_val, puntajes_val, c_fn: float, c_fp: float) -> tuple[float, pd.DataFrame]:
    """
    Recorre umbrales candidatos en Validación para encontrar el umbral theta* que minimiza
    la pérdida financiera esperada: Costo(theta) = FN(theta) * c_FN + FP(theta) * c_FP.
    """
    umbrales = np.round(np.arange(0.05, 0.96, 0.01), 2)
    filas = []
    for u in umbrales:
        r = evaluar(y_val, puntajes_val, umbral=float(u))
        costo = r["FN"] * c_fn + r["FP"] * c_fp
        filas.append({
            "umbral": float(u),
            "TP": int(r["TP"]),
            "FP": int(r["FP"]),
            "FN": int(r["FN"]),
            "precision": round(float(r["precision"]), 4),
            "recall": round(float(r["recall"]), 4),
            "F1": round(float(r["F1"]), 4),
            "costo_eur": round(float(costo), 2),
        })
    df_costos = pd.DataFrame(filas)
    idx_min = int(df_costos["costo_eur"].idxmin())
    mejor_umbral = float(df_costos.loc[idx_min, "umbral"])
    return mejor_umbral, df_costos


def graficar_costo_financiero(df_costos: pd.DataFrame, u_opt: float, c_fn: float, c_fp: float, ruta: Path):
    """Genera el gráfico de la Curva de Costo Financiero vs Umbral en Validación."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(df_costos["umbral"], df_costos["costo_eur"], color="#0F4C81", linewidth=2.2, label="Costo total esperado (€)")

    fila_opt = df_costos.loc[df_costos["umbral"] == u_opt].iloc[0]
    fila_05 = df_costos.loc[df_costos["umbral"] == 0.50].iloc[0]

    ax.scatter([0.50], [fila_05["costo_eur"]], color="#DC2626", s=65, zorder=5,
               label=f"Umbral estándar 0,50 ({fila_05['costo_eur']:,.0f} €)")
    ax.scatter([u_opt], [fila_opt["costo_eur"]], color="#10955A", s=85, zorder=6,
               label=f"Umbral óptimo θ* = {u_opt:.2f} ({fila_opt['costo_eur']:,.0f} €)")
    ax.axvline(u_opt, color="#10955A", linestyle="--", linewidth=1.2, alpha=0.7)

    ax.set_title(f"Optimización de Umbral por Costo en Validación (c_FN={c_fn:.0f} €, c_FP={c_fp:.0f} €)")
    ax.set_xlabel("Umbral de decisión (θ)")
    ax.set_ylabel("Pérdida financiera total esperada (€)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def graficar_importancia_variables(modelo_rf_pipeline, columnas: list, ruta_png: Path, ruta_csv: Path | None = None):
    """Extrae y grafica las 12 variables más influyentes del Random Forest."""
    rf = modelo_rf_pipeline.named_steps["modelo"]
    importancias = pd.DataFrame({
        "Variable": columnas,
        "Importancia": rf.feature_importances_,
    }).sort_values(by="Importancia", ascending=False).reset_index(drop=True)
    importancias["Importancia_pct"] = (importancias["Importancia"] * 100).round(2)
    if ruta_csv is not None:
        importancias.to_csv(ruta_csv, index=False)

    top12 = importancias.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.barh(top12["Variable"], top12["Importancia_pct"], color="#0F4C81")
    ax.set_title("Importancia de Variables (Gini) — Random Forest Balanceado")
    ax.set_xlabel("Contribución relativa (%)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)
    plt.close(fig)
    return importancias


def ejecutar_evaluacion_final():
    DIR_DOCS.mkdir(parents=True, exist_ok=True)
    DIR_CAPTURAS.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("ETAPA 3 — CALIBRACIÓN EN VALIDACIÓN Y EVALUACIÓN FINAL CIEGA EN TEST")
    print("=" * 75)

    # 1. Carga y partición determinista (semilla 42)
    df = cargar_datos()
    X_train, X_val, X_test, y_train, y_val, y_test = particionar(df)

    # Costo unitario de FN estimado estrictamente sobre Train (cero data leakage)
    c_fn_train = float(round(X_train.loc[y_train == 1, "Amount"].mean(), 2))
    print(f"Parámetro de pérdida por fraude omitido (media en Train): c_FN = {c_fn_train:.2f} €")
    print(f"Costo operativo por falsa alarma asumido:                c_FP = {COSTO_FP_OPERATIVO:.2f} €")

    # 2. Cargar modelos entrenados
    modelos_ids = [
        ("logistica_sin_balanceo", "Regresión logística (Baseline sin balanceo)", 0.50),
        ("naive_bayes", "Naive Bayes Gaussiano (Complementario)", 0.50),
        ("logistica_balanceada", "Regresión logística (class_weight='balanced')", 0.50),
        ("logistica_smote", "Regresión logística con SMOTE", 0.50),
        ("isolation_forest", "Isolation Forest (No supervisado)", 0.50),
        ("random_forest", "Random Forest (Ensamble balanceado)", 0.50),
        ("hibrido_rf_if", "Híbrido (Random Forest + Isolation Forest)", 0.50),
    ]

    paquetes = {mid: joblib.load(DIR_MODELOS / f"{mid}.joblib") for mid, _, _ in modelos_ids}

    # 3. FASE A: Calibración de umbral por costo financiero exclusivamente en VALIDACIÓN
    p_rf_val = paquetes["random_forest"]["validacion"]["puntaje"]
    p_hib_val = paquetes["hibrido_rf_if"]["validacion"]["puntaje"]

    u_opt_rf, df_costos_rf = calibrar_umbral_costo(y_val, p_rf_val, c_fn_train, COSTO_FP_OPERATIVO)
    u_opt_hib, _ = calibrar_umbral_costo(y_val, p_hib_val, c_fn_train, COSTO_FP_OPERATIVO)
    u_opt_rf_alto, _ = calibrar_umbral_costo(y_val, p_rf_val, c_fn_train, COSTO_FP_ALTO)

    graficar_costo_financiero(
        df_costos_rf, u_opt_rf, c_fn_train, COSTO_FP_OPERATIVO,
        DIR_CAPTURAS / "04_curva_costo_financiero_val.png"
    )

    print(f"\n[Validación] Umbral óptimo por costo (c_FP=5€):  RF θ*={u_opt_rf:.2f} | Híbrido θ*={u_opt_hib:.2f}")
    print(f"[Validación] Sensibilidad (c_FP=10€):            RF θ*={u_opt_rf_alto:.2f}")

    # 4. FASE B: Descongelamiento y evaluación ciega ÚNICA sobre TEST (42.559 filas, 71 fraudes)
    print("\n" + "-" * 75)
    print("DESCONGELANDO CONJUNTO DE PRUEBA (TEST: 42.559 filas, 71 fraudes)")
    print("-" * 75)

    filas_test = []
    dict_pr_test = {}
    puntajes_test = {}

    # Dummy «nunca fraude» en Test
    p_dummy_test = np.zeros(len(y_test))
    r_dummy = evaluar(y_test, p_dummy_test, umbral=0.50)
    filas_test.append({
        "Modelo": "Dummy («Nunca fraude»)",
        "Umbral": 0.50,
        "AUPRC": round(float(r_dummy["AUPRC"]), 4),
        "Recall": round(float(r_dummy["recall"]), 4),
        "Precisión": round(float(r_dummy["precision"]), 4),
        "F1": round(float(r_dummy["F1"]), 4),
        "Accuracy": round(float(r_dummy["accuracy"]), 4),
        "TP": r_dummy["TP"],
        "FP": r_dummy["FP"],
        "FN": r_dummy["FN"],
        "Costo_Est_EUR": round(r_dummy["FN"] * c_fn_train + r_dummy["FP"] * COSTO_FP_OPERATIVO, 2),
        "Monto_Fraude_Omitido_EUR": round(float(X_test.loc[y_test == 1, "Amount"].sum()), 2),
    })

    for mid, nombre_ui, u_std in modelos_ids:
        modelo = paquetes[mid]["modelo"]
        p_test = modelo.predict_proba(X_test)[:, 1]
        puntajes_test[mid] = p_test
        dict_pr_test[nombre_ui] = p_test

        r = evaluar(y_test, p_test, umbral=u_std)
        pred_1 = (p_test >= u_std)
        fn_mask = (y_test.to_numpy() == 1) & (~pred_1)
        monto_omitido = float(X_test.iloc[fn_mask]["Amount"].sum())

        filas_test.append({
            "Modelo": nombre_ui,
            "Umbral": u_std,
            "AUPRC": round(float(r["AUPRC"]), 4),
            "Recall": round(float(r["recall"]), 4),
            "Precisión": round(float(r["precision"]), 4),
            "F1": round(float(r["F1"]), 4),
            "Accuracy": round(float(r["accuracy"]), 4),
            "TP": r["TP"],
            "FP": r["FP"],
            "FN": r["FN"],
            "Costo_Est_EUR": round(r["FN"] * c_fn_train + r["FP"] * COSTO_FP_OPERATIVO, 2),
            "Monto_Fraude_Omitido_EUR": round(monto_omitido, 2),
        })

    # Añadir filas calibradas por costo (theta*) sobre Test para RF e Híbrido
    for mid, etiqueta, u_opt in [
        ("random_forest", f"Random Forest (Umbral calibrado θ*={u_opt_rf:.2f})", u_opt_rf),
        ("hibrido_rf_if", f"Híbrido RF+IF (Umbral calibrado θ*={u_opt_hib:.2f})", u_opt_hib),
    ]:
        p_test = puntajes_test[mid]
        r = evaluar(y_test, p_test, umbral=u_opt)
        pred_1 = (p_test >= u_opt)
        fn_mask = (y_test.to_numpy() == 1) & (~pred_1)
        monto_omitido = float(X_test.iloc[fn_mask]["Amount"].sum())
        filas_test.append({
            "Modelo": etiqueta,
            "Umbral": u_opt,
            "AUPRC": round(float(r["AUPRC"]), 4),
            "Recall": round(float(r["recall"]), 4),
            "Precisión": round(float(r["precision"]), 4),
            "F1": round(float(r["F1"]), 4),
            "Accuracy": round(float(r["accuracy"]), 4),
            "TP": r["TP"],
            "FP": r["FP"],
            "FN": r["FN"],
            "Costo_Est_EUR": round(r["FN"] * c_fn_train + r["FP"] * COSTO_FP_OPERATIVO, 2),
            "Monto_Fraude_Omitido_EUR": round(monto_omitido, 2),
        })

    df_test = pd.DataFrame(filas_test)
    df_test.to_csv(DIR_DOCS / "resultados_test_final.csv", index=False)
    print(df_test.to_string(index=False))

    # 5. Gráficas finales en Test
    fig, ax = plt.subplots(figsize=(8.2, 6))
    graficar_curva_pr(
        y_test,
        dict_pr_test,
        titulo="Evaluación Final en Test (42.559 tx, 71 fraudes) — Curvas Precisión-Recall",
        ruta=DIR_CAPTURAS / "04_curvas_pr_test_final.png",
        ax=ax,
    )
    plt.close(fig)

    # Matrices de confusión comparativas de Random Forest en Test (0.50 vs theta*)
    r_rf_05 = evaluar(y_test, puntajes_test["random_forest"], umbral=0.50)
    r_rf_opt = evaluar(y_test, puntajes_test["random_forest"], umbral=u_opt_rf)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    graficar_matriz_confusion(
        r_rf_05["matriz"],
        titulo=f"Random Forest Test (Umbral 0,50)\nPrec={r_rf_05['precision']*100:.1f}% | Rec={r_rf_05['recall']*100:.1f}%",
        ax=axes[0],
    )
    graficar_matriz_confusion(
        r_rf_opt["matriz"],
        titulo=f"Random Forest Test (Umbral θ*={u_opt_rf:.2f})\nPrec={r_rf_opt['precision']*100:.1f}% | Rec={r_rf_opt['recall']*100:.1f}%",
        ax=axes[1],
    )
    fig.tight_layout()
    fig.savefig(DIR_CAPTURAS / "04_matriz_rf_test_final.png", dpi=150)
    plt.close(fig)

    # 6. FASE C: Importancia de variables + Diagnóstico de Errores en Test
    importancias = graficar_importancia_variables(
        paquetes["random_forest"]["modelo"],
        list(X_train.columns),
        DIR_CAPTURAS / "04_importancia_variables_rf.png",
    )
    print("\nTop 5 Variables más influyentes (Random Forest):")
    print(importancias.head(5).to_string(index=False))

    # Diagnóstico detallado de errores de Random Forest en Test
    p_rf_t = puntajes_test["random_forest"]
    y_t_arr = y_test.to_numpy()
    analisis_errores = {
        "parametros_costo": {
            "c_fn_media_train_eur": c_fn_train,
            "c_fp_operativo_eur": COSTO_FP_OPERATIVO,
            "umbral_optimo_rf_val": u_opt_rf,
            "umbral_optimo_hibrido_val": u_opt_hib,
            "umbral_optimo_rf_fp10_val": u_opt_rf_alto,
        },
        "test_total_fraudes_eur": round(float(X_test.loc[y_test == 1, "Amount"].sum()), 2),
    }

    for etiqueta, u in [("umbral_050", 0.50), ("umbral_optimo", u_opt_rf)]:
        pred = (p_rf_t >= u)
        tp_idx = (y_t_arr == 1) & pred
        fn_idx = (y_t_arr == 1) & (~pred)
        fp_idx = (y_t_arr == 0) & pred
        analisis_errores[etiqueta] = {
            "umbral": u,
            "TP": int(tp_idx.sum()),
            "FN": int(fn_idx.sum()),
            "FP": int(fp_idx.sum()),
            "monto_tp_mediana_eur": round(float(X_test.iloc[tp_idx]["Amount"].median()), 2) if tp_idx.any() else 0.0,
            "monto_tp_media_eur": round(float(X_test.iloc[tp_idx]["Amount"].mean()), 2) if tp_idx.any() else 0.0,
            "monto_fn_mediana_eur": round(float(X_test.iloc[fn_idx]["Amount"].median()), 2) if fn_idx.any() else 0.0,
            "monto_fn_media_eur": round(float(X_test.iloc[fn_idx]["Amount"].mean()), 2) if fn_idx.any() else 0.0,
            "monto_fn_total_eur": round(float(X_test.iloc[fn_idx]["Amount"].sum()), 2) if fn_idx.any() else 0.0,
            "monto_fp_mediana_eur": round(float(X_test.iloc[fp_idx]["Amount"].median()), 2) if fp_idx.any() else 0.0,
            "monto_fp_media_eur": round(float(X_test.iloc[fp_idx]["Amount"].mean()), 2) if fp_idx.any() else 0.0,
        }

    (DIR_DOCS / "analisis_errores_test.json").write_text(
        json.dumps(analisis_errores, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nAnálisis de errores en Test guardado en docs/analisis_errores_test.json")
    print("=" * 75)


if __name__ == "__main__":
    ejecutar_evaluacion_final()
