# Detección de fraude en transacciones bancarias (Tema 12)

Proyecto semestral de Inteligencia Artificial 2026-2 — Ingeniería Civil en Informática, Universidad del Bío-Bío.
Equipo: Daniel Canto, Diego Figueroa, Maximiliano Concha. Docente: Danelys Brito González.

Sistema de aprendizaje automático que asigna un **puntaje de riesgo de fraude** a cada transacción y permite
elegir el **umbral de decisión** desde una interfaz en Streamlit. Métrica principal: **AUPRC** (la accuracy
engaña porque solo el 0,172 % de las transacciones son fraude).

> **Aviso ético:** los resultados son académicos y no constituyen una decisión sobre clientes reales.

## Datos

- **Credit Card Fraud Detection** — Machine Learning Group, ULB. Kaggle: <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>
- 284.807 transacciones, 492 fraudes. Columnas: `Time`, `V1`–`V28` (componentes PCA anonimizados), `Amount`, `Class` (1 = fraude).
- Licencia: Open Database License (ODbL).
- Cita: Dal Pozzolo, A., Caelen, O., Johnson, R. A. y Bontempi, G. (2015). *Calibrating Probability with Undersampling for Unbalanced Classification*. IEEE SSCI.
- El CSV **no se versiona** (pesa ~150 MB); se descarga con el script indicado abajo.

## Instalación desde cero

Requiere **Python 3.11 o superior** (probado en Windows con **Python 3.11.9** y **Python 3.14.6**; versiones anteriores como Python 3.10 producen errores de compatibilidad con las dependencias fijadas en `requirements.txt`).

```bash
# 1. Crear y activar el entorno virtual
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 2. Instalar dependencias (versiones fijadas)
python -m pip install -r requirements.txt

# 3. Descargar el dataset a data/creditcard.csv (desde la raíz del proyecto)
python -m src.descargar_datos
```

Si la descarga falla por credenciales de Kaggle, bajar el ZIP manualmente desde la página del dataset y
dejar `creditcard.csv` dentro de `data/`.

## Ejecución

Todos los comandos se ejecutan desde la raíz del proyecto, con el entorno activado.

| Paso | Comando / archivo |
|---|---|
| Exploración de datos | `notebooks/01_exploracion.ipynb` |
| Baseline lineal | `notebooks/02_baseline.ipynb` |
| Modelado comparativo (Avance 2) | `notebooks/03_modelos.ipynb` |
| Evaluación final, costo y Test (Entrega Final) | `notebooks/04_evaluacion_final.ipynb` |
| Entrenar los 7 modelos | `python -m src.entrenar_modelos` |
| Calibrar costo (Val) y evaluar Test final | `python -m src.evaluacion_final` |
| Entrenar solo baseline | `python -m src.entrenar_baseline` |
| Regenerar CSV de ejemplo | `python -m src.crear_csv_ejemplo` |
| Interfaz en Streamlit | `streamlit run app/app.py` |

Los notebooks se abren con `jupyter notebook`.

### Reproducir todos los resultados del informe final desde cero

```bash
# 1. Entrenar y serializar los 7 modelos sobre Train (semilla 42) y evaluar Validación
python -m src.entrenar_modelos

# 2. Calibrar umbral por costo en Validación (theta* = 0.30) y ejecutar evaluación ciega única en Test
python -m src.evaluacion_final
```

Genera todos los binarios `.joblib` y metadatos `.json` en `models/`, los resultados reproducibles en `docs/resultados_modelos_val.csv`, `docs/resultados_test_final.csv`, `docs/analisis_errores_test.json` y los gráficos finales en `docs/capturas/`.

### Ejecutar la interfaz

```bash
streamlit run app/app.py
```

- **Video demostración Streamlit:** [https://youtu.be/-i5SbHytWRg](https://youtu.be/-i5SbHytWRg)

Se abre en el navegador (http://localhost:8501). Si acabas de clonar el repositorio, la app funciona de inmediato con el modelo baseline incluido (`models/logistica_sin_balanceo.joblib`); para habilitar los 7 modelos y la pestaña de evaluación final en Test, ejecuta primero los dos comandos de reproducción anteriores. Para probarla se
puede subir cualquier CSV con las columnas `Time`, `V1`–`V28` y `Amount` (si trae `Class`, se calculan
métricas) o marcar la opción del CSV de ejemplo, `data/ejemplo_transacciones.csv`. Ese archivo tiene 2.000
transacciones del conjunto de **validación**, con sus 71 fraudes. Como su proporción de fraudes (3,55 %) es
mucho mayor que la real, la precisión que se ve en la demo es más alta que la que tendría el modelo en un banco. Ten en cuenta que la app no elimina duplicados en CSVs subidos manualmente (eso solo ocurre en `cargar_datos()`) y que subir `creditcard.csv` completo incluirá filas de entrenamiento (métricas optimistas).

## Estructura

```
├── data/          # creditcard.csv (no versionado) y ejemplo_transacciones.csv (demo)
├── notebooks/     # exploración (01), baseline (02), modelado (03) y evaluación final (04)
├── src/
│   ├── config.py           # semilla (RANDOM_STATE = 42), rutas y proporciones 70/15/15
│   ├── descargar_datos.py  # descarga del dataset con kagglehub
│   ├── datos.py            # carga sin duplicados y partición 70/15/15
│   ├── modelos.py          # Baseline, Naive Bayes, Pesos, SMOTE, RF, IF e Híbrido RF+IF
│   ├── evaluacion.py       # métricas, curva PR y matriz de confusión
│   ├── entrenar_baseline.py
│   ├── entrenar_modelos.py # entrenamiento y comparativa en Validación (7 modelos)
│   ├── evaluacion_final.py # calibración de costo (Val) y evaluación ciega única (Test)
│   └── crear_csv_ejemplo.py
├── models/        # metadatos .json, baseline .joblib y binarios entrenados localmente
├── app/           # interfaz Streamlit multi-modelo y simulador de impacto financiero
├── docs/          # registro IAG, presentaciones, resultados CSV/JSON y capturas
└── informe/       # informes técnicos en PDF (Avance 1, Avance 2 e Informe Final)
```

## Reproducibilidad

- Semilla única `RANDOM_STATE = 42` definida en `src/config.py`.
- Partición estratificada 70/15/15 (train/val/test); el conjunto de prueba se usa una sola vez al final.
- El escalado y el sobremuestreo (SMOTE) se aplican dentro de un `Pipeline`, ajustados solo con entrenamiento para evitar fuga de información (*data leakage*).

## Estado de Avances

- **Avance 1:**
  - Auditoría exploratoria y eliminación de 1.081 duplicados (`notebooks/01_exploracion.ipynb`).
  - Partición estratificada y evaluación del baseline con AUPRC 0,688 (`notebooks/02_baseline.ipynb`).
  - Pipeline de inferencia y serialización del modelo (`src/entrenar_baseline.py`).
  - Prototipo funcional de la interfaz en Streamlit (`app/app.py`).
  - Informe formal en PDF (`informe/`) y Anexo IAG completado (`docs/registro_iag.md`).

- **Avance 2:**
  - Implementación de `class_weight='balanced'`, SMOTE solo en entrenamiento (`imblearn.Pipeline`), Random Forest (`max_depth=12`) e Isolation Forest (`IsolationForestWrapper`) en `src/modelos.py`, `src/entrenar_modelos.py` y `notebooks/03_modelos.ipynb`.
  - Comparativa en validación contra el baseline: Random Forest alcanza AUPRC `0,828` (vs `0,688` del baseline).
  - Interfaz Streamlit actualizada con selector multi-modelo, caché de doble nivel y comparativa poblacional (`app/app.py`).
  - **Video demostración Streamlit:** [https://youtu.be/-i5SbHytWRg](https://youtu.be/-i5SbHytWRg)
  - Informe técnico (`informe/Avance2_Deteccion_Fraude_UBB.pdf`), presentaciones en PDF (`docs/`) y Anexo IAG actualizado (`docs/registro_iag.md`).

- **Etapa 3 / Entrega Final:**
  - Modelo complementario **Naive Bayes Gaussiano** (conexión Teorema de Bayes, Clases 9–10) y **Modelo Híbrido (`RF + Isolation Forest`, α = 0,05)** implementados en `src/modelos.py`.
  - Calibración de umbral por **Curva de Costo Financiero Bancario** en Validación (θ* = 0,30 robusto ante variaciones de costo operativo).
  - Evaluación ciega única sobre el conjunto de Prueba (`Test`: 42.559 tx, 71 fraudes) en `src/evaluacion_final.py` y `notebooks/04_evaluacion_final.ipynb`, alcanzando **Random Forest AUPRC = 0,7932** vs `0,7238` del Baseline, e **Híbrido a θ* = 0,30** con el menor costo financiero estimado (`1.757,44 €` vs `8.304,16 €` sin modelo).
  - Interfaz final actualizada con simulador financiero en vivo, `Radiografía Multi-Modelo` por transacción y pestaña de resultados en Test con diagnóstico económico de errores para Random Forest (`app/app.py`).
  - Informe Final completo (`informe/Informe_Final_Deteccion_Fraude_UBB.pdf`, máx. 10 páginas) y Anexo IAG con capturas de evidencia.
