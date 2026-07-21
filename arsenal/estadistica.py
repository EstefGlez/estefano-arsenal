"""
arsenal.estadistica
====================

Pruebas de hipótesis y medidas de asociación estadística: V de Cramér,
Z-test de proporciones y T-test de medias para experimentos A/B.
Extraídas y generalizadas de los notebooks reales de los Sprints 8, 9
y 12 (TripleTen — Estefano González).

Filosofía del módulo:
    - Todas las pruebas devuelven un dict con el estadístico, el
      p-value y una interpretación en texto lista para imprimir/loguear,
      siguiendo el estándar de trabajo documentado en el Arsenal
      Técnico (H0/H1, alpha=0.05, conclusiones orientadas al negocio).
    - Las pruebas de proporciones/medias reciben el DataFrame "largo"
      (una fila por observación) y el nombre de la columna de grupo,
      nunca los arrays ya separados — así el análisis queda reproducible
      y agnóstico al dataset.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind
from statsmodels.stats.proportion import proportions_ztest


def cramers_v(df: pd.DataFrame, col_1: str, col_2: str) -> float:
    """V de Cramér: fuerza de asociación entre dos variables categóricas.

    Se basa en el estadístico Chi-cuadrado de independencia, normalizado
    para que el resultado quede siempre entre 0 (sin asociación) y 1
    (asociación perfecta) sin importar el tamaño de la tabla.

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame que contiene ambas columnas categóricas.
    col_1, col_2 : str
        Nombres de las dos columnas categóricas a comparar.

    Retorna
    -------
    float
        V de Cramér, entre 0 y 1.

    Interpretación orientativa
    ---------------------------
    - < 0.1  -> asociación despreciable
    - 0.1-0.3 -> asociación débil
    - 0.3-0.5 -> asociación moderada
    - > 0.5  -> asociación fuerte

    Ejemplo
    -------
    >>> cramers_v(df_retail, "tipo_dispositivo", "region")
    """
    tabla = pd.crosstab(df[col_1], df[col_2])
    chi2, _, _, _ = chi2_contingency(tabla)
    n = tabla.values.sum()
    return float(np.sqrt(chi2 / (n * (min(tabla.shape) - 1))))


def ab_test_proporciones(
    df: pd.DataFrame,
    col_grupo: str,
    col_conversion: str,
    grupo_control,
    grupo_tratamiento,
    alpha: float = 0.05,
) -> dict:
    """Z-test de proporciones para comparar tasas de conversión entre 2 grupos.

    Ideal para experimentos A/B donde ``col_conversion`` es una columna
    binaria (0/1) que indica si hubo o no conversión.

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame "largo": una fila por usuario/observación.
    col_grupo : str
        Columna que identifica el grupo experimental (ej. "landing", "variante").
    col_conversion : str
        Columna binaria (0/1) de conversión/éxito.
    grupo_control : Any
        Valor de ``col_grupo`` que identifica al grupo de control (ej. "A").
    grupo_tratamiento : Any
        Valor de ``col_grupo`` que identifica al grupo de tratamiento (ej. "B").
    alpha : float, default 0.05
        Nivel de significancia para la decisión.

    Retorna
    -------
    dict
        {
            "z_stat": float,
            "p_value": float,
            "tasa_control": float,
            "tasa_tratamiento": float,
            "diferencia_pp": float,   # diferencia en puntos porcentuales
            "significativo": bool,
            "conclusion": str,
        }

    Ejemplo
    -------
    >>> resultado = ab_test_proporciones(
    ...     experimento, col_grupo="variante", col_conversion="convirtio",
    ...     grupo_control="control", grupo_tratamiento="tratamiento",
    ... )
    >>> print(resultado["conclusion"])
    """
    resumen = df.groupby(col_grupo)[col_conversion].agg(["sum", "count"])

    exitos = [resumen.loc[grupo_control, "sum"], resumen.loc[grupo_tratamiento, "sum"]]
    observaciones = [resumen.loc[grupo_control, "count"], resumen.loc[grupo_tratamiento, "count"]]

    z_stat, p_value = proportions_ztest(count=exitos, nobs=observaciones)

    tasa_control = exitos[0] / observaciones[0]
    tasa_tratamiento = exitos[1] / observaciones[1]
    diferencia_pp = (tasa_tratamiento - tasa_control) * 100

    significativo = bool(p_value < alpha)
    if significativo:
        conclusion = (
            f"Se rechaza H0 (p={p_value:.4f} < {alpha}). "
            f"Existe una diferencia estadísticamente significativa: "
            f"{grupo_tratamiento} convierte {diferencia_pp:+.2f} pp vs. {grupo_control}."
        )
    else:
        conclusion = (
            f"No se rechaza H0 (p={p_value:.4f} >= {alpha}). "
            f"No hay evidencia suficiente de una diferencia real entre "
            f"{grupo_control} y {grupo_tratamiento}."
        )

    return {
        "z_stat": float(z_stat),
        "p_value": float(p_value),
        "tasa_control": float(tasa_control),
        "tasa_tratamiento": float(tasa_tratamiento),
        "diferencia_pp": float(diferencia_pp),
        "significativo": significativo,
        "conclusion": conclusion,
    }


def ab_test_medias(
    df: pd.DataFrame,
    col_grupo: str,
    col_valor: str,
    grupo_control,
    grupo_tratamiento,
    alpha: float = 0.05,
    equal_var: bool = False,
) -> dict:
    """T-test de Student para comparar la media de una variable numérica entre 2 grupos.

    Por defecto usa ``equal_var=False`` (test de Welch), que no asume
    varianzas iguales entre grupos — la opción más segura cuando no se
    ha verificado homocedasticidad de antemano.

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame "largo": una fila por usuario/observación.
    col_grupo : str
        Columna que identifica el grupo experimental.
    col_valor : str
        Columna numérica a comparar (ej. "gasto", "tiempo_en_sitio").
    grupo_control : Any
        Valor de ``col_grupo`` que identifica al grupo de control.
    grupo_tratamiento : Any
        Valor de ``col_grupo`` que identifica al grupo de tratamiento.
    alpha : float, default 0.05
        Nivel de significancia para la decisión.
    equal_var : bool, default False
        Si es True, usa el t-test clásico (varianzas iguales). Si es
        False (default), usa la corrección de Welch.

    Retorna
    -------
    dict
        {
            "t_stat": float,
            "p_value": float,
            "media_control": float,
            "media_tratamiento": float,
            "diferencia": float,
            "significativo": bool,
            "conclusion": str,
        }

    Ejemplo
    -------
    >>> resultado = ab_test_medias(
    ...     df, col_grupo="landing", col_valor="gasto",
    ...     grupo_control="A", grupo_tratamiento="B",
    ... )
    """
    valores_control = df.loc[df[col_grupo] == grupo_control, col_valor].dropna()
    valores_tratamiento = df.loc[df[col_grupo] == grupo_tratamiento, col_valor].dropna()

    t_stat, p_value = ttest_ind(valores_tratamiento, valores_control, equal_var=equal_var)

    media_control = float(valores_control.mean())
    media_tratamiento = float(valores_tratamiento.mean())
    diferencia = media_tratamiento - media_control

    significativo = bool(p_value < alpha)
    if significativo:
        conclusion = (
            f"Se rechaza H0 (p={p_value:.4f} < {alpha}). "
            f"La media de '{col_valor}' difiere significativamente entre grupos "
            f"({grupo_tratamiento}: {media_tratamiento:.2f} vs. {grupo_control}: {media_control:.2f})."
        )
    else:
        conclusion = (
            f"No se rechaza H0 (p={p_value:.4f} >= {alpha}). "
            f"No hay evidencia suficiente de una diferencia real en '{col_valor}' "
            f"entre {grupo_control} y {grupo_tratamiento}."
        )

    return {
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "media_control": media_control,
        "media_tratamiento": media_tratamiento,
        "diferencia": diferencia,
        "significativo": significativo,
        "conclusion": conclusion,
    }
