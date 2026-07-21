"""
arsenal.limpieza
=================

Funciones de limpieza, normalización y verificación de calidad de
DataFrames. Extraídas y generalizadas de los pipelines reales de los
Sprints 5, 7 y 12 (TripleTen — Estefano González).

Filosofía del módulo:
    - Funciones agnósticas al dataset: todo se controla por parámetros,
      nada queda hardcodeado a un proyecto específico.
    - Nunca modifican el DataFrame original in-place por sorpresa:
      siempre devuelven una copia, salvo que se indique lo contrario.
"""

from __future__ import annotations

import re
from typing import Iterable, Mapping, Optional, Sequence

import pandas as pd


def _to_snake_case(nombre: str) -> str:
    """Convierte un string individual de CamelCase / espacios a snake_case.

    Ejemplo: "UpdateTimeUTC" -> "update_time_utc"
             "City GDP/capita" -> "city_gdp_capita"
    """
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", str(nombre))
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()
    s2 = s2.strip().replace(" ", "_").replace("/", "_").replace("-", "_")
    s2 = re.sub(r"_+", "_", s2)
    return s2.strip("_")


def limpiar_df(
    df: pd.DataFrame,
    cols_fecha: Optional[Sequence[str]] = None,
    cols_categoricas: Optional[Sequence[str]] = None,
    cols_fillna: Optional[Mapping[str, object]] = None,
    snake_case: bool = True,
) -> pd.DataFrame:
    """Pipeline estándar de limpieza para cualquier DataFrame del proyecto.

    Aplica, en orden:
        1. Normalización de nombres de columnas a snake_case (opcional).
        2. Conversión de columnas de fecha a datetime (errores -> NaT).
        3. Normalización de texto en columnas categóricas (lower + strip).
        4. Imputación de nulos según un diccionario columna -> valor.

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame de entrada. No se modifica in-place.
    cols_fecha : list[str], opcional
        Columnas a convertir con ``pd.to_datetime(errors="coerce")``.
        Los nombres deben coincidir con el DataFrame *ya* en snake_case
        si ``snake_case=True``.
    cols_categoricas : list[str], opcional
        Columnas de texto a normalizar con ``.str.lower().str.strip()``.
    cols_fillna : dict[str, Any], opcional
        Mapeo {columna: valor_de_relleno} para imputar nulos puntuales.
    snake_case : bool, default True
        Si es True, estandariza todos los nombres de columna a snake_case
        antes de aplicar el resto de transformaciones.

    Retorna
    -------
    pd.DataFrame
        Copia limpia del DataFrame original.

    Ejemplo
    -------
    >>> orders = limpiar_df(
    ...     orders,
    ...     cols_fecha=["fecha_hora_pedido"],
    ...     cols_categoricas=["nombre_producto", "categoria_producto"],
    ...     cols_fillna={"dispositivo": "desconocido"},
    ... )
    """
    df = df.copy()

    if snake_case:
        df.columns = [_to_snake_case(c) for c in df.columns]

    if cols_fecha:
        for col in cols_fecha:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    if cols_categoricas:
        for col in cols_categoricas:
            df[col] = df[col].astype(str).str.lower().str.strip()

    if cols_fillna:
        for col, valor in cols_fillna.items():
            df[col] = df[col].fillna(valor)

    return df


def verificar_df(df: pd.DataFrame, nombre: str = "DataFrame", verbose: bool = True) -> dict:
    """Imprime (y retorna) un resumen de QA de un DataFrame.

    Útil justo después de cargar o limpiar un dataset, para confirmar
    dimensiones, nulos y duplicados antes de seguir con el análisis.

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame a inspeccionar.
    nombre : str, default "DataFrame"
        Etiqueta descriptiva para el encabezado del reporte.
    verbose : bool, default True
        Si es False, no imprime nada y solo retorna el resumen.

    Retorna
    -------
    dict
        {
            "dimensiones": (filas, columnas),
            "nulos_totales": int,
            "nulos_por_columna": pd.Series (solo columnas con nulos > 0),
            "duplicados": int,
        }
    """
    nulos = df.isna().sum()
    nulos_cols = nulos[nulos > 0]
    resumen = {
        "dimensiones": df.shape,
        "nulos_totales": int(df.isna().sum().sum()),
        "nulos_por_columna": nulos_cols,
        "duplicados": int(df.duplicated().sum()),
    }

    if verbose:
        print(f"\n{'=' * 40}")
        print(f"  QA: {nombre}")
        print(f"{'=' * 40}")
        print(f"  Dimensiones: {resumen['dimensiones']}")
        print(f"  Nulos totales: {resumen['nulos_totales']}")
        if len(nulos_cols) > 0:
            print("  Columnas con nulos:")
            for col, n in nulos_cols.items():
                print(f"    - {col}: {n}")
        else:
            print("  ✅ Sin nulos")
        print(f"  Duplicados: {resumen['duplicados']}")

    return resumen


def merge_seguro(
    df_izq: pd.DataFrame,
    df_der: pd.DataFrame,
    on: str | Sequence[str],
    how: str = "left",
    normalizar_texto: bool = True,
) -> pd.DataFrame:
    """Merge sin columnas duplicadas (`_x` / `_y`) y con llaves normalizadas.

    Trae de ``df_der`` únicamente las columnas que no existen ya en
    ``df_izq``, evitando el "merge hell" de columnas `_x`/`_y`. Además,
    normaliza (lower + strip) la(s) columna(s) llave en ambos DataFrames
    antes de cruzar, para evitar 0 coincidencias por diferencias de
    capitalización o espacios.

    Parámetros
    ----------
    df_izq : pd.DataFrame
        Tabla base (ej. tabla de hechos / transacciones).
    df_der : pd.DataFrame
        Tabla a cruzar (ej. catálogo / dimensión).
    on : str | list[str]
        Nombre(s) de la(s) columna(s) llave, presentes en ambas tablas.
    how : str, default "left"
        Tipo de merge: "left", "inner", "right", "outer".
    normalizar_texto : bool, default True
        Si es True y la llave es de tipo texto, aplica
        ``.str.lower().str.strip()`` a la llave en ambas tablas antes
        del merge.

    Retorna
    -------
    pd.DataFrame
        Resultado del merge, sin columnas `_x`/`_y`.

    Ejemplo
    -------
    >>> orders = merge_seguro(orders, catalog, on="nombre_producto")
    """
    df_izq = df_izq.copy()
    df_der = df_der.copy()

    llaves = [on] if isinstance(on, str) else list(on)

    if normalizar_texto:
        for llave in llaves:
            if pd.api.types.is_string_dtype(df_izq[llave]) or df_izq[llave].dtype == object:
                df_izq[llave] = df_izq[llave].astype(str).str.lower().str.strip()
            if pd.api.types.is_string_dtype(df_der[llave]) or df_der[llave].dtype == object:
                df_der[llave] = df_der[llave].astype(str).str.lower().str.strip()

    cols_a_usar = df_der.columns.difference(df_izq.columns).tolist() + llaves
    cols_a_usar = list(dict.fromkeys(cols_a_usar))  # sin duplicados, mantiene orden

    return pd.merge(df_izq, df_der[cols_a_usar], on=llaves, how=how)
