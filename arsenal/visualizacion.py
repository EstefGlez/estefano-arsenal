"""
arsenal.visualizacion
======================

Gráficos reutilizables para análisis exploratorio y experimentos A/B:
heatmap de correlación, boxplot comparativo y barplot de tasas de
conversión. Extraídos y generalizados de los notebooks reales de los
Sprints 8 y 9 (TripleTen — Estefano González).

Filosofía del módulo:
    - Cada función retorna el objeto ``matplotlib.axes.Axes`` usado,
      nunca llama a ``plt.show()`` internamente. Esto las hace
      componibles (se pueden combinar en subplots) y testeables sin
      necesidad de una pantalla (backend "Agg").
    - Todas aceptan un ``ax`` opcional: si no se pasa, la función crea
      su propia figura; si se pasa, dibuja sobre los ejes existentes
      (útil para armar grids de subplots como en el S9).
"""

from __future__ import annotations

from typing import Optional, Sequence

import matplotlib.axes
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def heatmap_correlacion(
    df: pd.DataFrame,
    columnas: Optional[Sequence[str]] = None,
    metodo: str = "pearson",
    cmap: str = "coolwarm",
    annot: bool = True,
    titulo: Optional[str] = None,
    ax: Optional[matplotlib.axes.Axes] = None,
    figsize: tuple = (10, 8),
    **kwargs,
) -> matplotlib.axes.Axes:
    """Heatmap de la matriz de correlación entre variables numéricas.

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame de origen.
    columnas : list[str], opcional
        Subconjunto de columnas numéricas a incluir. Si se omite, usa
        todas las columnas numéricas del DataFrame.
    metodo : str, default "pearson"
        Método de correlación: "pearson", "spearman" o "kendall".
    cmap : str, default "coolwarm"
        Paleta de color de Seaborn/Matplotlib.
    annot : bool, default True
        Si es True, muestra el valor numérico de correlación en cada celda.
    titulo : str, opcional
        Título del gráfico.
    ax : matplotlib.axes.Axes, opcional
        Ejes existentes sobre los cuales dibujar. Si es None, crea una
        figura nueva con ``figsize``.
    figsize : tuple, default (10, 8)
        Tamaño de la figura, solo se usa si ``ax`` es None.
    **kwargs
        Argumentos adicionales pasados directamente a ``sns.heatmap``.

    Retorna
    -------
    matplotlib.axes.Axes

    Ejemplo
    -------
    >>> heatmap_correlacion(df, columnas=["ingreso_anual", "compras_mes", "visitas_mes"])
    """
    data = df[list(columnas)] if columnas is not None else df.select_dtypes(include="number")
    corr = data.corr(method=metodo)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    sns.heatmap(corr, annot=annot, cmap=cmap, fmt=".2f", ax=ax, **kwargs)

    if titulo:
        ax.set_title(titulo)

    return ax


def boxplot_ab(
    df: pd.DataFrame,
    col_grupo: str,
    col_valor: str,
    orden: Optional[Sequence] = None,
    titulo: Optional[str] = None,
    ax: Optional[matplotlib.axes.Axes] = None,
    figsize: tuple = (8, 5),
    palette: Optional[Sequence[str]] = None,
    **kwargs,
) -> matplotlib.axes.Axes:
    """Boxplot comparativo de una variable numérica entre grupos (ej. A/B).

    Pensado para visualizar la distribución (mediana, IQR, outliers) de
    una métrica antes de aplicar una prueba de hipótesis como
    ``arsenal.estadistica.ab_test_medias``.

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame "largo": una fila por observación.
    col_grupo : str
        Columna categórica que define los grupos (ej. "landing", "variante").
    col_valor : str
        Columna numérica a comparar (ej. "gasto").
    orden : list, opcional
        Orden explícito de las categorías en el eje X.
    titulo : str, opcional
        Título del gráfico.
    ax : matplotlib.axes.Axes, opcional
        Ejes existentes sobre los cuales dibujar.
    figsize : tuple, default (8, 5)
        Tamaño de la figura, solo se usa si ``ax`` es None.
    palette : list[str], opcional
        Colores por grupo, en el mismo orden que ``orden`` (si se especifica).
    **kwargs
        Argumentos adicionales pasados directamente a ``sns.boxplot``.

    Retorna
    -------
    matplotlib.axes.Axes

    Ejemplo
    -------
    >>> boxplot_ab(df, col_grupo="landing", col_valor="gasto", orden=["A", "B"])
    """
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    # A partir de Seaborn 0.14, `palette` requiere `hue` explícito.
    # Se asigna hue=col_grupo (con legend=False) solo cuando hay paleta,
    # para no alterar el comportamiento por defecto sin paleta.
    hue_kwargs = {"hue": col_grupo, "legend": False} if palette is not None else {}

    sns.boxplot(
        data=df, x=col_grupo, y=col_valor, order=orden,
        palette=palette, ax=ax, **hue_kwargs, **kwargs,
    )

    if titulo:
        ax.set_title(titulo)

    return ax


def barplot_conversion(
    df: pd.DataFrame,
    col_grupo: str,
    col_conversion: str,
    orden: Optional[Sequence] = None,
    titulo: Optional[str] = None,
    ax: Optional[matplotlib.axes.Axes] = None,
    figsize: tuple = (8, 5),
    palette: Optional[str] = "Blues_d",
    **kwargs,
) -> matplotlib.axes.Axes:
    """Barplot de tasa de conversión (proporción de éxitos) por grupo.

    Calcula ``df.groupby(col_grupo)[col_conversion].mean()`` — el atajo
    estándar cuando ``col_conversion`` es una columna binaria 0/1 — y lo
    grafica. Por defecto no dibuja barras de error (``errorbar=None``),
    priorizando la lectura ejecutiva de la métrica central.

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame "largo": una fila por observación.
    col_grupo : str
        Columna categórica que define los grupos.
    col_conversion : str
        Columna binaria (0/1) de conversión/éxito.
    orden : list, opcional
        Orden explícito de las categorías en el eje X.
    titulo : str, opcional
        Título del gráfico.
    ax : matplotlib.axes.Axes, opcional
        Ejes existentes sobre los cuales dibujar.
    figsize : tuple, default (8, 5)
        Tamaño de la figura, solo se usa si ``ax`` es None.
    palette : str, default "Blues_d"
        Paleta de color de Seaborn.
    **kwargs
        Argumentos adicionales pasados directamente a ``sns.barplot``.

    Retorna
    -------
    matplotlib.axes.Axes

    Ejemplo
    -------
    >>> barplot_conversion(df, col_grupo="traffic_source", col_conversion="converted")
    """
    tasa = df.groupby(col_grupo)[col_conversion].mean().reset_index()

    if orden is not None:
        tasa[col_grupo] = pd.Categorical(tasa[col_grupo], categories=orden, ordered=True)
        tasa = tasa.sort_values(col_grupo)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    hue_kwargs = {"hue": col_grupo, "legend": False} if palette is not None else {}

    sns.barplot(
        data=tasa, x=col_grupo, y=col_conversion,
        order=orden, palette=palette, errorbar=None, ax=ax, **hue_kwargs, **kwargs,
    )

    if titulo:
        ax.set_title(titulo)

    return ax
