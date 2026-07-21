"""
arsenal.kpis
============

KPIs financieros de negocio: Revenue, Profit, ROI y Ticket Promedio.
Extraídos y generalizados del pipeline financiero real del Sprint 12
(RappiPlus — TripleTen, Estefano González).

Filosofía del módulo:
    - Cada función es agnóstica al dataset: los nombres de columna se
      pasan como parámetros, nunca se asumen fijos.
    - Las funciones de nivel superior (calcular_profit, calcular_roi)
      reutilizan las de nivel base, igual que el patrón de "medidas
      compuestas sobre medidas base" documentado en DAX_Avanzado_S12.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd


def calcular_revenue(df: pd.DataFrame, col_monto: str = "monto_total") -> float:
    """Calcula el Revenue (ingreso bruto): suma total de todos los montos de venta.

    Parámetros
    ----------
    df : pd.DataFrame
        Tabla de transacciones/órdenes.
    col_monto : str, default "monto_total"
        Columna con el monto de cada línea de venta.

    Retorna
    -------
    float
        Revenue total.

    Ejemplo
    -------
    >>> revenue = calcular_revenue(orders, col_monto="monto_total")
    """
    return float(df[col_monto].sum())


def calcular_profit(
    df_orders: pd.DataFrame,
    col_monto: str = "monto_total",
    col_cantidad: str = "cantidad",
    col_costo_unitario: str = "costo_unitario",
    df_marketing: Optional[pd.DataFrame] = None,
    col_gasto_marketing: str = "gasto",
    devolver_detalle: bool = False,
):
    """Calcula el Profit (utilidad neta): Revenue - COGS - Gasto en Marketing.

    Requiere que ``df_orders`` ya tenga el costo unitario de cada línea
    (por ejemplo, tras aplicar ``arsenal.limpieza.merge_seguro`` con el
    catálogo de productos).

    Parámetros
    ----------
    df_orders : pd.DataFrame
        Tabla de órdenes, con columnas de monto, cantidad y costo unitario.
    col_monto : str, default "monto_total"
        Columna del monto de venta por línea.
    col_cantidad : str, default "cantidad"
        Columna de unidades vendidas por línea.
    col_costo_unitario : str, default "costo_unitario"
        Columna de costo unitario del producto (viene del catálogo).
    df_marketing : pd.DataFrame, opcional
        Tabla de inversión en marketing. Si se omite, el gasto en
        marketing se asume en $0 (Profit = Revenue - COGS).
    col_gasto_marketing : str, default "gasto"
        Columna del gasto dentro de ``df_marketing``.
    devolver_detalle : bool, default False
        Si es True, retorna un dict con el desglose completo en lugar
        de solo el profit.

    Retorna
    -------
    float | dict
        Profit total, o dict con {"revenue", "costo_total_productos",
        "inversion_marketing", "profit"} si ``devolver_detalle=True``.

    Ejemplo
    -------
    >>> profit = calcular_profit(orders, df_marketing=marketing, col_gasto_marketing="gasto")
    >>> detalle = calcular_profit(orders, df_marketing=marketing, devolver_detalle=True)
    """
    revenue = calcular_revenue(df_orders, col_monto=col_monto)

    costo_linea = (df_orders[col_cantidad] * df_orders[col_costo_unitario]).fillna(0)
    costo_total_productos = float(costo_linea.sum())

    inversion_marketing = (
        float(df_marketing[col_gasto_marketing].sum()) if df_marketing is not None else 0.0
    )

    profit = revenue - costo_total_productos - inversion_marketing

    if devolver_detalle:
        return {
            "revenue": revenue,
            "costo_total_productos": costo_total_productos,
            "inversion_marketing": inversion_marketing,
            "profit": profit,
        }
    return profit


def calcular_roi(profit: float, inversion_marketing: float) -> float:
    """Calcula el ROI %: retorno de la inversión en marketing.

    $$\\text{ROI \\%} = \\frac{\\text{Profit}}{\\text{Inversión en Marketing}} \\times 100$$

    Parámetros
    ----------
    profit : float
        Profit total (típicamente el resultado de ``calcular_profit``).
    inversion_marketing : float
        Gasto total en marketing.

    Retorna
    -------
    float
        ROI expresado en porcentaje. Retorna ``float("nan")`` si la
        inversión en marketing es 0, para evitar división por cero
        (equivalente al patrón NULLIF/DIVIDE visto en SQL y DAX).

    Interpretación
    --------------
    - ROI > 100%  -> la inversión se recuperó y generó ganancia extra.
    - ROI < 100%  -> la inversión no se recuperó del todo.
    - ROI negativo -> el negocio perdió dinero.

    Ejemplo
    -------
    >>> roi = calcular_roi(profit=597_000, inversion_marketing=1_200_000)
    """
    if inversion_marketing == 0:
        return float("nan")
    return (profit / inversion_marketing) * 100


def ticket_promedio(
    df: pd.DataFrame,
    col_id_pedido: str = "id_pedido",
    col_monto: str = "monto_total",
) -> float:
    """Calcula el ticket promedio por orden (no por línea de producto).

    Agrupa primero por ``col_id_pedido`` y suma el monto de cada pedido
    completo, y solo entonces promedia. Usar ``.mean()`` directo sobre
    la columna de monto da un resultado incorrecto si una orden tiene
    varias líneas de producto.

    Parámetros
    ----------
    df : pd.DataFrame
        Tabla de líneas de venta (una fila por producto por pedido).
    col_id_pedido : str, default "id_pedido"
        Columna que identifica el pedido/orden.
    col_monto : str, default "monto_total"
        Columna del monto de cada línea de venta.

    Retorna
    -------
    float
        Ticket promedio por orden.

    Ejemplo
    -------
    >>> ticket = ticket_promedio(orders, col_id_pedido="id_pedido", col_monto="monto_total")
    """
    monto_por_orden = df.groupby(col_id_pedido)[col_monto].sum()
    return float(monto_por_orden.mean())
