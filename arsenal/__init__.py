"""
estefano-arsenal
================

Librería de funciones reutilizables de análisis de datos, extraídas de
proyectos reales del bootcamp de Análisis de Datos de TripleTen.

Módulos:
    limpieza      -> limpiar_df, verificar_df, merge_seguro
    kpis          -> calcular_revenue, calcular_profit, calcular_roi, ticket_promedio
    estadistica   -> cramers_v, ab_test_proporciones, ab_test_medias
    visualizacion -> heatmap_correlacion, boxplot_ab, barplot_conversion
"""

from .limpieza import limpiar_df, verificar_df, merge_seguro
from .kpis import calcular_revenue, calcular_profit, calcular_roi, ticket_promedio
from .estadistica import cramers_v, ab_test_proporciones, ab_test_medias
from .visualizacion import heatmap_correlacion, boxplot_ab, barplot_conversion

__version__ = "0.1.0"

__all__ = [
    "limpiar_df",
    "verificar_df",
    "merge_seguro",
    "calcular_revenue",
    "calcular_profit",
    "calcular_roi",
    "ticket_promedio",
    "cramers_v",
    "ab_test_proporciones",
    "ab_test_medias",
    "heatmap_correlacion",
    "boxplot_ab",
    "barplot_conversion",
]
