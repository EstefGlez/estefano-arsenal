import matplotlib
matplotlib.use("Agg")  # backend sin pantalla, necesario para correr en CI/servidor

import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from arsenal.visualizacion import heatmap_correlacion, boxplot_ab, barplot_conversion


@pytest.fixture(autouse=True)
def cerrar_figuras():
    """Cierra todas las figuras después de cada test para no acumular memoria."""
    yield
    plt.close("all")


# ---------------------------------------------------------------------
# heatmap_correlacion
# ---------------------------------------------------------------------

def test_heatmap_correlacion_retorna_axes():
    df = pd.DataFrame({
        "a": [1, 2, 3, 4, 5],
        "b": [2, 4, 6, 8, 10],
        "c": [5, 3, 1, -1, -3],
    })
    ax = heatmap_correlacion(df)
    assert isinstance(ax, matplotlib.axes.Axes)


def test_heatmap_correlacion_solo_columnas_numericas():
    df = pd.DataFrame({
        "num_1": [1, 2, 3],
        "num_2": [3, 2, 1],
        "categoria": ["a", "b", "c"],
    })
    # No debe fallar aunque exista una columna no numérica sin especificar `columnas`
    ax = heatmap_correlacion(df)
    assert isinstance(ax, matplotlib.axes.Axes)


def test_heatmap_correlacion_filtra_columnas_especificadas():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [3, 2, 1], "c": [1, 1, 1]})
    ax = heatmap_correlacion(df, columnas=["a", "b"])
    # El heatmap de 2 columnas debe generar una matriz 2x2 (4 celdas)
    heatmap_array = ax.collections[0].get_array()
    assert heatmap_array.size == 4


def test_heatmap_correlacion_usa_ax_existente():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [3, 2, 1]})
    fig, ax_propio = plt.subplots()
    ax_resultado = heatmap_correlacion(df, ax=ax_propio)
    assert ax_resultado is ax_propio


# ---------------------------------------------------------------------
# boxplot_ab
# ---------------------------------------------------------------------

def test_boxplot_ab_retorna_axes():
    df = pd.DataFrame({
        "landing": ["A"] * 10 + ["B"] * 10,
        "gasto": list(range(10)) + list(range(10, 20)),
    })
    ax = boxplot_ab(df, col_grupo="landing", col_valor="gasto")
    assert isinstance(ax, matplotlib.axes.Axes)


def test_boxplot_ab_dibuja_todos_los_grupos():
    df = pd.DataFrame({
        "landing": ["A"] * 5 + ["B"] * 5 + ["C"] * 5,
        "gasto": np.random.default_rng(0).normal(100, 10, 15),
    })
    ax = boxplot_ab(df, col_grupo="landing", col_valor="gasto")
    # Debe existir una etiqueta en el eje X por cada grupo único
    etiquetas = [t.get_text() for t in ax.get_xticklabels()]
    assert set(etiquetas) == {"A", "B", "C"}


def test_boxplot_ab_aplica_titulo():
    df = pd.DataFrame({"landing": ["A", "B"], "gasto": [10, 20]})
    ax = boxplot_ab(df, col_grupo="landing", col_valor="gasto", titulo="Gasto por versión")
    assert ax.get_title() == "Gasto por versión"


# ---------------------------------------------------------------------
# barplot_conversion
# ---------------------------------------------------------------------

def test_barplot_conversion_retorna_axes():
    df = pd.DataFrame({
        "traffic_source": ["organic", "organic", "paid", "paid"],
        "converted": [1, 0, 1, 1],
    })
    ax = barplot_conversion(df, col_grupo="traffic_source", col_conversion="converted")
    assert isinstance(ax, matplotlib.axes.Axes)


def test_barplot_conversion_calcula_tasa_correcta():
    # organic: 1 de 2 = 0.5 | paid: 2 de 2 = 1.0
    df = pd.DataFrame({
        "traffic_source": ["organic", "organic", "paid", "paid"],
        "converted": [1, 0, 1, 1],
    })
    ax = barplot_conversion(df, col_grupo="traffic_source", col_conversion="converted")
    alturas = sorted(patch.get_height() for patch in ax.patches)
    assert alturas == pytest.approx([0.5, 1.0])


def test_barplot_conversion_respeta_orden():
    df = pd.DataFrame({
        "device": ["mobile", "desktop", "mobile", "desktop"],
        "converted": [1, 0, 0, 1],
    })
    ax = barplot_conversion(
        df, col_grupo="device", col_conversion="converted", orden=["desktop", "mobile"]
    )
    etiquetas = [t.get_text() for t in ax.get_xticklabels()]
    assert etiquetas == ["desktop", "mobile"]


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
