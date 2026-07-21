import numpy as np
import pandas as pd
import pytest

from arsenal.estadistica import cramers_v, ab_test_proporciones, ab_test_medias


# ---------------------------------------------------------------------
# cramers_v
# ---------------------------------------------------------------------

def test_cramers_v_asociacion_perfecta():
    # col_2 es una copia exacta de col_1 -> asociación perfecta -> V cercano a 1
    df = pd.DataFrame({
        "col_1": ["a", "a", "b", "b", "c", "c"] * 10,
        "col_2": ["x", "x", "y", "y", "z", "z"] * 10,
    })
    v = cramers_v(df, "col_1", "col_2")
    assert v == pytest.approx(1.0, abs=1e-6)


def test_cramers_v_sin_asociacion():
    # Distribución uniforme e independiente -> V cercano a 0
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "col_1": rng.choice(["a", "b"], size=2000),
        "col_2": rng.choice(["x", "y"], size=2000),
    })
    v = cramers_v(df, "col_1", "col_2")
    assert v < 0.1


def test_cramers_v_rango_valido():
    df = pd.DataFrame({
        "col_1": ["a", "b", "a", "b", "c"],
        "col_2": ["x", "y", "x", "x", "y"],
    })
    v = cramers_v(df, "col_1", "col_2")
    assert 0 <= v <= 1


# ---------------------------------------------------------------------
# ab_test_proporciones
# ---------------------------------------------------------------------

@pytest.fixture
def experimento_proporciones_significativo():
    rng = np.random.default_rng(1)
    n = 2000
    control = rng.binomial(1, 0.10, size=n)      # 10% conversión
    tratamiento = rng.binomial(1, 0.18, size=n)   # 18% conversión
    return pd.DataFrame({
        "variante": ["control"] * n + ["tratamiento"] * n,
        "convirtio": np.concatenate([control, tratamiento]),
    })


@pytest.fixture
def experimento_proporciones_no_significativo():
    rng = np.random.default_rng(2)
    n = 200
    control = rng.binomial(1, 0.10, size=n)
    tratamiento = rng.binomial(1, 0.105, size=n)  # diferencia mínima, muestra chica
    return pd.DataFrame({
        "variante": ["control"] * n + ["tratamiento"] * n,
        "convirtio": np.concatenate([control, tratamiento]),
    })


def test_ab_test_proporciones_detecta_diferencia(experimento_proporciones_significativo):
    r = ab_test_proporciones(
        experimento_proporciones_significativo,
        col_grupo="variante", col_conversion="convirtio",
        grupo_control="control", grupo_tratamiento="tratamiento",
    )
    assert r["significativo"] is True
    assert r["p_value"] < 0.05
    assert r["tasa_tratamiento"] > r["tasa_control"]
    assert "rechaza H0" in r["conclusion"]


def test_ab_test_proporciones_no_detecta_diferencia(experimento_proporciones_no_significativo):
    r = ab_test_proporciones(
        experimento_proporciones_no_significativo,
        col_grupo="variante", col_conversion="convirtio",
        grupo_control="control", grupo_tratamiento="tratamiento",
    )
    assert r["significativo"] is False
    assert r["p_value"] >= 0.05


def test_ab_test_proporciones_estructura_resultado(experimento_proporciones_significativo):
    r = ab_test_proporciones(
        experimento_proporciones_significativo,
        col_grupo="variante", col_conversion="convirtio",
        grupo_control="control", grupo_tratamiento="tratamiento",
    )
    claves_esperadas = {
        "z_stat", "p_value", "tasa_control", "tasa_tratamiento",
        "diferencia_pp", "significativo", "conclusion",
    }
    assert claves_esperadas.issubset(r.keys())


# ---------------------------------------------------------------------
# ab_test_medias
# ---------------------------------------------------------------------

@pytest.fixture
def experimento_medias_significativo():
    rng = np.random.default_rng(3)
    n = 500
    gasto_a = rng.normal(loc=100, scale=15, size=n)
    gasto_b = rng.normal(loc=130, scale=15, size=n)
    return pd.DataFrame({
        "landing": ["A"] * n + ["B"] * n,
        "gasto": np.concatenate([gasto_a, gasto_b]),
    })


def test_ab_test_medias_detecta_diferencia(experimento_medias_significativo):
    r = ab_test_medias(
        experimento_medias_significativo,
        col_grupo="landing", col_valor="gasto",
        grupo_control="A", grupo_tratamiento="B",
    )
    assert r["significativo"] is True
    assert r["media_tratamiento"] > r["media_control"]
    assert r["diferencia"] == pytest.approx(r["media_tratamiento"] - r["media_control"])


def test_ab_test_medias_sin_diferencia_real():
    # Nota: con alpha=0.05, ~1 de cada 20 semillas producirá un falso
    # positivo por puro azar cuando no hay diferencia real (esto es
    # justamente lo que mide alpha). La seed=7 es estable para este test;
    # no lo tomes como evidencia de que la función "no funciona" si
    # cambias la semilla y ves un resultado distinto.
    rng = np.random.default_rng(7)
    n = 300
    df = pd.DataFrame({
        "landing": ["A"] * n + ["B"] * n,
        "gasto": np.concatenate([rng.normal(100, 20, n), rng.normal(100, 20, n)]),
    })
    r = ab_test_medias(df, col_grupo="landing", col_valor="gasto",
                        grupo_control="A", grupo_tratamiento="B")
    assert r["significativo"] is False


def test_ab_test_medias_ignora_nulos():
    df = pd.DataFrame({
        "landing": ["A", "A", "A", "B", "B", "B"],
        "gasto": [100, np.nan, 110, 200, 210, np.nan],
    })
    r = ab_test_medias(df, col_grupo="landing", col_valor="gasto",
                        grupo_control="A", grupo_tratamiento="B")
    assert r["media_control"] == 105.0
    assert r["media_tratamiento"] == 205.0


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
