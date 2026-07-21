import numpy as np
import pandas as pd
import pytest

from arsenal.limpieza import limpiar_df, verificar_df, merge_seguro


# ---------------------------------------------------------------------
# limpiar_df
# ---------------------------------------------------------------------

def test_limpiar_df_snake_case():
    df = pd.DataFrame({"UpdateTimeUTC": [1], "City GDP/capita": [2]})
    out = limpiar_df(df)
    assert list(out.columns) == ["update_time_utc", "city_gdp_capita"]


def test_limpiar_df_fechas():
    df = pd.DataFrame({"fecha": ["2024-01-01", "no-es-fecha"]})
    out = limpiar_df(df, cols_fecha=["fecha"])
    assert pd.api.types.is_datetime64_any_dtype(out["fecha"])
    assert pd.isna(out["fecha"].iloc[1])  # errors="coerce" -> NaT


def test_limpiar_df_categoricas():
    df = pd.DataFrame({"ciudad": ["  CDMX ", "Cali"]})
    out = limpiar_df(df, cols_categoricas=["ciudad"])
    assert out["ciudad"].tolist() == ["cdmx", "cali"]


def test_limpiar_df_fillna():
    df = pd.DataFrame({"dispositivo": ["mobile", np.nan]})
    out = limpiar_df(df, cols_fillna={"dispositivo": "desconocido"})
    assert out["dispositivo"].tolist() == ["mobile", "desconocido"]


def test_limpiar_df_no_modifica_original():
    df = pd.DataFrame({"Col Uno": [1, 2]})
    _ = limpiar_df(df)
    # El DataFrame original conserva su nombre de columna original
    assert list(df.columns) == ["Col Uno"]


# ---------------------------------------------------------------------
# verificar_df
# ---------------------------------------------------------------------

def test_verificar_df_resumen_basico():
    df = pd.DataFrame({"a": [1, 2, np.nan], "b": [1, 1, 3]})
    resumen = verificar_df(df, nombre="test", verbose=False)
    assert resumen["dimensiones"] == (3, 2)
    assert resumen["nulos_totales"] == 1
    assert resumen["duplicados"] == 0
    assert "a" in resumen["nulos_por_columna"].index


def test_verificar_df_detecta_duplicados():
    df = pd.DataFrame({"a": [1, 1], "b": [2, 2]})
    resumen = verificar_df(df, verbose=False)
    assert resumen["duplicados"] == 1


# ---------------------------------------------------------------------
# merge_seguro
# ---------------------------------------------------------------------

def test_merge_seguro_sin_columnas_xy():
    orders = pd.DataFrame({
        "nombre_producto": ["Laptop-Gaming", "mouse"],
        "cantidad": [1, 2],
    })
    catalog = pd.DataFrame({
        "nombre_producto": ["laptop-gaming", "MOUSE"],
        "costo_unitario": [500, 10],
    })
    out = merge_seguro(orders, catalog, on="nombre_producto")

    assert "costo_unitario" in out.columns
    assert not any(c.endswith("_x") or c.endswith("_y") for c in out.columns)


def test_merge_seguro_normaliza_capitalizacion():
    izq = pd.DataFrame({"llave": ["A", "b"], "val": [1, 2]})
    der = pd.DataFrame({"llave": ["a", "B"], "extra": [100, 200]})
    out = merge_seguro(izq, der, on="llave")
    # Ambas filas deben encontrar match pese a la diferencia de mayúsculas
    assert out["extra"].notna().sum() == 2


def test_merge_seguro_how_left_preserva_filas_sin_match():
    izq = pd.DataFrame({"llave": ["a", "z"], "val": [1, 2]})
    der = pd.DataFrame({"llave": ["a"], "extra": [100]})
    out = merge_seguro(izq, der, on="llave", how="left")
    assert len(out) == 2
    assert out.loc[out["llave"] == "z", "extra"].isna().all()


def test_merge_seguro_llave_compuesta():
    izq = pd.DataFrame({"city": ["cdmx"], "year": [2024], "val": [1]})
    der = pd.DataFrame({"city": ["cdmx"], "year": [2024], "extra": [99]})
    out = merge_seguro(izq, der, on=["city", "year"])
    assert out["extra"].iloc[0] == 99


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
