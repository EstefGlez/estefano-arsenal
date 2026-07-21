import math
import pandas as pd
import pytest

from arsenal.kpis import calcular_revenue, calcular_profit, calcular_roi, ticket_promedio


@pytest.fixture
def orders():
    # 2 pedidos: pedido 1 con 2 líneas, pedido 2 con 1 línea
    return pd.DataFrame({
        "id_pedido": [1, 1, 2],
        "nombre_producto": ["laptop", "mouse", "teclado"],
        "monto_total": [1000, 50, 300],
        "cantidad": [1, 2, 1],
        "costo_unitario": [600, 10, 150],
    })


@pytest.fixture
def marketing():
    return pd.DataFrame({"canal": ["email", "social"], "gasto": [100, 150]})


# ---------------------------------------------------------------------
# calcular_revenue
# ---------------------------------------------------------------------

def test_calcular_revenue(orders):
    # 1000 + 50 + 300
    assert calcular_revenue(orders) == 1350


# ---------------------------------------------------------------------
# calcular_profit
# ---------------------------------------------------------------------

def test_calcular_profit_sin_marketing(orders):
    # revenue 1350 - costo_productos (600*1 + 10*2 + 150*1 = 770) = 580
    profit = calcular_profit(orders)
    assert profit == 580


def test_calcular_profit_con_marketing(orders, marketing):
    # 1350 - 770 - 250 (gasto marketing) = 330
    profit = calcular_profit(orders, df_marketing=marketing)
    assert profit == 330


def test_calcular_profit_detalle(orders, marketing):
    detalle = calcular_profit(orders, df_marketing=marketing, devolver_detalle=True)
    assert detalle["revenue"] == 1350
    assert detalle["costo_total_productos"] == 770
    assert detalle["inversion_marketing"] == 250
    assert detalle["profit"] == 330


def test_calcular_profit_costo_unitario_nulo():
    # Un producto sin match de catálogo (costo_unitario NaN) no debe romper el cálculo
    orders = pd.DataFrame({
        "id_pedido": [1],
        "monto_total": [100],
        "cantidad": [1],
        "costo_unitario": [None],
    })
    profit = calcular_profit(orders)
    assert profit == 100  # costo tratado como 0 via fillna(0)


# ---------------------------------------------------------------------
# calcular_roi
# ---------------------------------------------------------------------

def test_calcular_roi_positivo():
    assert calcular_roi(profit=500, inversion_marketing=250) == 200.0


def test_calcular_roi_negativo():
    assert calcular_roi(profit=-100, inversion_marketing=200) == -50.0


def test_calcular_roi_inversion_cero():
    assert math.isnan(calcular_roi(profit=100, inversion_marketing=0))


# ---------------------------------------------------------------------
# ticket_promedio
# ---------------------------------------------------------------------

def test_ticket_promedio_agrupa_por_pedido(orders):
    # pedido 1 = 1000+50=1050, pedido 2 = 300 -> promedio = (1050+300)/2 = 675
    assert ticket_promedio(orders) == 675


def test_ticket_promedio_distinto_de_mean_directo(orders):
    # El promedio directo por línea (1000+50+300)/3 = 450 debe ser DISTINTO
    # del ticket promedio correcto por orden (675), confirmando que no
    # estamos cometiendo el error documentado en KPIs_Financieros_Python.
    promedio_incorrecto = orders["monto_total"].mean()
    assert ticket_promedio(orders) != promedio_incorrecto


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
