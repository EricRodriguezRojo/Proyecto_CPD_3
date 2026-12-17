"""
Pruebas automáticas del chat con verificación independiente (ver tests/casos_chat.py y tests/verificacion_independiente.py).

Cada caso lanza una conversación real contra el asistente, lee las cifras tal como las ve el usuario y las compara con un cálculo
hecho por otro camino (SQL sobre el Data Warehouse, fórmulas a mano, TOPSIS reimplementado, Monte Carlo con otro generador).
El test falla si algún caso termina en «fallo». Los casos «corregido» y «limitacion» deben seguir comportándose como se documenta.
Ejecutar: .venv\\Scripts\\python.exe -m pytest tests/test_chat_verificado.py -q
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import casos_chat as cc  # noqa: E402


@pytest.fixture(scope="module")
def resultados() -> dict:
    return {r["id"]: r for r in cc.ejecutar_todos()}


@pytest.mark.parametrize("caso", [f.__name__ for f in cc.CASOS])
def test_caso(caso, resultados):
    idx = [f.__name__ for f in cc.CASOS].index(caso)
    r = resultados[f"T{idx + 1:02d}"]
    malas = [c["texto"] for c in r["comprobaciones"] if not c["ok"]]
    assert r["estado"] != "fallo", f"{r['id']} {r['titulo']}: {malas}"


def test_hay_comprobaciones_suficientes(resultados):
    assert sum(len(r["comprobaciones"]) for r in resultados.values()) >= 120
