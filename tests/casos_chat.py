"""
Casos de prueba del asistente (chat) con verificación independiente de las cifras.

Qué hace : lanza conversaciones reales contra `modelos/asistente_cpd.py` (el mismo objeto que usa la web de Streamlit), lee las cifras tal
           como las vería el usuario y las contrasta con el cálculo independiente de `tests/verificacion_independiente.py`.
           El chat CONTESTA EN INGLÉS (cifras en formato inglés: 1,036,800 · 5.0 %) pero ENTIENDE inglés y español: la mayoría de los
           casos escriben en inglés y unos pocos (T02, T03, T08, T30, T32) conservan la entrada en español a propósito.
           Cada caso termina con un veredicto:
             correcto   -> la respuesta es la esperada y las cifras coinciden con el cálculo independiente;
             limitacion -> el chat se porta bien PERO la respuesta enseña una limitación conocida del modelo (se explica en `por_que`);
             corregido  -> la prueba encontró un fallo real; ya está arreglado y se guarda cómo era la respuesta antes (`antes`);
             fallo      -> algo no cuadra ahora mismo (el test automático falla).
Salida   : una línea por caso con su veredicto, en la consola.
Ejecutar : .venv\\Scripts\\python.exe -X utf8 tests/casos_chat.py       (tarda ~1 minuto: hay Monte Carlo)
"""
import copy
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modelos"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import asistente_cpd as ac  # noqa: E402
import simulador as sim  # noqa: E402
import verificacion_independiente as vi  # noqa: E402

BASE = "I want a 30 MW data center with air cooling, PUE 1.3 and 300 million"
P30 = dict(mw=30, pue=1.3, refrigeracion="aire", inversion=300e6, personal=90, vida=15)
FALLOS_ANTES_RIESGO_AGUA = "la tabla decía «Bajo» en Asturias y A Coruña mientras el detalle decía «Medio»"

# Palabras del chat para los códigos internos del motor (se escriben aquí a mano: la prueba no debe leerlas del propio modelo)
VEREDICTO = {"Viable": "no problem", "Atención": "worth watching", "Alto impacto": "very high impact"}   # semáforo de electricidad
RIESGO = {"Bajo": "low", "Medio": "medium", "Alto": "high"}                                            # en frases del chat
RIESGO_TABLA = {k: v.capitalize() for k, v in RIESGO.items()}                                          # en las tablas del chat
N = r"(\d[\d,]*(?:\.\d+)?)"                                                                            # número en formato inglés: 1,036,800 · 5.0


# ------------------------------------------------------------------------------------------------------------ utilidades
def num(s: str) -> float:
    """Número en formato inglés (coma de miles, punto decimal): '1,036,800' -> 1036800; '5.0' -> 5.0; '273' -> 273; '115,200' -> 115200."""
    return float(s.strip().replace(",", ""))


def plano(texto: str, n: int = 420) -> str:
    """Texto de la respuesta sin Markdown ni emojis, recortado, para enseñarlo en el informe."""
    t = re.sub(r"[\U0001F000-\U0001FFFF☀-➿️]", "", texto)
    t = re.sub(r"[*#`]", "", t)
    t = re.sub(r"\s*\n\s*", " ", t).strip()
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + " […]"


@lru_cache(maxsize=1)
def _base() -> tuple:
    """(asistente tras la frase base, texto de la recomendación). Se calcula una vez y cada caso trabaja con una copia."""
    a = ac.Asistente()
    return a, a.responder(BASE).texto


def desde_base() -> ac.Asistente:
    return copy.deepcopy(_base()[0])


# English version of the "what was failing" text of each corrected case (the Word document and the study guides show it)
ANTES_EN = {
    "T02": "After 'no sé' (I don't know) to the PUE question, the chat said it had not understood, although it had accepted the answer.",
    "T03": "'treinta megavatios' (thirty megawatts) was not understood; only digits such as '30 MW' were read.",
    "T04": "'-5 MW' was recorded as '5 MW': the minus sign was lost and a value the user never gave was accepted.",
    "T06": "A lifetime of 0 years was accepted and the chat answered 'you would lose 100 euros per 100 invested over 0 years'.",
    "T07": "It never told the user that Tier, racks or latency are not used in the calculation.",
    "T15": "'dame la tabla' (give me the table) was not understood, and the table's water traffic light ignored low reservoirs.",
    "T16": "Without the low-reservoir factor, 10 of the 45 provinces showed a milder water traffic light in the table than in their own detail.",
    "T22": "'Palma de Mallorca' was not found because INE stores it as 'Palma'.",
    "T24": "7 of 61 well-known cities were not found, because INE writes 'Coruña, A' or 'Ejido, El' with the article at the end.",
    "T26": "It answered a regulatory-risk question with the environmental-impact section, which looked like an answer and was not.",
    "T27": "It gave the consumption percentage without warning that grid capacity is not in the data.",
    "T28": "'Jobs' is a variable of the brief and the chat could not even say that it is an assumption.",
    "T30": "The chat could only recommend the best provinces, not name the worst.",
}


class Caso:
    """Acumula las comprobaciones de un caso y decide el veredicto."""

    def __init__(self, id_, categoria, titulo, title, preguntas, estado_ok="correcto", antes=None):
        self.d = {"id": id_, "categoria": categoria, "titulo": titulo, "title": title, "preguntas": preguntas, "antes": antes, "before": ANTES_EN.get(id_)}
        self.estado_ok, self.comprobaciones = estado_ok, []

    def ok(self, descripcion: str, condicion: bool) -> None:
        """Comprobación lógica (se cumple o no)."""
        self.comprobaciones.append({"ok": bool(condicion), "texto": descripcion})

    def cmp(self, etiqueta: str, chat: float, indep: float, tol_abs: float | None = None, tol_rel: float | None = None, dec: int = 1) -> None:
        """Compara una cifra del chat con la independiente (tolerancia absoluta o relativa: el chat redondea). El texto va en formato inglés."""
        tol = tol_abs if tol_abs is not None else tol_rel * abs(indep)
        self.comprobaciones.append({"ok": abs(chat - indep) <= tol, "texto": f"{etiqueta}: chat {chat:,.{dec}f} · independent {indep:,.{dec}f}"})

    def cerrar(self, respuesta: str, por_que: str, why: str) -> dict:
        todo = all(c["ok"] for c in self.comprobaciones)
        self.d.update(respuesta=plano(respuesta), comprobaciones=self.comprobaciones, por_que=por_que, why=why,
                      estado=self.estado_ok if todo else "fallo")
        return self.d


def bloques(texto: str) -> dict:
    """{provincia: texto de su bloque} de una recomendación (cada bloque empieza por '#### 🥇 #1 Asturias · score 85 out of 100')."""
    out = {}
    for trozo in re.split(r"(?=#### )", texto):
        m = re.match(r"#### \S+ #\d+ (.+?) · score", trozo)
        if m:
            out[m.group(1)] = trozo
    return out


def top3(texto: str) -> list[str]:
    m = re.search(r"The ones that fit best are \*\*(.+?)\*\*", texto)
    return m.group(1).split(", ") if m else []


# ------------------------------------------------------------------------------------------- 1. entrada de datos y conversación
def c01():
    c = Caso("T01", "1", "Frase completa con los cuatro datos", "One sentence with the four inputs", [BASE])
    t = _base()[1]
    resumen = t.split("\n")[0]                                       # «**Your data center:** 30 MW of power, air cooling, ...»
    for trozo in ["30 MW", "air cooling", "efficiency (PUE) of 1.3", "300 million euros", "90 employees", "15 years"]:
        c.ok(f"The 'Your data center' summary contains '{trozo}'", trozo in resumen)
    ind = [p for p, _ in vi.ranking_independiente(30, 1.3, "aire")[:3]]
    c.ok(f"Chat top 3 {top3(t)} = independent TOPSIS top 3 {ind}", top3(t) == ind)
    return c.cerrar(t, "Lee potencia, refrigeración, PUE e inversión de una sola frase y declara lo que ha supuesto (3 empleados por MW, 15 años). "
                       "El top 3 coincide con el TOPSIS reimplementado desde cero.",
                    "It reads the four inputs from one sentence and states what it assumed (3 staff per MW, 15 years). The top 3 equals the independently re-implemented TOPSIS.")


def c02():
    c = Caso("T02", "1", "Conversación paso a paso con «no sé»", "Step-by-step conversation using 'no sé' (I don't know)",
             ["hola", "20 MW", "evaporativa", "no sé", "no sé"], "corregido",           # entrada en español a propósito: el chat contesta en inglés
             antes="Tras «no sé» a la eficiencia, el chat respondía «No he entendido esa respuesta» aunque sí la había aceptado (el mensaje contradecía lo que hacía).")
    a = ac.Asistente()
    a.saludo()
    r = [a.responder(x).texto for x in ["hola", "20 MW", "evaporativa", "no sé", "no sé"]]
    c.ok("After the first 'no sé' it confirms 'I'll use an efficiency (PUE) of 1.4'", "I'll use an efficiency (PUE) of 1.4" in r[3])
    c.ok("It does not say 'I didn't understand' when it accepts a 'no sé'", "I didn't understand" not in r[3])
    c.ok("After the second 'no sé' it recommends with 200 million (10 M€ per MW x 20 MW)", "investment of 200 million euros" in r[4])
    ind = [p for p, _ in vi.ranking_independiente(20, 1.4, "evaporativa")[:3]]
    c.ok(f"Top 3 {top3(r[4])} = independent {ind}", top3(r[4]) == ind)
    return c.cerrar(r[3] + " … " + r[4], "El «no sé» usa el valor habitual (PUE 1,4; 10 M€ por MW) y lo dice. La recomendación coincide con el ranking independiente para 20 MW evaporativa. "
                                         "Entrada en español, respuesta en inglés.",
                    "'No sé' applies the usual default (PUE 1.4; 10 M€ per MW) and says so. The recommendation equals the independent ranking for 20 MW evaporative cooling. "
                    "Spanish input, English answer.")


def c03():
    c = Caso("T03", "1", "Número escrito con letras: «thirty megawatts» (y «treinta megavatios»)",
             "A number written in words: 'thirty megawatts' (and 'treinta megavatios')", ["thirty megawatts", "treinta megavatios"], "corregido",
             antes="«No he entendido esa respuesta»: solo se leían cifras («30 MW»).")
    a = ac.Asistente()
    a.saludo()
    t = a.responder("thirty megawatts").texto
    c.ok("It notes 30 MW of power ('thirty megawatts')", "30 MW of power" in t and a.datos.get("potencia_ti_mw") == 30.0)
    b = ac.Asistente()                                                  # la misma frase en español (entrada bilingüe)
    b.saludo()
    tb = b.responder("treinta megavatios").texto
    c.ok("The Spanish 'treinta megavatios' also gives 30 MW of power", "30 MW of power" in tb and b.datos.get("potencia_ti_mw") == 30.0)
    return c.cerrar(t, "Ahora entiende las cifras redondas escritas con letras en inglés y en español (thirty, fifty, hundred… / treinta, cincuenta, cien…). "
                       "No entiende «treinta y cinco» (límite conocido).",
                    "Round numbers written in words are now understood in English and Spanish (thirty, fifty, hundred… / treinta, cincuenta, cien…). "
                    "Compound numbers such as 'treinta y cinco' are not (known limit).")


def c04():
    c = Caso("T04", "1", "Potencia negativa: «-5 MW»", "Negative power: '-5 MW'", ["-5 MW"], "corregido",
             antes="Anotaba «5 MW de potencia»: el signo menos se perdía y se aceptaba un dato que el usuario no había dado.")
    a = ac.Asistente()
    a.saludo()
    t = a.responder("-5 MW").texto
    c.ok("It rejects the value with the range warning", t.startswith("⚠️") and "between 0.1 and 500 MW" in t)
    c.ok("It stores no power", "potencia_ti_mw" not in a.datos)
    return c.cerrar(t, "Un dato imposible se rechaza y se vuelve a preguntar; nunca se corrige en silencio.",
                    "An impossible value is rejected and asked again; it is never silently 'fixed'.")


def c05():
    c = Caso("T05", "1", "Valores fuera de rango: «9000 MW» y «PUE 0.8»", "Out-of-range values: '9000 MW' and 'PUE 0.8'", ["9000 MW", "PUE 0.8"])
    a = ac.Asistente()
    a.saludo()
    t1, t2 = a.responder("9000 MW").texto, a.responder("PUE 0.8").texto
    cfg = vi.CFG["simulador"]
    c.ok(f"9000 MW rejected (configured limit: {cfg['potencia_minima_mw']}–{cfg['potencia_maxima_mw']:.0f} MW)", t1.startswith("⚠️") and "between 0.1 and 500 MW" in t1)
    c.ok(f"PUE 0.8 rejected (a PUE cannot be < 1: limit {cfg['pue_minimo']}–{cfg['pue_maximo']})", t2.startswith("⚠️") and "between 1 and 3" in t2)
    c.ok("Neither value is stored", not a.datos)
    return c.cerrar(t1 + " … " + t2, "Un PUE por debajo de 1 es físicamente imposible (el edificio no puede gastar menos que los servidores). Los límites están en config_supuestos.toml.",
                    "A PUE below 1 is physically impossible (the building cannot use less than its servers). The limits live in config_supuestos.toml.")


def c06():
    c = Caso("T06", "1", "Vida útil imposible: «a useful life of 0 years»", "Impossible lifetime: 'a useful life of 0 years'", ["with a useful life of 0 years"], "corregido",
             antes="No se validaba la vida útil: con 0 años el chat contestaba «acabaría perdiendo 100 € por cada 100 € invertidos a lo largo de 0 años», un resultado absurdo presentado como válido.")
    a = desde_base()
    t = a.responder("with a useful life of 0 years").texto
    c.ok("It rejects it with 'between 1 and 50 years'", t.startswith("⚠️") and "between 1 and 50 years" in t)
    c.ok("The previous recommendation does not change", a.datos.get("vida_util_anios") != 0)
    return c.cerrar(t, "Con 0 años no hay flujos de caja y el ROI no se puede calcular; se valida antes de calcular.",
                    "With 0 years there are no cash flows and the ROI cannot be computed; it is validated before calculating.")


def c07():
    c = Caso("T07", "1", "Datos que el modelo no usa: «Tier IV, 2000 racks, latencia»", "Inputs the model does not use: 'Tier IV, 2000 racks, latency'",
             ["I want a Tier IV with 2000 racks and low latency"], "corregido",
             antes="Solo decía «No he entendido esa respuesta», sin explicar que Tier, racks o latencia no entran en el cálculo.")
    a = ac.Asistente()
    a.saludo()
    t = a.responder("I want a Tier IV with 2000 racks and low latency").texto
    c.ok("It warns that it does not take the Tier, racks or latency into account", t.startswith("ℹ") and "I don't take the Tier level" in t and "racks" in t and "latency" in t)
    c.ok("And it keeps asking for the power", "**power**" in t)
    return c.cerrar(t, "El enunciado pide Tier, racks y latencia como entradas; el modelo aún no las usa. Lo honesto es decirlo en voz alta y no ignorarlas en silencio.",
                    "The brief lists Tier, racks and latency as inputs; the model does not use them yet. The honest behaviour is to say so out loud rather than ignore them.")


def c08():
    c = Caso("T08", "1", "Errata en la refrigeración: «evaporatiba»", "Typo in the cooling type: 'evaporatiba'", ["30 MW evaporatiba"], "limitacion")
    a = ac.Asistente()
    a.saludo()
    t = a.responder("30 MW evaporatiba").texto
    c.ok("It stores the 30 MW", a.datos.get("potencia_ti_mw") == 30.0)
    c.ok("It does not invent the cooling type: it asks again", "refrigeracion" not in a.datos and "How will you **cool** it?" in t)
    return c.cerrar(t, "No hay corrector de erratas para la refrigeración. Es una limitación asumida: equivocarse de tipo cambia el agua hasta 18 veces (0,1 a 1,8 L/kWh), así que prefiere preguntar de nuevo antes que adivinar.",
                    "There is no spell-corrector for the cooling type. Accepted limitation: a wrong type changes water use up to 18 times (0.1 to 1.8 L/kWh), so it prefers to ask again rather than guess.")


def c09():
    c = Caso("T09", "1", "Pregunta sin relación: «what will the weather be tomorrow?»", "Unrelated question: 'what will the weather be tomorrow?'",
             ["what will the weather be tomorrow?"])
    a = desde_base()
    previo = a.resultado
    t = a.responder("what will the weather be tomorrow?").texto
    c.ok("It says 'I didn't understand that' and offers examples", t.startswith("I didn't understand that.") and "“and the water?”" in t)
    c.ok("It invents nothing and does not change the recommendation", a.resultado is previo)
    return c.cerrar(t, "Fuera de su tema no improvisa: reconoce que no entiende y sugiere qué sí puede contestar.",
                    "Outside its topic it does not improvise: it admits it does not understand and suggests what it can answer.")


# ----------------------------------------------------------------------------------------- 2. cifras verificadas de forma independiente
def c10():
    c = Caso("T10", "2", "Electricidad de cada provincia recomendada", "Electricity figures for each recommended province", ["(initial recommendation)"])
    t = _base()[1]
    b = bloques(t)
    for prov, bl in b.items():
        m = re.search(rf"It would use about {N} million kWh a year \(about as much as {N} homes use\): {N}% more electricity.*?By 2035 it would be {N}%", bl, re.S)
        e = vi.economia(**P30, provincia=prov)
        c.cmp(f"{prov} · consumption (million kWh)", num(m[1]), e["consumo_millones_kwh"], tol_rel=0.005)
        c.cmp(f"{prov} · equivalent homes", num(m[2]), e["hogares"], tol_rel=0.01, dec=0)
        c.cmp(f"{prov} · % over the province's demand", num(m[3]), e["cuota_pct"], tol_abs=0.06)
        fut = 100 * e["consumo_mwh"] / (vi.prevision_2026_2035_twh(prov, 2035) * 1e6)
        c.cmp(f"{prov} · % in 2035 (forecast demand)", num(m[4]), fut, tol_abs=0.06)
    return c.cerrar(t, "Consumo = 30 MW × PUE × 8.760 h × 0,8 de carga. El % sale de dividir por la demanda de 2025 sumada con SQL día a día; el de 2035, por la previsión de Prophet repartida por provincias. "
                       "Todo coincide al redondeo.",
                    "Consumption = 30 MW × PUE × 8,760 h × 0.8 load. The % divides by the 2025 demand summed day by day with SQL; the 2035 one uses the Prophet forecast split by province. Everything matches up to rounding.")


def c11():
    c = Caso("T11", "2", "Agua: litros, equivalencia, presión sobre embalses y riesgo", "Water: litres, equivalence, reservoir pressure and risk", ["and the water?"])
    a = desde_base()
    t = a.responder("and the water?").texto
    for linea in [x for x in t.split("\n") if "It would use about" in x]:
        prov = re.search(r"\*\*(?:🥇|🥈|🥉) ([^*]+)\.\*\*", linea)[1]
        m = re.search(rf"It would use about {N} liters of water a day \(about as much as {N} people use\): over a year that would be {N}% of the water.*?Risk of water shortage: (\w+)", linea)
        e = vi.economia(**P30, provincia=prov)
        emb = vi.embalses(prov)
        c.cmp(f"{prov} · liters/day", num(m[1]), e["litros_dia"], tol_rel=0.001, dec=0)
        c.cmp(f"{prov} · equivalent people", num(m[2]), e["personas_agua"], tol_rel=0.01, dec=0)
        c.cmp(f"{prov} · % of the reservoir water", num(m[3]), e["presion_agua_pct"], tol_abs=0.006, dec=3)
        esperado = RIESGO[vi.riesgo_agua(e["presion_agua_pct"], emb["pct_llenado"], emb["anomalia_pct"])]
        c.ok(f"{prov} · risk: chat '{m[4]}' · independent '{esperado}'", m[4] == esperado)
    return c.cerrar(t, "Agua = 0,2 L por kWh de servidores (aire) = 115.200 L/día. La presión se calcula contra el volumen de embalses leído de la tabla de hechos. "
                       "El riesgo sube un nivel en Asturias y A Coruña porque sus embalses están por debajo de lo normal (anomalía < −15 %).",
                    "Water = 0.2 L per server kWh (air cooling) = 115,200 L/day. Pressure is computed against the reservoir volume read from the fact table. Risk goes up one level in Asturias and A Coruña because their reservoirs are below normal (anomaly < −15%).")


def c12():
    c = Caso("T12", "2", "Dinero: coste anual, ROI, VAN y probabilidad de que sea rentable", "Money: yearly cost, ROI, NPV and chance of being profitable",
             ["and in Asturias?", "would it pay off?"])
    t0 = _base()[1]
    e = vi.economia(**P30, provincia="Asturias")
    mc = vi.monte_carlo(provincia="Asturias", **{k: v for k, v in P30.items()})
    m = re.search(rf"Running it would cost about {N} million euros a year\. The most typical result would be to earn €(\d+) for every .*? pays off in (\d+)% of", t0)
    c.cmp("Yearly cost (million €)", num(m[1]), e["opex"]["total"] / 1e6, tol_abs=0.06)
    c.cmp("'The most typical result' = median ROI (points %)", num(m[2]), 100 * mc["roi_p50"], tol_abs=3, dec=0)
    c.cmp("Probability of paying off (%)", num(m[3]), 100 * mc["prob_van_positivo"], tol_abs=3, dec=0)
    a = desde_base()
    a.responder("and in Asturias?")
    t = a.responder("would it pay off?").texto
    m2 = re.search(rf"end up earning €(\d+) for every .*? paid back in about (\d+) years.*?losing {N} million euros in today's money", t)
    acum, pay = 0.0, None
    for i, fl in enumerate(vi.flujos(30, e["opex"]["total"], 15), 1):
        if acum + fl >= 300e6 and pay is None:
            pay = i - 1 + (300e6 - acum) / fl
        acum += fl
    c.cmp("ROI without discounting (€ per 100 €)", num(m2[1]), 100 * e["roi"], tol_abs=0.6, dec=0)
    c.cmp("Years to recover the investment", num(m2[2]), pay, tol_abs=0.6, dec=0)
    c.cmp("NPV at 8% (million €)", -num(m2[3]), e["van"] / 1e6, tol_abs=0.06)
    return c.cerrar(t0.split("#### 🥈")[0][-500:] + " … " + t, "El coste suma energía (273 GWh × 76,19 €/MWh), agua, 90 empleados y mantenimiento (2 % de la inversión). ROI y VAN se recalculan con la misma lógica de flujos. "
                       "El Monte Carlo usa otro generador y otra semilla: no puede dar el mismo número, pero 18 % y 27 € quedan a menos de 3 puntos.",
                    "Cost = energy (273 GWh × €76.19/MWh) + water + 90 staff + maintenance (2% of capex). ROI and NPV are recomputed independently. The Monte Carlo uses another generator and seed, so it cannot match exactly, but 18% and €27 land within 3 points.")


def c13():
    c = Caso("T13", "2", "Emisiones de CO₂", "CO₂ emissions", ["and the environmental risk?"])
    a = desde_base()
    t = a.responder("and the environmental risk?").texto
    m = re.search(rf"Asturias\.\*\* .*?emit about {N} tons", t)
    e = vi.economia(**P30, provincia="Asturias")
    c.cmp("Tons of CO₂ a year (Asturias)", num(m[1]), e["emisiones_t"], tol_rel=0.001, dec=0)
    c.ok("It states the condition 'if the electricity is not renewable'", "if the electricity is not renewable" in t)
    return c.cerrar(t, "273.312 MWh × 0,15 t/MWh (factor del mix eléctrico peninsular, supuesto declarado) = 40.997 t. Si la energía es renovable las emisiones bajan; el chat lo aclara («if the electricity is not renewable»).",
                    "273,312 MWh × 0.15 t/MWh (mix emission factor, declared assumption) = 40,997 t. The reply states the condition ('if the electricity is not renewable').")


def c14():
    c = Caso("T14", "2", "Previsión de demanda a 10 años", "10-year demand forecast", ["how will demand evolve in the next 10 years?"])
    a = desde_base()
    t = a.responder("how will demand evolve in the next 10 years?").texto
    m = re.search(rf"consumed by Asturias would go from {N} TWh in 2026 to {N} TWh in 2035", t)
    c.cmp("Asturias 2026 (TWh)", num(m[1]), vi.prevision_2026_2035_twh("Asturias", 2026), tol_abs=0.006, dec=2)
    c.cmp("Asturias 2035 (TWh)", num(m[2]), vi.prevision_2026_2035_twh("Asturias", 2035), tol_abs=0.006, dec=2)
    real = vi.demanda_anual_mwh("Asturias") / 1e6
    c.ok(f"Sanity: 2026 ({num(m[1]):.2f} TWh) within 5% of the real 2025 figure ({real:.2f} TWh)", abs(num(m[1]) - real) / real < 0.05)
    c.ok("The reply says it is an estimate, not an exact prediction", "estimate, not an exact prediction" in t)
    return c.cerrar(t, "La previsión nacional (Prophet) se reparte por la cuota de cada provincia en 2025 y se recalcula aparte. Un modelo que predice «casi lo mismo» es coherente con una demanda estable desde 2020 "
                       "(el chat avisa de que es una estimación, no una predicción exacta).",
                    "The national forecast (Prophet) is split by each province's 2025 share and recomputed separately. 'Almost flat' is consistent with a demand that has been stable since 2020 (the reply says it is an estimate).")


def c15():
    c = Caso("T15", "2", "Tabla del ranking: notas, orden y semáforos", "Ranking table: scores, order and traffic lights", ["give me the table"], "corregido",
             antes=f"Dos fallos: «dame la tabla» no se entendía, y además {FALLOS_ANTES_RIESGO_AGUA} (la tabla ignoraba que los embalses estaban bajos).")
    a = desde_base()
    r = a.responder("give me the table")
    ind = vi.ranking_independiente(**{"mw": 30, "pue": 1.3, "refrigeracion": "aire"})
    for _, fila in r.tabla.iterrows():
        pos = int(fila["Position"]) - 1
        c.ok(f"#{pos + 1} {fila['Province']}: same order as the independent one ({ind[pos][0]})", fila["Province"] == ind[pos][0])
        c.cmp(f"#{pos + 1} {fila['Province']} · score", float(fila["Score (0-100)"]), ind[pos][1], tol_abs=0.06)
        e = vi.economia(**P30, provincia=fila["Province"])
        emb = vi.embalses(fila["Province"])
        agua = vi.riesgo_agua(e["presion_agua_pct"], emb["pct_llenado"], emb["anomalia_pct"])
        c.ok(f"#{pos + 1} electricity '{fila['Electricity']}' · water '{fila['Water shortage']}' = independent '{VEREDICTO[vi.riesgo_energia(e['cuota_pct'])]}' · '{RIESGO_TABLA[agua]}'",
             fila["Electricity"] == VEREDICTO[vi.riesgo_energia(e["cuota_pct"])] and fila["Water shortage"] == RIESGO_TABLA[agua])
    return c.cerrar(r.texto + " " + r.tabla.head(4).to_string(index=False), "Las 10 filas (orden y nota) coinciden con el TOPSIS independiente con diferencias de 1e-14. Antes los semáforos del agua de la tabla ignoraban los embalses bajos.",
                    "All 10 rows (order and score) match the independent TOPSIS to 1e-14. Previously the table's water lights ignored low reservoirs.")


def c16():
    c = Caso("T16", "2", "Consistencia de los semáforos en las 45 provincias", "Traffic-light consistency across the 45 provinces", ["(full ranking)"], "corregido",
             antes="Sin el agravante de embalses bajos, 10 de las 45 provincias salían en la tabla con un semáforo de agua más benigno que en su propio detalle (35 de 45 coincidían).")
    ent = sim.completar({"potencia_ti_mw": 30, "refrigeracion": "aire", "pue": 1.3})[0]
    r = sim.ranking_cpd(ent)
    mal_agua = mal_ener = sin_agravante = 0
    for _, fila in r.iterrows():
        e = vi.economia(**P30, provincia=fila["provincia"])
        emb = vi.embalses(fila["provincia"])
        esp = vi.riesgo_agua(e["presion_agua_pct"], emb["pct_llenado"], emb["anomalia_pct"])
        mal_agua += fila["riesgo_agua"] != esp
        mal_ener += fila["riesgo_energia"] != vi.riesgo_energia(e["cuota_pct"])
        sin_agravante += esp != vi.riesgo_agua(e["presion_agua_pct"], 100, 0)
    c.ok(f"Water traffic light: {len(r) - mal_agua} of {len(r)} provinces match the independent calculation", mal_agua == 0)
    c.ok(f"Electricity traffic light: {len(r) - mal_ener} of {len(r)} match", mal_ener == 0)
    c.ok(f"The 'low reservoirs' aggravating factor changes the traffic light of {sin_agravante} provinces (that is why the table had to use it)", sin_agravante > 0)
    return c.cerrar(f"{len(r)} provinces compared.", "Se compara provincia a provincia el semáforo del chat con la regla reescrita a mano. Es la prueba que habría pillado el fallo de la tabla de agua.",
                    "The chat's traffic light is compared province by province with the hand-rewritten rule. This is the test that would have caught the water-table defect.")


def c17():
    c = Caso("T17", "2", "Cambiar la refrigeración a evaporativa", "Switching the cooling to evaporative", ["with evaporative cooling", "and the water?"])
    a = desde_base()
    t1 = a.responder("with evaporative cooling").texto
    t2 = a.responder("and the water?").texto
    ind = [p for p, _ in vi.ranking_independiente(30, 1.3, "evaporativa")[:3]]
    c.ok(f"New top 3 {top3(t1)} = independent {ind}", top3(t1) == ind)
    c.ok("Different from the top 3 with air (water weighs double in the ranking)", top3(t1) != top3(_base()[1]))
    m = re.search(rf"It would use about {N} liters of water a day", t2)
    c.cmp("Liters/day (1.8 L/kWh instead of 0.2)", num(m[1]), vi.economia(**{**P30, "refrigeracion": "evaporativa"}, provincia=ind[0])["litros_dia"], tol_rel=0.001, dec=0)
    return c.cerrar(t1[:260] + " … " + t2[:200], "La evaporativa gasta 9 veces más agua (1,8 frente a 0,2 L/kWh) y el ranking duplica el peso del agua, así que suben provincias con mejores embalses (Barcelona, Madrid).",
                    "Evaporative cooling uses 9 times more water (1.8 vs 0.2 L/kWh) and the ranking doubles the weight of water, so provinces with better reservoirs rise (Barcelona, Madrid).")


def c18():
    c = Caso("T18", "2", "Duplicar la potencia: «with 60 MW»", "Doubling the power: 'with 60 MW'", ["with 60 MW"])
    a = desde_base()
    t = a.responder("with 60 MW").texto
    ind = vi.ranking_independiente(60, 1.3, "aire")
    c.ok(f"Top 3 {top3(t)} = independent {[p for p, _ in ind[:3]]}", top3(t) == [p for p, _ in ind[:3]])
    prov = top3(t)[0]
    m = re.search(rf"It would use about {N} million kWh a year", bloques(t)[prov])
    c.cmp(f"{prov} · consumption (million kWh), double that of 30 MW", num(m[1]), vi.economia(**{**P30, "mw": 60, "personal": 180}, provincia=prov)["consumo_millones_kwh"], tol_rel=0.005)
    c.ok("The staff is recalculated (3 per MW): 180", "180 employees" in t)
    return c.cerrar(t[:420], "Cambiar un dato recalcula todo y mantiene el resto. El consumo se duplica y los empleados supuestos pasan de 90 a 180.",
                    "Changing an input recomputes everything and keeps the rest. Consumption doubles and the assumed staff goes from 90 to 180.")


def c19():
    c = Caso("T19", "2", "Precio de la luz alto", "High electricity price", ["with a high electricity price"])
    a = desde_base()
    t = a.responder("with a high electricity price").texto
    prov = top3(t)[0]
    m = re.search(rf"Running it would cost about {N} million euros a year", bloques(t)[prov])
    e = vi.economia(**P30, provincia=prov, precio=vi.precio_alto_eur_mwh())
    c.cmp(f"{prov} · yearly cost with the 75th percentile price (million €)", num(m[1]), e["opex"]["total"] / 1e6, tol_abs=0.06)
    c.ok("It is higher than with the base price (30.9 M€)", num(m[1]) > 30.9)
    return c.cerrar(t[:300], "El escenario «alto» es el percentil 75 de los precios medios anuales 2020-2025 (105,7 €/MWh frente a 76,2). La factura sube casi 8 millones al año.",
                    "The 'high' scenario is the 75th percentile of the 2020-2025 yearly average prices (€105.7/MWh vs €76.2). The yearly bill rises by almost €8M.")


# --------------------------------------------------------------------------------------------------- 3. provincias y municipios
def c20():
    c = Caso("T20", "3", "Una provincia concreta: «and in Soria?»", "A specific province: 'and in Soria?'", ["and in Soria?"])
    a = desde_base()
    t = a.responder("and in Soria?").texto
    ind = vi.ranking_independiente(30, 1.3, "aire")
    pos = [p for p, _ in ind].index("Soria") + 1
    m = re.search(rf"Soria is #(\d+) of (\d+) provinces \(score {N} out of 100", t)
    c.ok(f"Position: chat #{m[1]} of {m[2]} · independent #{pos} of {len(ind)}", int(m[1]) == pos and int(m[2]) == len(ind))
    c.cmp("Score", num(m[3]), ind[pos - 1][1], tol_abs=0.06)
    m2 = re.search(rf"equivalent to {N}% of everything the province consumes", t)
    c.cmp("Weight over the province's consumption (%)", num(m2[1]), vi.economia(**P30, provincia="Soria")["cuota_pct"], tol_abs=0.06)
    return c.cerrar(t[:520], "Soria es muy pequeña (consume unos 0,5 TWh al año): un CPD de 30 MW supondría más de la mitad de su consumo. Por eso el chat lo califica de «very big impact».",
                    "Soria is tiny (about 0.5 TWh per year): a 30 MW data centre would be over half of its consumption. That is why the chat calls it a 'very big impact'.")


def c21():
    c = Caso("T21", "3", "Un municipio: «and in Calatayud?»", "A municipality: 'and in Calatayud?'", ["and in Calatayud?"])
    a = desde_base()
    t = a.responder("and in Calatayud?").texto
    mun, prov = vi.municipio("Calatayud")
    ind = vi.ranking_independiente(30, 1.3, "aire")
    pos = [p for p, _ in ind].index(prov) + 1
    c.ok(f"INE province by SQL: {prov} (the chat says 'inherits the score of {prov}')", f"inherits the score of {prov}" in t)
    c.ok(f"Position: independent #{pos}", f"is #{pos} of 45 provinces" in t)
    return c.cerrar(t[:420], "El ranking es provincial (clima, suelo, fibra y agua no existen por municipio). El chat lo dice con claridad y dice a qué provincia pertenece según el INE.",
                    "The ranking is provincial (climate, land, fibre and water do not exist per municipality). The chat says so clearly and names the province according to INE.")


def c22():
    c = Caso("T22", "3", "Nombre popular de una ciudad: «Palma de Mallorca»", "Everyday name of a city: 'Palma de Mallorca'", ["and in Palma de Mallorca?"], "corregido",
             antes="«No te he entendido»: el INE la guarda como «Palma», y el chat no encontraba el nombre con el que todo el mundo la llama.")
    a = desde_base()
    t = a.responder("and in Palma de Mallorca?").texto
    c.ok("It finds Palma, in Baleares", "Palma" in t and "Baleares" in t)
    c.ok("Baleares is not in the independent ranking (it lacks consumption data)", "Baleares" not in [p["provincia"] for p in vi._provincias_con_datos()])
    c.ok("The chat says: 'is not in the ranking because some data is missing'", "is not in the ranking because some data is missing" in t)
    return c.cerrar(t[:420], "El nombre se resuelve, y el chat reconoce que Baleares carece de datos eléctricos peninsulares en vez de inventar una nota.",
                    "The name now resolves, and the chat admits that the Balearic Islands lack mainland electricity data instead of making up a score.")


def c23():
    c = Caso("T23", "3", "Provincia sin datos: «and in Girona?»", "Province without data: 'and in Girona?'", ["and in Girona?"], "limitacion")
    a = desde_base()
    t = a.responder("and in Girona?").texto
    filas = vi.sql("""SELECT COUNT(*) FROM fact_demanda_provincia_dia d JOIN dim_provincia p USING (provincia_key) WHERE p.provincia = 'Girona'""")[0][0]
    c.ok(f"Independent: Girona has {filas} demand rows in the Data Warehouse", filas == 0)
    c.ok("The chat says it cannot compare instead of giving a score", "is not in the ranking" in t and "We don't have this province's electricity consumption" in t)
    return c.cerrar(t[:420], "La fuente de demanda eléctrica reparte por provincias y no incluye Girona. Mejor «no sé» que una nota inventada. Sigue siendo una laguna de datos que hay que decir en la defensa.",
                    "The electricity demand source does not include Girona. 'I don't know' beats an invented score. It is still a data gap to mention in the defence.")


def c24():
    c = Caso("T24", "3", "Prueba masiva: 67 ciudades conocidas", "Bulk test: 67 well-known cities", ["(67 city names)"], "corregido",
             antes="Con 61 ciudades, 7 no se encontraban (Palma de Mallorca, Vitoria, Hospitalet, A Coruña, Las Palmas de Gran Canaria…): el INE guarda «Coruña, A» o «Ejido, El» con el artículo detrás.")
    ciudades = ["Madrid", "Barcelona", "Valencia", "Sevilla", "Zaragoza", "Málaga", "Murcia", "Palma de Mallorca", "Las Palmas de Gran Canaria", "Bilbao", "Alicante",
                "Córdoba", "Valladolid", "Vigo", "Gijón", "Vitoria", "A Coruña", "San Sebastián", "Pamplona", "Santander", "Logroño", "Castellón de la Plana", "Lleida",
                "Girona", "Tarragona", "Oviedo", "Granada", "Albacete", "Badajoz", "Burgos", "León", "Salamanca", "Toledo", "Santa Cruz de Tenerife", "Elche", "Cartagena",
                "Getafe", "Alcalá de Henares", "Móstoles", "Torrejón de Ardoz", "Leganés", "Sabadell", "Terrassa", "Hospitalet", "L'Hospitalet de Llobregat", "Badalona",
                "Donostia", "Gasteiz", "Ourense", "Lugo", "Pontevedra", "Almería", "Cádiz", "Huelva", "Jaén", "Ceuta", "Melilla", "Soria", "Teruel", "Cuenca", "Guadalajara",
                "El Ejido", "La Línea de la Concepción", "Los Barrios", "O Grove", "As Pontes de García Rodríguez", "Las Rozas de Madrid"]
    sin = [x for x in ciudades if sim.buscar_municipio(x)["estado"] != "ok"]
    c.ok(f"{len(ciudades) - len(sin)} of {len(ciudades)} cities found", not sin)
    esperadas = {"Palma de Mallorca": "Baleares", "Las Palmas de Gran Canaria": "Las Palmas", "A Coruña": "A Coruña", "El Ejido": "Almería", "Vitoria": "Álava",
                 "Hospitalet": "Barcelona", "Gijón": "Asturias", "San Sebastián": "Gipuzkoa", "Vigo": "Pontevedra", "Elche": "Alicante", "Cartagena": "Murcia", "Getafe": "Madrid",
                 "La Línea de la Concepción": "Cádiz", "O Grove": "Pontevedra", "Santa Cruz de Tenerife": "Santa Cruz de Tenerife", "Calatayud": "Zaragoza"}
    mal = {k: sim.buscar_municipio(k).get("provincia") for k, v in esperadas.items() if sim.buscar_municipio(k).get("provincia") != v}
    c.ok(f"The assigned province is right in the {len(esperadas)} cities checked by hand", not mal)
    return c.cerrar(f"{len(ciudades) - len(sin)}/{len(ciudades)} resolved. Not found: {sin or 'none'}.", "Al buscar un nombre se prueba también con el artículo al final (A Coruña → «Coruña, A»), y hay 5 alias para nombres populares. Se compara además la provincia con lo que sabemos de geografía.",
                    "A name is also tried with the article moved to the end (A Coruña → 'Coruña, A'), plus 5 aliases for popular names. The assigned province is also checked against known geography.")


def c25():
    c = Caso("T25", "3", "Un lugar que no existe: «and on Mars?»", "A place that does not exist: 'and on Mars?'", ["and on Mars?"])
    a = desde_base()
    t = a.responder("and on Mars?").texto
    c.ok("It invents neither a score nor a province", t.startswith("I didn't understand that."))
    return c.cerrar(t, "Un lugar desconocido no produce una respuesta inventada.", "An unknown place does not produce an invented answer.")


# ----------------------------------------------------------------------------------------- 4. honestidad ante datos que no tenemos
def c26():
    c = Caso("T26", "4", "Riesgo regulatorio: «and the regulatory risk?»", "Regulatory risk: 'and the regulatory risk?'", ["and the regulatory risk?"], "corregido",
             antes="Contestaba con el apartado «Impacto en el entorno» (riesgo ambiental) como si fuera el regulatorio: una respuesta engañosa, porque no hay ningún dato regulatorio.")
    a = desde_base()
    t = a.responder("and the regulatory risk?").texto
    c.ok("It clearly says it has no regulatory-risk data", "have no regulatory risk data" in t)
    c.ok("It does not present the environmental risk as if it were the regulatory one", "It would emit" not in t)
    return c.cerrar(t, "El enunciado pide «zonas con menos riesgo regulatorio o ambiental», pero no hay fuente de datos regulatorios. Responder con otro riesgo parecía una respuesta y no lo era.",
                    "The brief asks for 'zones with less regulatory or environmental risk', but there is no regulatory data source. Answering with a different risk looked like an answer but was not.")


def c27():
    c = Caso("T27", "4", "Capacidad real de la red eléctrica", "Real grid capacity", ["and the capacity of the power grid?"], "corregido",
             antes="Respondía con el porcentaje de consumo y sin avisar de que la capacidad de la red (subestaciones, puntos de conexión) no está en los datos.")
    a = desde_base()
    t = a.responder("and the capacity of the power grid?").texto
    c.ok("It warns that it does not have the real grid capacity", "Something I don't have" in t and "substations" in t)
    c.ok("And it still gives what it does calculate (how much consumption would rise)", "It would use about" in t)
    return c.cerrar(t[:420], "Es la limitación más importante del modelo: «hay energía en la provincia» no significa «hay hueco en la red para conectar 30 MW». Se dice en alto y se separa de lo que sí se mide.",
                    "This is the model's most important limitation: 'the province has energy' does not mean 'the grid can connect 30 MW'. It is said out loud and separated from what is measured.")


def c28():
    c = Caso("T28", "4", "Empleo: «how many jobs would it create?»", "Jobs: 'how many jobs would it create?'", ["how many jobs would it create?"], "corregido",
             antes="«No te he entendido»: el empleo es una variable del enunciado y el chat no sabía ni decir que es un supuesto.")
    a = desde_base()
    t = a.responder("how many jobs would it create?").texto
    c.ok("It gives the assumed figure (90 = 3 per MW x 30 MW) and says it is an assumption", "90 employees" in t and "assumption" in t)
    c.ok("It clarifies that there is no real data per province", "I don't have real data" in t)
    return c.cerrar(t, "No hay datos reales de empleo por provincia; el chat lo reconoce y enseña el supuesto (3 por MW).", "There is no real jobs data per province; the chat admits it and shows the assumption (3 per MW).")


def c29():
    c = Caso("T29", "4", "Limitación: el ranking compensa unos criterios con otros", "Limitation: the ranking trades criteria against each other", ["give me the table"], "limitacion")
    ind = vi.ranking_independiente(30, 1.3, "aire")[:10]
    altos = [p for p, _ in ind if vi.riesgo_energia(vi.economia(**P30, provincia=p)["cuota_pct"]) == "Alto impacto"]
    c.ok(f"The top 10 has {len(altos)} provinces with '{VEREDICTO['Alto impacto']}' on electricity: {', '.join(altos)}", len(altos) > 0)
    return c.cerrar(f"Top 10 con impacto muy alto en electricidad: {', '.join(altos)}.", "TOPSIS es compensatorio: una provincia con muy buena conexión o clima puede subir aunque el CPD pese más del 5 % de su consumo. "
                       "Por eso el chat muestra el semáforo junto a la nota y no solo el puesto. Hay que explicarlo en la defensa.",
                    "TOPSIS is compensatory: a province with very good connectivity or climate can rank high even if the data centre would be over 5% of its consumption. That is why the chat shows the traffic light next to the score.")


# --------------------------------------------------------------------------------------------------- 5. peor / mejor provincia
def c30():
    c = Caso("T30", "5", "«¿Cuál sería la peor provincia para montar un CPD?» (tu pregunta)", "'Which would be the worst province to set up a data centre?' (the user's own question)",
             ["cual seria la peor provincia para montar un cpd"], "corregido", antes="«No te he entendido»: el chat solo sabía recomendar las mejores.")   # entrada en español: es la pregunta original del usuario
    a = ac.Asistente()
    a.saludo()
    t = a.responder("cual seria la peor provincia para montar un cpd").texto
    tam = vi.CFG["simulador"]
    c.ok("A Spanish question gets an English answer", "is the worst province to set up a data center" in t)
    for nombre, mw in [("Small", tam["tamano_pequeno_mw"]), ("Medium", tam["tamano_mediano_mw"]), ("Large", tam["tamano_grande_mw"])]:
        ind = vi.ranking_independiente(mw, vi.CFG["simulador"]["pue_defecto"], "aire")
        peor, nota = ind[-1]
        m = re.search(rf"{nombre} \(about {N} MW\):\*\* score (\d+) out of 100", t)
        c.ok(f"{nombre} ({mw:g} MW): independent = {peor}", peor in t)
        c.cmp(f"{nombre} · score", num(m[2]), nota, tol_abs=0.5, dec=0)
    return c.cerrar(t[:560], "Es la misma función de ranking leída por el final. La peor sale la misma (Teruel) en los tres tamaños; cuanto más grande el CPD, peor nota. Teruel combina poca demanda eléctrica con poco personal cualificado.",
                    "It is the same ranking read from the bottom. The same province (Teruel) is the worst for all three sizes; the bigger the data centre, the lower its score. Teruel combines low electricity demand with few skilled workers.")


def c31():
    c = Caso("T31", "5", "La mejor para uno pequeño y la peor con un CPD en marcha", "Best for a small one, and worst once a data centre is described",
             ["which is the best province for a small one?", "and the worst one?"])
    a = ac.Asistente()
    a.saludo()
    t1 = a.responder("which is the best province for a small one?").texto
    ind = vi.ranking_independiente(vi.CFG["simulador"]["tamano_pequeno_mw"], vi.CFG["simulador"]["pue_defecto"], "aire")
    c.ok(f"Best for a small data center: {ind[0][0]}", ind[0][0] in t1)
    b = desde_base()
    previo = b.resultado
    t2 = b.responder("and the worst one?").texto
    ind2 = vi.ranking_independiente(30, 1.3, "aire")
    c.ok(f"Worst with the 30 MW data center of the conversation: {ind2[-1][0]}", ind2[-1][0] in t2)
    c.ok("The recommendation in progress does not change", b.resultado is previo)
    return c.cerrar(t1[:230] + " … " + t2[:230], "Sin tamaño usa el que el usuario ya describió; con un tamaño nuevo, uno de referencia. Ninguna de las dos preguntas altera la conversación.",
                    "With no size it uses the data centre already described; with a new size, a reference one. Neither question alters the conversation.")


def c32():
    c = Caso("T32", "5", "«En el peor caso, ¿saldría rentable?» no es la pregunta de la peor provincia",
             "'In the worst case, would it pay off?' is not the worst-province question",
             ["in the worst case, would it pay off?", "en el peor caso, ¿saldría rentable?"])         # la misma pregunta en inglés y en español
    a = desde_base()
    t = a.responder("in the worst case, would it pay off?").texto
    t_es = a.responder("en el peor caso, ¿saldría rentable?").texto
    for idioma, x in (("English", t), ("Spanish", t_es)):
        c.ok(f"{idioma} phrasing: it answers about profitability, not about provinces", "**Profitability**" in x and "the worst one is" not in x and "is the worst province" not in x)
    return c.cerrar(t[:300], "Las palabras «worst» y «peor» aparecen en las dos frases con sentidos distintos; el chat distingue «peor caso» de «peor provincia», en inglés y en español.",
                    "The words 'worst' and 'peor' appear in both sentences with different meanings; the chat tells 'worst case' from 'worst province', in English and in Spanish.")


# ------------------------------------------------------------------------------------------------ 6. la web de Streamlit (simulador y datos)
def _web(vista: str = None):
    """La web real arrancada con Streamlit AppTest (sin navegador), opcionalmente ya en una vista."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180).run()
    if vista:
        at.sidebar.radio[0].set_value(vista).run()
    return at


def c33():
    c = Caso("T33", "6", "Simulador web: ranking y cifras de una provincia", "Web simulator: ranking and one province's figures", ["(simulator with 20 MW, evaporative cooling, PUE 1.4)"])
    at = _web("🧪 Data center simulator")
    c.ok("The view loads without exceptions", not at.exception)
    top = [m.value for m in at.metric if m.label.endswith(" province")]                                   # «1st province», «2nd province», «3rd province»
    ind = vi.ranking_independiente(20, 1.4, "evaporativa")
    c.ok(f"Web top 3 {top} = independent {[p for p, _ in ind[:3]]}", top == [p for p, _ in ind[:3]])
    notas = [num(r[1]) for el in list(at.caption) + list(at.markdown) if (r := re.fullmatch(r"score ([\d.,]+) out of 100", el.value.strip()))][:3]   # pie de cada tarjeta del top 3
    c.ok("The 3 scores of the top 3 can be read", len(notas) == 3)
    for i, n in enumerate(notas):
        c.cmp(f"{ind[i][0]} · score", n, ind[i][1], tol_abs=0.06)
    e = vi.economia(20, 1.4, "Barcelona", "evaporativa", 200e6, 60, 15)
    mc = vi.monte_carlo(20, 1.4, "Barcelona", "evaporativa", 200e6, 60, 15, n=20000)
    m = {x.label: x.value for x in at.metric}
    c.cmp("Barcelona · annual consumption (GWh)", num(re.search(r"([\d.,]+) GWh", m["Annual consumption"])[1]), e["consumo_mwh"] / 1000, tol_abs=0.6)
    c.cmp("Barcelona · share of demand (%)", num(re.match(r"[\d.,]+", m["Share of demand"])[0]), e["cuota_pct"], tol_abs=0.06, dec=2)
    c.cmp("Barcelona · water (L/day)", num(re.search(r"([\d,]+) L/day", m["Water"])[1]), e["litros_dia"], tol_rel=0.001, dec=0)
    c.cmp("Barcelona · median ROI (%)", num(re.match(r"-?[\d.,]+", m["Median ROI"])[0]), 100 * mc["roi_p50"], tol_abs=3, dec=0)
    return c.cerrar(f"Ranking {top}. Barcelona: {m['Annual consumption']}, {m['Share of demand']}, {m['Water']}, median ROI {m['Median ROI']}.",
                    "La web del simulador y el chat usan el mismo motor y dan el mismo ranking; aquí se comprueba además con el cálculo independiente (consumo 198,2 GWh, 0,62 % de la demanda, 691.200 L/día).",
                    "The simulator page and the chat share one engine and give the same ranking; here it is also checked against the independent calculation (198.2 GWh, 0.62% of demand, 691,200 L/day).")


def c34():
    c = Caso("T34", "6", "Explorador de datos: indicadores de Energía e Inicio", "Data explorer: Energy and Home indicators", ["(Data and analysis → Energy)"])
    at = _web("🗄️ Data and analysis (team)")
    c.ok("The Home view loads without exceptions", not at.exception)
    muni = num(next(m.value for m in at.metric if m.label.startswith("Municipalities")))
    c.cmp("Municipalities in the INE master table (Home)", muni, vi.sql("SELECT COUNT(*) FROM dim_municipio")[0][0], tol_abs=0, dec=0)
    at.sidebar.selectbox[0].set_value("⚡ Energy").run()
    c.ok("The Energy section loads without exceptions", not at.exception)
    m = {x.label: x.value for x in at.metric}
    media, mx, mn, atip = vi.sql("""SELECT AVG(demanda_electrica_mw), MAX(demanda_electrica_mw), MIN(demanda_electrica_mw),
                                    SUM(CASE WHEN outlier_demanda_electrica THEN 1 ELSE 0 END) FROM fact_energia_horaria""")[0]
    c.cmp("Mean demand (MW)", num(m["Mean"]), media, tol_abs=0.06)
    c.cmp("Maximum demand (MW)", num(m["Maximum"]), mx, tol_abs=0.06)
    c.cmp("Minimum demand (MW)", num(m["Minimum"]), mn, tol_abs=0.06)
    c.cmp("Hours flagged as outliers", num(m["Hours flagged as outliers"]), atip, tol_abs=0, dec=0)
    return c.cerrar(f"Mean {m['Mean']} MW · maximum {m['Maximum']} · minimum {m['Minimum']} · outliers {m['Hours flagged as outliers']}.",
                    "Los indicadores del explorador se recalculan con SQL directamente sobre la tabla de hechos horaria del Data Warehouse (52.608 horas) y coinciden al decimal. Los outliers se marcan, no se borran (decisión de la fase de limpieza).",
                    "The explorer's indicators are recomputed with SQL straight on the warehouse's hourly fact table (52,608 hours) and match to the decimal. Outliers are flagged, not deleted (a cleaning-phase decision).")


CASOS = [c01, c02, c03, c04, c05, c06, c07, c08, c09, c10, c11, c12, c13, c14, c15, c16, c17, c18, c19, c20, c21, c22, c23, c24, c25, c26, c27, c28, c29, c30, c31, c32, c33, c34]


def ejecutar_todos() -> list[dict]:
    """Ejecuta los casos (cada uno con su propia conversación) y devuelve la lista de resultados."""
    return [f() for f in CASOS]


if __name__ == "__main__":
    res = ejecutar_todos()
    from collections import Counter
    for r in res:
        marca = {"correcto": "OK ", "limitacion": "LIM", "corregido": "FIX", "fallo": "!!!"}[r["estado"]]
        malas = [x["texto"] for x in r["comprobaciones"] if not x["ok"]]
        print(f"[{marca}] {r['id']} {r['titulo']}" + (f"\n        FALLA: {malas}" if malas else ""))
    print("\nResumen:", dict(Counter(r["estado"] for r in res)), "| comprobaciones:", sum(len(x["comprobaciones"]) for x in res))
