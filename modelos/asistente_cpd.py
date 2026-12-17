"""
Fase 5 · Paso 6b - Asistente conversacional (chatbot) del simulador de CPD.

Qué hace : mantiene una conversación (en inglés o en español, a elegir con `Asistente(idioma="en"|"es")`) que PREGUNTA LO MÍNIMO (potencia TI, refrigeración, PUE, inversión),
           admite varios datos en una sola frase («a 30 MW data center with air cooling and PUE 1.3»), completa lo que no
           sepas con supuestos declarados y recomienda provincias con `simulador.simular`. Después contesta preguntas de
           seguimiento (agua, ROI, energía, demanda a 10 años, riesgo ambiental...), detalla una provincia o municipio y
           recalcula si cambias algún dato («and with air cooling»).
           ENTIENDE inglés y español: las expresiones regulares y las listas de palabras clave llevan las dos lenguas, y los números se
           leen en formato inglés (1,500.75) o español (1.500,75). Las respuestas salen en el idioma elegido (por defecto, inglés): cada texto
           lleva sus dos versiones con `T(inglés, español)` y el idioma activo se fija con `simulador.en_idioma` dentro de `responder`.
           Es un asistente de REGLAS (expresiones regulares + palabras clave): no usa ningún modelo de lenguaje ni claves de API,
           así que cada respuesta sale de las fórmulas del proyecto y se puede justificar.
Entrada  : texto del usuario (`Asistente.responder`); datos de modelos/simulador.py
Salida   : `Respuesta` (texto en Markdown + tabla opcional). La interfaz Streamlit está en app/chat_cpd.py.
Probar   : .venv\\Scripts\\python.exe modelos/asistente_cpd.py      (conversación de ejemplo en la consola)
Requiere : pandas, numpy, pyarrow
"""
import re
from dataclasses import dataclass, field

import pandas as pd

import formulas_cpd as f
import ranking_multicriterio as rk
import simulador as sim
from simulador import (IDIOMA_POR_DEFECTO, IDIOMAS, T, criterio, criterios_llanos, en_idioma, es, eur_llano, limpio, normalizar, pct,
                       precio_llano, refrig_frase, riesgo, veredicto_llano)

PREGUNTAS = {
    "potencia_ti_mw": "How much **power** will the data center have? It is what its servers and equipment consume, in megawatts (MW). "
                      "For reference: small, 1 to 5 MW; medium, 10 to 30 MW; very large, 50 MW or more.",
    "refrigeracion": "How will you **cool** it? It can be `air` (uses the outside air and hardly any water), `adiabatic` (air with "
                     "a little water), `evaporative` (water towers: uses a lot) or `immersion` (the equipment is submerged in a liquid).",
    "pue": "What **energy efficiency** are you aiming for? It is measured with the *PUE*: how much energy the whole building uses for every unit "
           "the servers use (1.0 would be perfect and 1.4 is typical). If you don't know, write *I don't know* and I'll use 1.4.",
    "inversion_eur": "How much money do you plan to **invest** at the start, in millions of euros? If you don't know, write *I don't know* and I'll "
                     "work it out at {por_mw} million for each MW.",
}
PREGUNTAS_ES = {
    "potencia_ti_mw": "¿Qué **potencia** tendrá el centro de datos? Es lo que consumen sus servidores y equipos, en megavatios (MW). "
                      "Como referencia: pequeño, de 1 a 5 MW; mediano, de 10 a 30 MW; muy grande, 50 MW o más.",
    "refrigeracion": "¿Cómo lo vas a **refrigerar**? Puede ser por `aire` (usa el aire exterior y casi nada de agua), `adiabática` (aire con "
                     "un poco de agua), `evaporativa` (torres de agua: gasta mucha) o `inmersión` (los equipos van sumergidos en un líquido).",
    "pue": "¿Qué **eficiencia energética** quieres conseguir? Se mide con el *PUE*: cuánta energía gasta todo el edificio por cada unidad que "
           "gastan los servidores (1,0 sería perfecto y 1,4 es lo habitual). Si no lo sabes, escribe *no lo sé* y usaré 1,4.",
    "inversion_eur": "¿Cuánto dinero piensas **invertir** al principio, en millones de euros? Si no lo sabes, escribe *no lo sé* y lo "
                     "calcularé a {por_mw} millones por cada MW.",
}
EMOJI = {"ok": "🟢", "atencion": "🟡", "alto": "🔴", "info": "🔵", "sin dato": "⚪"}
TEMAS = {  # tema -> posición de la pregunta dentro de `simulador.respuestas`
    "ranking": 0, "impacto": 1, "energia": 2, "agua": 3, "futuro": 4, "coste": 5, "roi": 6, "ambiental": 7}
TITULO_ES = {0: "Posición en el ranking", 1: "Qué usaría", 2: "Electricidad", 3: "Agua", 4: "Electricidad en los próximos 10 años",
             5: "Cuánto costaría mantenerlo", 6: "¿Saldría rentable?", 7: "Impacto en el entorno"}
TITULO = {0: "Ranking position", 1: "What it would use", 2: "Electricity", 3: "Water", 4: "Electricity over the next 10 years",
          5: "How much it would cost to run", 6: "Would it pay off?", 7: "Impact on the surroundings"}   # títulos cortos de las 8 respuestas
MEDALLAS = ["🥇", "🥈", "🥉"]
TITULO_MULTI = {"energia": "Electricity", "impacto": "What it would use", "agua": "Water", "roi": "Profitability",
                "coste": "How much it would cost to run", "futuro": "Electricity over the next 10 years", "ambiental": "Impact on the surroundings"}
TITULO_MULTI_ES = {"energia": "Electricidad", "impacto": "Qué usaría", "agua": "Agua", "roi": "Rentabilidad", "coste": "Cuánto costaría mantenerlo",
                   "futuro": "Electricidad en los próximos 10 años", "ambiental": "Impacto en el entorno"}
NOM_TAMANO = {"pequeno": "small", "mediano": "medium", "grande": "large"}          # tamaño de referencia -> palabra que se muestra
NOM_TAMANO_ES = {"pequeno": "pequeño", "mediano": "mediano", "grande": "grande"}
SALUDO = ("Hi! I'll help you decide **in which province of Spain it makes sense to build a data center**. I'll ask you a few "
          "questions and tell you where it fits best, how much electricity and water it would use, how much it would cost and whether it would pay off.\n\n")
SALUDO_ES = ("¡Hola! Te ayudaré a decidir **en qué provincia de España tiene sentido construir un centro de datos**. Te haré unas preguntas y te diré "
             "dónde encaja mejor, cuánta electricidad y agua usaría, cuánto costaría y si saldría rentable.\n\n")


def _d(en: dict, es_: dict, k):
    """Valor `k` del diccionario del idioma activo (para los textos fijos de arriba)."""
    return (es_ if sim.idioma_actual() == "es" else en)[k]


def titulo(i: int) -> str:
    """Título corto en negrita de la respuesta nº i (sin doble signo de puntuación si ya acaba en «?»)."""
    t = _d(TITULO, TITULO_ES, i)
    return f"**{t}**" if t.endswith("?") else f"**{t}.**"


@dataclass
class Respuesta:
    """Lo que devuelve el asistente: texto en Markdown y, si procede, una tabla para mostrar debajo."""
    texto: str
    tabla: pd.DataFrame | None = None


# ----------------------------------------------------------------------------------------- lectura del texto
def a_numero(s: str, solo_decimal: bool = False) -> float:
    """Lee un número en formato inglés O español. Regla: un separador seguido de EXACTAMENTE 3 cifras (y solo cifras detrás) es de miles,
    si no es la coma/punto decimal; si aparecen los dos signos, el último es el decimal.
    '1.3' y '1,3' -> 1.3; '1,500' y '1.500' -> 1500; '2,500.75' y '2.500,75' -> 2500.75; '0.500' -> 0.5.
    `solo_decimal=True` (PUE) nunca interpreta el separador como de miles."""
    s = s.strip().replace(" ", "")
    signo = -1.0 if s.startswith("-") else 1.0
    s = s.lstrip("+-")
    if not re.fullmatch(r"\d+(?:[.,]\d+)*", s):                      # forma rara: se lee lo primero que parezca un número
        m = re.match(r"\d+(?:[.,]\d+)?", s)
        if not m:
            raise ValueError(f"no es un número: {s!r}")
        s = m.group(0)
    if "." in s and "," in s:                                         # los dos signos: el último es el decimal
        dec = "." if s.rfind(".") > s.rfind(",") else ","
        s = s.replace("," if dec == "." else ".", "").replace(dec, ".")
    elif "." in s or "," in s:
        sep = "." if "." in s else ","
        if not solo_decimal and re.fullmatch(r"[1-9]\d{0,2}(?:" + re.escape(sep) + r"\d{3})+", s):
            s = s.replace(sep, "")                                    # separador de miles
        else:
            partes = s.replace(",", ".").split(".")
            s = partes[0] + "." + partes[1]                           # decimal (si hubiera varios signos, se queda con el primero)
    return signo * float(s)


NUM = r"((?<!\w)-?\d+(?:[.,]\d+)*)"          # admite signo menos (si no, «-5 MW» se leería como 5 MW)
PATRON_POTENCIA = re.compile(NUM + r"[\s-]*(gw|mw|kw|megavatios?|megawatios?|megawatts?|gigawatts?|gigavatios?|kilowatts?|kilovatios?)\b", re.I)
PATRON_PUE = re.compile(r"\b(?:pue|eficiencia(?: energ[eé]tica)?|efficiency|effectiveness)\D{0,15}?(\d+(?:[.,]\d+)?)", re.I)
UNIDAD_INVERSION = (r"mil millones|billions?|bn\b|b€|millones|millon|millions?|mln\b|mn\b|m\s*€|m\s*euros?\b|meur|mm\b|mill\b|"
                    r"thousand|k\s*€|k\s*euros?\b|mil euros|€")
PATRON_INVERSION = re.compile(NUM + r"[\s-]*(" + UNIDAD_INVERSION + r")", re.I)
PATRON_INVERSION_EUR = re.compile(r"(?:€|\beur\b)\s*" + NUM + r"\s*(billion|bn|b|million|mn|mm|mln|m|thousand|k)?(?![a-z])", re.I)   # «€300M», «€1.5bn»
PATRON_PERSONAL = re.compile(NUM + r"[\s-]*(?:empleados|trabajadores|personas|personal|(?:employees?|workers?|staff|people|persons|jobs)\b)"
                             r"|(?:personal|staff|headcount)\D{0,10}?(\d+)", re.I)
PATRON_VIDA = re.compile(r"vida(?: [uú]til)?\D{0,12}?(\d+)|(\d+)\s*años de vida"                                        # «vida útil de 15 años»
                         r"|\b(?:lifetime|life ?span|(?:useful|service|operating|design|working) life)\D{0,12}?(\d+)"   # «lifetime of 15 years»
                         r"|\blife\s*(?:of|span of|:|=)\s*(\d+)"                                                        # «life of 15 years»
                         r"|(\d+)[\s-]*years?[\s-]*(?:of\s+)?(?:(?:useful|service|operating|design|working)[\s-]+)?(?:life|lifetime|lifespan)\b",
                         re.I)                                                                                          # «15-year lifetime»
PATRON_TRAFICO = re.compile(NUM + r"[\s-]*(gbps|gb/s|gbit/s|gbits?|gigabits?(?:\s*(?:per second|/\s*s|por segundo))?|"
                                  r"tbps|tb/s|tbit/s|terabits?(?:\s*(?:per second|/\s*s|por segundo))?)", re.I)
PATRON_RENOVABLE = re.compile(NUM + r"\s*(?:%|percent|per cent|por ciento)\s*(?:de\s*|of\s*)?"
                              r"(?:(?:the\s+)?(?:energ[ií]a|energy|electricity|power)\s*(?:de\s*|from\s*)?)?(?:renovable|renewable|green|verde)"
                              r"|(?:renovable|renewable|green)\w*\D{0,15}?(\d+(?:[.,]\d+)?)\s*(?:%|percent|per cent)", re.I)
PATRON_PRECIO = re.compile(r"(?:precio|escenario|price|scenario)\D{0,25}?\b(alto|bajo|base|high|low)\b"                  # «price scenario high», «precio alto»
                           r"|\b(high|low|base|medium|average|normal)\b(?:\W+\w+){0,2}?\W+(?:price|prices|tariff|scenario)\b"   # «a high energy price»
                           r"|\b(expensive|cheap)\s+(?:electricity|energy|power)\b", re.I)
NIVEL_PRECIO = {"alto": "alto", "bajo": "bajo", "base": "base", "high": "alto", "low": "bajo", "medium": "base", "average": "base",
                "normal": "base", "expensive": "alto", "cheap": "bajo"}           # palabra del usuario -> código interno del escenario
REFRIGERACION_CLAVES = [("inmersion", ("inmersi", "liquid", "líquid", "immers", "submerg", "sumerg")), ("adiabatica", ("adiab",)),
                        ("evaporativa", ("evaporativ", "torres", "towers")), ("aire", ("aire", "free cooling", "freecooling"))]
PATRON_AIRE = re.compile(r"\bair\b")                                             # «air» como palabra suelta (no «fair», «repair»...), sobre texto normalizado


CIFRAS = {"dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "doce": 12, "quince": 15,
          "veinte": 20, "veinticinco": 25, "treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80,
          "noventa": 90, "cien": 100, "doscientos": 200, "trescientos": 300, "quinientos": 500}
CIFRAS_EN = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
             "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
             "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100}
_UNID_EN = "one|two|three|four|five|six|seven|eight|nine"
_ADOL_EN = "ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
_DEC_EN = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
_M100_EN = rf"(?:(?:{_DEC_EN})(?:[- ](?:{_UNID_EN}))?|{_ADOL_EN}|{_UNID_EN})"                                       # 1-99: «seven», «fifteen», «twenty-five»
NUMERO_EN = rf"(?:(?:(?:{_UNID_EN}|a)[- ])?hundred(?:[- ](?:and[- ])?{_M100_EN})?|{_M100_EN})"                       # + «two hundred», «one hundred twenty»
# una cifra escrita con letras solo se convierte si le sigue una unidad (así «a small one, 5 MW» no se toca) o un «%»
_UNIDADES_CIFRA = (r"mw|megavatios?|megawatios?|megawatts?|gigawatts?|kilowatts?|gw|kw|millones|mil millones|millions?|billions?|gbps|gigabits?|tbps|"
                   r"empleados|trabajadores|employees?|workers?|staff|people|jobs|a[nñ]os|years?")
_SIGUE_UNIDAD = r"\s*(?:%|percent\b|per cent\b|por ciento\b)|[\s-]+(?:" + _UNIDADES_CIFRA + r")\b"
PATRON_CIFRA_EN_LETRAS = re.compile(r"\b(" + "|".join(CIFRAS) + r")\b(?=" + _SIGUE_UNIDAD + ")", re.I)
PATRON_CIFRA_EN_INGLES = re.compile(r"\b(" + NUMERO_EN + r")\b(?=" + _SIGUE_UNIDAD + ")", re.I)


def _palabras_a_cifra(s: str) -> int:
    """'twenty-five' -> 25; 'two hundred' -> 200; 'a hundred' -> 100; 'one hundred twenty' -> 120."""
    total = 0
    for w in re.split(r"[- ]", s.lower()):
        if w in ("and", "a"):
            continue
        total = (total or 1) * 100 if w == "hundred" else total + CIFRAS_EN[w]
    return total


def _cifras_en_letras(texto: str) -> str:
    """Pasa a dígitos las cifras escritas con letras que van seguidas de una unidad: «treinta megavatios», «thirty megawatts», «two hundred million»."""
    t = PATRON_CIFRA_EN_LETRAS.sub(lambda m: str(CIFRAS[m.group(1).lower()]), texto)
    t = PATRON_CIFRA_EN_INGLES.sub(lambda m: str(_palabras_a_cifra(m.group(1))), t)
    return re.sub(r"\ba\s+(million|billion)\b", r"1 \1", t, flags=re.I)


def _cifra_suelta(t: str) -> float | None:
    """Respuesta desnuda escrita con letras («thirty», «treinta»): su valor, o None si el texto no es solo una cifra."""
    m = re.fullmatch(r"\s*(" + "|".join(CIFRAS) + "|" + NUMERO_EN + r")\s*[.!]?\s*", t, re.I)
    if not m:
        return None
    w = m.group(1).lower()
    return float(CIFRAS[w]) if w in CIFRAS else float(_palabras_a_cifra(w))


def _a_euros(v: float, unidad: str) -> float:
    """Importe en euros según la unidad escrita: '300 millones' -> 3e8; '1.5 billion' -> 1.5e9; '250 thousand' -> 2.5e5; '300 €' -> 3e8 (se pregunta en millones)."""
    u = re.sub(r"\s+", "", unidad.lower())
    if u in ("milmillones", "billion", "billions", "bn", "b€", "b"):
        return v * 1e9
    if u in ("thousand", "k€", "keuro", "keuros", "mileuros", "k"):
        return v * 1e3
    if u in ("€", ""):
        return v if v >= 1e5 else v * 1e6
    return v * 1e6


def extraer(texto: str, esperando: str | None = None) -> dict:
    """Saca del texto libre (inglés o español) los datos del CPD que se reconozcan. `esperando` = la pregunta pendiente: permite entender
    respuestas desnudas («20», «1,3», «200»). Entiende también «thirty megawatts» / «treinta megavatios» (las cifras escritas con letras)."""
    d, t = {}, _cifras_en_letras(texto.strip())
    if m := PATRON_POTENCIA.search(t):
        v, u = a_numero(m.group(1)), m.group(2).lower()
        d["potencia_ti_mw"] = v * 1000 if u[0] == "g" else (v / 1000 if u[0] == "k" else v)
    if m := PATRON_PUE.search(t):
        d["pue"] = a_numero(m.group(1), solo_decimal=True)
    tn = normalizar(t)
    for clave, palabras in REFRIGERACION_CLAVES:
        if any(normalizar(p) in tn for p in palabras) or (clave == "aire" and PATRON_AIRE.search(tn)):
            d["refrigeracion"] = clave
            break
    if m := PATRON_INVERSION.search(t):
        d["inversion_eur"] = _a_euros(a_numero(m.group(1)), m.group(2))
    elif m := PATRON_INVERSION_EUR.search(t):
        d["inversion_eur"] = _a_euros(a_numero(m.group(1)), m.group(2) or "")
    if m := PATRON_PERSONAL.search(t):
        d["personal"] = int(a_numero(m.group(1) or m.group(2)))
    if m := PATRON_VIDA.search(t):
        d["vida_util_anios"] = int(next(g for g in m.groups() if g))
    if m := PATRON_TRAFICO.search(t):
        d["trafico_pico_gbps"] = a_numero(m.group(1)) * (1000 if m.group(2).lower().startswith("t") else 1)
    if m := PATRON_RENOVABLE.search(t):
        d["renovable_pct"] = a_numero(m.group(1) or m.group(2))
    if m := PATRON_PRECIO.search(t):
        d["escenario_precio"] = NIVEL_PRECIO[next(g for g in m.groups() if g).lower()]
    # respuesta desnuda a la pregunta pendiente (la refrigeración no es un número: no se acepta «20» como tipo de refrigeración)
    if esperando and esperando != "refrigeracion" and esperando not in d:
        v = None
        if m := re.fullmatch(r"\s*" + NUM + r"\s*[.!]?\s*", t):
            v = a_numero(m.group(1), solo_decimal=esperando == "pue")
        elif (w := _cifra_suelta(t)) is not None:
            v = w
        if v is not None:
            d[esperando] = v * 1e6 if esperando == "inversion_eur" else v
    return d


def validar(clave: str, valor: float | str) -> str | None:
    """Mensaje de error si un dato suelto no es válido (se comprueba nada más leerlo); None si está bien."""
    c = f.cargar_config()["simulador"]
    if clave == "potencia_ti_mw" and not c["potencia_minima_mw"] <= valor <= c["potencia_maxima_mw"]:
        return T(f"The power must be between {limpio(c['potencia_minima_mw'])} and {limpio(c['potencia_maxima_mw'], 0)} MW.",
                 f"La potencia debe estar entre {limpio(c['potencia_minima_mw'])} y {limpio(c['potencia_maxima_mw'], 0)} MW.")
    if clave == "pue" and not c["pue_minimo"] <= valor <= c["pue_maximo"]:
        return T(f"The efficiency (PUE) must be between {limpio(c['pue_minimo'])} and {limpio(c['pue_maximo'])}.",
                 f"La eficiencia (PUE) debe estar entre {limpio(c['pue_minimo'])} y {limpio(c['pue_maximo'])}.")
    if clave == "inversion_eur" and valor <= 0:
        return T("The investment must be greater than zero.", "La inversión debe ser mayor que cero.")
    if clave == "renovable_pct" and not 0 <= valor <= 100:
        return T("The percentage of renewable energy must be between 0 and 100.", "El porcentaje de energía renovable debe estar entre 0 y 100.")
    if clave == "personal" and valor < 1:
        return T("The number of employees must be at least 1.", "El número de empleados debe ser al menos 1.")
    if clave == "vida_util_anios" and not c["vida_minima_anios"] <= valor <= c["vida_maxima_anios"]:
        return T(f"The useful life must be between {limpio(c['vida_minima_anios'], 0)} and {limpio(c['vida_maxima_anios'], 0)} years.",
                 f"La vida útil debe estar entre {limpio(c['vida_minima_anios'], 0)} y {limpio(c['vida_maxima_anios'], 0)} años.")
    if clave == "trafico_pico_gbps" and valor <= 0:
        return T("The traffic must be greater than zero.", "El tráfico debe ser mayor que cero.")
    return None


def motivos_pesos(entrada: dict) -> list[str]:
    """Por qué los pesos del ranking no son los de partida, dicho en lenguaje corriente (mismas reglas que `ranking_multicriterio.ajustar_pesos`).
    Cada motivo va sin verbo para encajar en «For your case, I gave ...»."""
    aj = f.cargar_config()["ranking"]["ajustes"]
    m = []
    mult = aj.get(f"agua_{entrada['refrigeracion']}", 1.0)
    refri = refrig_frase(entrada["refrigeracion"])
    if mult > 1.0:
        m.append(T(f"water more importance because {refri} uses a lot of it", f"más importancia al agua porque la {refri} gasta mucha"))
    elif mult < 1.0:
        m.append(T(f"water less importance because {refri} uses very little", f"menos importancia al agua porque la {refri} gasta muy poca"))
    if entrada["pue"] < aj["clima_si_pue_menor_de"]:
        m.append(T("climate more importance because you are aiming for a very high efficiency and cold weather helps",
                   "más importancia al clima porque buscas una eficiencia muy alta y el clima frío ayuda"))
    if entrada["potencia_ti_mw"] > aj["energia_si_potencia_mayor_de_mw"]:
        m.append(T("electricity more importance because the power is large", "más importancia a la electricidad porque la potencia es grande"))
    if entrada.get("trafico_pico_gbps", 0) > aj["conectividad_si_trafico_pico_gbps_mayor_de"]:
        m.append(T("the internet connection more importance because there will be a lot of traffic",
                   "más importancia a la conexión a internet porque habrá mucho tráfico"))
    return m


def frase_dato(clave: str, v) -> str:
    """Un dato del CPD dicho en lenguaje corriente: ('pue', 1.3) -> 'efficiency (PUE) of 1.3'."""
    if clave == "potencia_ti_mw":
        return T(f"{limpio(v)} MW of power", f"{limpio(v)} MW de potencia")
    if clave == "refrigeracion":
        return refrig_frase(v)
    if clave == "pue":
        return T(f"efficiency (PUE) of {limpio(v, 2)}", f"eficiencia (PUE) de {limpio(v, 2)}")
    if clave == "inversion_eur":
        return T(f"investment of {eur_llano(v)}", f"inversión de {eur_llano(v)}")
    if clave == "personal":
        return T(f"{int(v)} employees", f"{int(v)} empleados")
    if clave == "vida_util_anios":
        return T(f"useful life of {int(v)} years", f"vida útil de {int(v)} años")
    if clave == "trafico_pico_gbps":
        return T(f"{limpio(v, 0)} Gbps of internet traffic at peak hours", f"{limpio(v, 0)} Gbps de tráfico de internet en horas punta")
    if clave == "renovable_pct":
        return T(f"{limpio(v, 0)}% renewable energy", f"{limpio(v, 0)} % de energía renovable")
    if clave == "escenario_precio":
        return T(f"{precio_llano(v)} electricity price", f"precio de la electricidad {precio_llano(v)}")
    return f"{clave.replace('_', ' ')}: {v}"


# Intenciones de la conversación (se aplican sobre el texto NORMALIZADO: minúsculas, sin acentos ni signos; «don't» queda como «don t»)
RE_REINICIAR = (r"\b(reiniciar|empezar de nuevo|nuevo cpd|otro cpd|desde cero|restart|reset|start again|start over|start from scratch|from scratch|"
                r"(?:new|another) data ?cent(?:er|re))\b")
RE_DESPEDIDA = r"\b(adios|hasta luego|gracias|chao|bye|goodbye|good bye|thanks|thank you|thx|cheers|see you)\b"
RE_AYUDA = (r"\b(ayuda|que puedes hacer|como funciona|help|what can you do|what do you do|how does it work|how do you work|how does this work|"
            r"how to use)\b")
RE_SALUDO = r"(hola|buenas|buenos dias|buenas tardes|hey|ey|hello|hi|hi there|hello there|hey there|good morning|good afternoon|good evening|howdy|greetings)\W*"
RE_NO_SE = (r"no lo se|no tengo idea|no se|ni idea|ns|i don t know|i dont know|don ?t know|do not know|dunno|idk|no idea|not sure|no clue|unknown")    # «no sé» / «I don't know»
RE_NO_SE_O_DEFECTO = r"\b(" + RE_NO_SE + r"|por defecto|lo que sea|default|defaults|by default|whatever|you decide|you choose|skip)\b"
RE_NO_SE_SOLO = r"\b(" + RE_NO_SE + r")\b"
RE_EXTREMO = (r"\b(peor|peores|mejor|mejores|worst|best|least (?:suitable|suited|appropriate|adequate|viable|recommended|fit)|"
              r"most (?:suitable|suited|appropriate|adequate|viable|recommended))\b")
RE_EXTREMO_NO = (r"(?:peor|peores|mejor|mejores|worst|best)(?:es)? (?:caso|escenario|resultado|case|scenario|outcome)|casos? malos?|"
                 r"(?:worst|best)case")
RE_LUGARES = (r"\b(provincias?|zonas?|lugares?|sitios?|ubicaci\w+|donde|region\w*|provinces?|zones?|areas?|places?|locations?|spots?|sites?|"
              r"where|regions?)\b")
RE_REGULATORIO = r"regulat|licencia|permiso|normativ|burocra|licens|permit|bureaucra|red tape|compliance|\blegal\b|\blaws?\b"
RE_EMPLEO = (r"emplead|empleo|puestos de trabajo|trabajadores|\bjobs?\b|employ|\bworkers\b|\bstaff|headcount|\bhires?\b|\bhiring\b|"
             r"how many people")
RE_CAPACIDAD = r"capacidad|subestaci|punto de conexion|red electrica|capacity|substation|connection point|\bgrid\b|power grid"
RE_LUGAR_PALABRA = r"\b(municipio|pueblo|ciudad|localidad|municipality|town|city|village)\b"


# ------------------------------------------------------------------------------------------------ asistente
@dataclass
class Asistente:
    """Estado de una conversación. `responder(texto)` devuelve la siguiente respuesta, en el idioma `idioma` ('en' o 'es')."""
    idioma: str = IDIOMA_POR_DEFECTO                  # idioma de las respuestas; la entrada se entiende siempre en los dos
    datos: dict = field(default_factory=dict)         # lo que el usuario ha dicho del CPD
    esperando: str | None = None                      # pregunta pendiente
    saltadas: set = field(default_factory=set)        # preguntas contestadas con «no sé»
    resultado: dict | None = None                     # última simulación
    foco: str | None = None                           # provincia de la que se habla
    _cache: dict = field(default_factory=dict)
    _tras_extremo: bool = False                       # el último mensaje fue una respuesta de «peor/mejor provincia» (admite «¿y la mejor?»)

    def __post_init__(self):
        if self.idioma not in IDIOMAS:
            raise ValueError(f"idioma desconocido: {self.idioma!r} (usa 'en' o 'es')")

    # -- entrada principal
    def saludo(self) -> Respuesta:
        with en_idioma(self.idioma):
            return Respuesta(T(SALUDO, SALUDO_ES) + self._pregunta("potencia_ti_mw"))

    def responder(self, texto: str) -> Respuesta:
        """Contesta al mensaje. Si el usuario menciona un dato que el cálculo no usa (Tier, racks, latencia...) lo dice en voz alta
        en vez de ignorarlo en silencio."""
        with en_idioma(self.idioma):                                                         # todos los textos salen en el idioma elegido
            r = self._responder(texto)
            aviso = self._aviso_no_modelado(normalizar(texto))
            no_entendi = self._no_entendi()
            if aviso and r.texto.startswith(no_entendi):
                r = Respuesta(r.texto.removeprefix(no_entendi), r.tabla)                       # el aviso ya explica por qué
            return Respuesta(aviso + r.texto, r.tabla) if aviso else r

    @staticmethod
    def _no_entendi() -> str:
        return T("I didn't understand that answer. ", "No he entendido esa respuesta. ")

    @staticmethod
    def _aviso_no_modelado(t: str) -> str:
        """Frase de aviso con los datos mencionados que NO entran en el cálculo (limitaciones reconocidas del modelo)."""
        no_usados = [(T("the Tier level", "el nivel Tier"), r"\btiers?\b"),
                     (T("the number of racks, servers or rooms", "el número de racks, servidores o salas"),
                      r"\b(racks?|servidores|servers?|salas tecnicas|technical rooms|server rooms?)\b"),
                     (T("square meters", "los metros cuadrados"), r"\b(m2|metros cuadrados|square (?:meters?|metres?|feet|foot)|sq ?m|sqm|sq ?ft)\b"),
                     (T("latency", "la latencia"), r"\b(latencia|latency)\b"),
                     (T("your own solar or wind power", "tu propia energía solar o eólica"),
                      r"fotovoltaic|photovoltaic|\bsolar(es)?\b|\beolic|paneles|\bwind (?:power|energy|turbines?|farms?)|\bpv\b"),
                     (T("storage or computing capacity", "la capacidad de almacenamiento o de cálculo"), r"almacenamiento|\bstorage\b|petabytes?|\bpb\b|tflops")]
        citados = [nombre for nombre, patron in no_usados if re.search(patron, t)]
        if not citados:
            return ""
        lista = citados[0] if len(citados) == 1 else ", ".join(citados[:-1]) + T(" and ", " y ") + citados[-1]
        return T(f"ℹ️ I don't take {lista} into account: my calculation is based on power, cooling, efficiency (PUE) and money.\n\n",
                 f"ℹ️ No tengo en cuenta {lista}: mi cálculo se basa en la potencia, la refrigeración, la eficiencia (PUE) y el dinero.\n\n")

    def _responder(self, texto: str) -> Respuesta:
        """Interpreta el mensaje y decide: reiniciar, ayudar, preguntar lo que falta, recomendar o contestar un seguimiento."""
        t = normalizar(texto)
        seguido, self._tras_extremo = self._tras_extremo, False
        if re.search(RE_REINICIAR, t):
            self.__init__(idioma=self.idioma)
            return self.saludo()
        if re.search(RE_DESPEDIDA, t) and not self.esperando:
            return Respuesta(T("You're welcome! If you want to try another data center, type *restart*.",
                               "¡De nada! Si quieres probar con otro centro de datos, escribe *reiniciar*."))
        if re.search(RE_AYUDA, t):
            return Respuesta(self._ayuda())
        if not self.datos and not self.resultado and re.fullmatch(RE_SALUDO, t):
            return self.saludo()

        if (curiosidad := self._extremo(texto, t, seguido)) is not None:      # «which is the worst/best province?»: no toca la conversación en curso
            return curiosidad
        nuevos = extraer(texto, self.esperando)
        lugar = self._lugar(texto) if self.resultado is not None or self._nombra_lugar(texto) else None
        omitida = None
        if self.esperando in ("pue", "inversion_eur") and re.search(RE_NO_SE_O_DEFECTO, t):
            self.saltadas.add(self.esperando)
            omitida = self.esperando
        elif self.esperando in ("potencia_ti_mw", "refrigeracion") and self.esperando not in nuevos and re.search(RE_NO_SE_SOLO, t):
            return Respuesta(T("I need this to calculate. ", "Necesito esto para poder calcular. ") + self._pregunta(self.esperando))
        errores = [e for k, v in nuevos.items() if (e := validar(k, v))]
        if errores:
            return Respuesta("⚠️ " + " ".join(errores) + "\n\n" + (self._pregunta(self.esperando) if self.esperando else ""))
        cambios = {k: v for k, v in nuevos.items() if self.datos.get(k) != v}
        self.datos.update(nuevos)
        if lugar and lugar.get("provincia"):
            self.foco = lugar["provincia"]

        if self.resultado is not None:                           # ya hay recomendación: seguimiento
            return self._seguimiento(texto, t, cambios, lugar)
        return self._avanzar(texto, nuevos, omitida)

    # -- preguntas que faltan
    def _pregunta(self, clave: str) -> str:
        self.esperando = clave
        return _d(PREGUNTAS, PREGUNTAS_ES, clave).format(por_mw=es(f.cargar_config()["simulador"]["inversion_por_mw_eur"] / 1e6, 0))

    def _avanzar(self, texto: str, nuevos: dict, omitida: str | None = None) -> Respuesta:
        """Pregunta la siguiente pieza que falta o, si ya está todo, recomienda. `omitida` = dato al que el usuario contestó «no sé»."""
        c = f.cargar_config()["simulador"]
        for clave in sim.PREGUNTABLES:
            if clave not in self.datos and clave not in self.saltadas:
                intro = ""
                if omitida:
                    intro = T("OK, ", "Vale, ") + ({"pue": T(f"I'll use an efficiency (PUE) of {limpio(c['pue_defecto'], 2)}, which is the usual one",
                                                              f"usaré una eficiencia (PUE) de {limpio(c['pue_defecto'], 2)}, que es la habitual"),
                                                     "inversion_eur": T(f"I'll work out the investment at {limpio(c['inversion_por_mw_eur'] / 1e6, 0)} million for each MW",
                                                                        f"calcularé la inversión a {limpio(c['inversion_por_mw_eur'] / 1e6, 0)} millones por cada MW")}[omitida]) + ".\n\n"
                elif nuevos:
                    intro = T("Noted: ", "Anotado: ") + self._resumen_datos() + ".\n\n"
                elif self.esperando:
                    intro = self._no_entendi()
                return Respuesta(intro + self._pregunta(clave))
        self.esperando = None
        return self._recomendar()

    def _resumen_datos(self) -> str:
        orden = ["potencia_ti_mw", "refrigeracion", "pue", "inversion_eur", "personal", "vida_util_anios", "trafico_pico_gbps",
                 "renovable_pct", "escenario_precio"]
        return ", ".join(frase_dato(k, self.datos[k]) for k in orden if k in self.datos)

    # -- recomendación
    def _simular(self, provincia: str | None = None, completo: bool = True) -> dict:
        clave = (repr(sorted(self.datos.items())), provincia, completo)
        if clave not in self._cache:
            self._cache[clave] = sim.simular(self.datos, provincia=provincia, top_n=3, evaluar_top=completo)
        return self._cache[clave]

    def _bloque(self, ev: dict, res: dict, medalla: str) -> tuple[str, str]:
        """El bloque de UNA provincia: titular, puntos fuertes y tres apartados (electricidad, agua, dinero) con SUS cifras.
        Devuelve (texto en Markdown, nivel de la conclusión)."""
        r, e = res["ranking"], res["entrada"]
        f_ = r[r["provincia"] == ev["provincia"]]
        fila = f_.iloc[0] if len(f_) else None
        x = sim.resumen_provincia(ev, fila, r, e)
        titular = (T(f"#### {medalla} #{int(fila['posicion'])} {ev['provincia']} · score {es(fila['nota_topsis'], 0)} out of 100",
                     f"#### {medalla} #{int(fila['posicion'])} {ev['provincia']} · nota {es(fila['nota_topsis'], 0)} sobre 100")
                   if fila is not None else f"#### {medalla} {ev['provincia']}")
        nv, txt = x["veredicto"]
        lineas = [titular, f"{EMOJI[nv]} {txt} *{x['claves']}*", ""]
        for nombre, clave in ((T("Electricity", "Electricidad"), "electricidad"), (T("Water", "Agua"), "agua"), (T("Money", "Dinero"), "dinero")):
            nivel, texto = x[clave]
            lineas.append(f"- {EMOJI[nivel]} **{nombre}.** {texto}")
        return "\n".join(lineas), nv

    def _recomendar(self, prefijo: str = "") -> Respuesta:
        res = self.resultado = self._simular(self.foco if self.foco in self._en_ranking() else None)
        e, r = res["entrada"], res["ranking"]
        head = [T("**Your data center:** ", "**Tu centro de datos:** ") + f"{self._resumen_datos_completo(res)}."]
        if res["supuestos"]:
            head.append(T("*Anything you didn't tell me, I assumed like this:* ", "*Lo que no me dijiste lo he supuesto así:* ") + "; ".join(res["supuestos"]) + ".")
        filas = []
        for ev in res["recomendadas"]:
            fila = r[r["provincia"] == ev["provincia"]].iloc[0]
            filas.append({T("Position", "Posición"): int(fila["posicion"]), T("Province", "Provincia"): ev["provincia"],
                          T("Score (0-100)", "Nota (0-100)"): round(fila["nota_topsis"], 1),
                          T("Extra electricity (%)", "Electricidad extra (%)"): round(ev["energia"]["cuota_pct"], 1),
                          T("Water shortage", "Falta de agua"): riesgo(ev["agua"]["riesgo"]),
                          T("Yearly cost (€M)", "Coste anual (M€)"): round(ev["opex"]["total"] / 1e6, 1),
                          T("Typical gain (%)", "Ganancia típica (%)"): round(100 * ev["montecarlo"]["roi_p50"]),
                          T("Chance of paying off (%)", "Probabilidad de rentabilidad (%)"): round(100 * ev["montecarlo"]["prob_van_positivo"])})
        tabla = pd.DataFrame(filas)
        # un bloque por provincia recomendada (y otro para la que el usuario haya pedido aparte, si no está entre ellas)
        mostrar = list(zip(MEDALLAS, res["recomendadas"]))
        if res["elegida"] not in [ev["provincia"] for _, ev in mostrar]:
            mostrar.append(("📍", res["evaluacion"]))
        bloques, niveles = zip(*(self._bloque(ev, res, m) for m, ev in mostrar))
        cuerpo = (T(f"### Recommended provinces\n\nThe ones that fit best are **{', '.join(r['provincia'].head(3))}** "
                    f"(I compared {len(r)} provinces). Here is how it would look in each one:\n\n",
                    f"### Provincias recomendadas\n\nLas que mejor encajan son **{', '.join(r['provincia'].head(3))}** "
                    f"(he comparado {len(r)} provincias). Así quedaría en cada una:\n\n") + "\n\n".join(bloques))
        avisos = ""
        if any(n != "ok" for n in niveles):
            enseñadas = {ev["provincia"] for _, ev in mostrar}
            bajo = [p for p in r[r["riesgo_ambiental"] == "Bajo"]["provincia"] if p not in enseñadas][:3]
            if bajo:
                avisos = T(f"\n\n⚠️ If you'd rather not affect the area so much, also look at {self._lista(bajo)}: {'they score' if len(bajo) > 1 else 'it scores'} a little lower in the ranking, "
                           "but the impact on electricity and water there is smaller.",
                           f"\n\n⚠️ Si prefieres no afectar tanto a la zona, mira también {self._lista(bajo)}: {'puntúan' if len(bajo) > 1 else 'puntúa'} un poco peor en el ranking, "
                           "pero allí el impacto en electricidad y agua es menor.")
        mot = motivos_pesos(e)
        pesos = ", ".join(f"{criterio(k)} {pct(es(v, 0))}" for k, v in sorted(res["pesos"].items(), key=lambda kv: -kv[1]))
        criterios = (T("\n\n**What I weighed most to choose:** ", "\n\n**Lo que más he tenido en cuenta para elegir:** ") + f"{pesos}."
                     + (T(f" For your case, I gave {'; '.join(mot)}.", f" Para tu caso, he dado {'; '.join(mot)}.") if mot else ""))
        cierre = T("\n\n*Keep in mind that I compare provinces, not towns (a municipality inherits the score of its province), that I don't know whether "
                   "the power grid in each area has real spare capacity, and that I have no data on permits or regulations. About the money: the revenue is "
                   "an assumption of ours, so it is useful for comparing options, not as a business plan.*\n\nYou can ask me about **the water**, "
                   "**whether it would pay off**, **how much electricity it will use in 10 years** or **the impact on the surroundings** (I'll answer for each province), "
                   "ask for the detail of one (“A Coruña”), another province (“and in Soria?”) or a municipality (“Alcobendas”), or change an input "
                   "(“with air cooling”, “30 MW”). Type *restart* to start over with another data center.",
                   "\n\n*Ten en cuenta que comparo provincias, no pueblos (un municipio hereda la nota de su provincia), que no sé si la red eléctrica de cada "
                   "zona tiene capacidad libre real y que no tengo datos de permisos ni de normativa. Sobre el dinero: los ingresos son un supuesto nuestro, "
                   "así que sirven para comparar opciones, no como plan de negocio.*\n\nPuedes preguntarme por **el agua**, "
                   "**si saldría rentable**, **cuánta electricidad usará dentro de 10 años** o **el impacto en el entorno** (contestaré para cada provincia), "
                   "pedir el detalle de una (“A Coruña”), otra provincia (“¿y en Soria?”) o un municipio (“Alcobendas”), o cambiar un dato "
                   "(“con refrigeración por aire”, “30 MW”). Escribe *reiniciar* para empezar de nuevo con otro centro de datos.")
        return Respuesta(prefijo + "\n\n".join(head) + "\n\n" + cuerpo + avisos + criterios + cierre, tabla)

    def _resumen_datos_completo(self, res: dict) -> str:
        e = res["entrada"]
        return ", ".join(frase_dato(k, e[k]) for k in ("potencia_ti_mw", "refrigeracion", "pue", "inversion_eur", "personal", "vida_util_anios"))

    def _en_ranking(self) -> set:
        return set(rk.datos_base()["provincia"])

    # -- seguimiento
    @staticmethod
    def _nombra_lugar(texto: str) -> bool:
        """¿Menciona una provincia o dice «municipio/ciudad/pueblo» (o municipality/town/city)? (evita buscar lugares en cada respuesta como «30 MW»)."""
        return bool(sim.nombres_provincia(texto) or re.search(RE_LUGAR_PALABRA, normalizar(texto)))

    def _lugar(self, texto: str) -> dict | None:
        """Provincia o municipio mencionado en el texto: {'provincia', 'municipio'?, ...} o {'ambiguo': [...]}."""
        m = re.search(r"\b(?:municipio|pueblo|ciudad|localidad|municipality|town|city|village)\s+(?:de\s+|of\s+)?(.+)$", texto.strip().rstrip("?!. "), re.I)
        candidato = m.group(1) if m else None
        if candidato is None and not sim.nombres_provincia(texto):
            m2 = re.search(r"(?:\ben|\bpara|\bsobre|\bdetalle de|\bin|\bat|\bfor|\babout|\bon|\bdetails? (?:of|for|on|about))\s+(.+)$",
                           texto.strip().rstrip("?!. "), re.I)
            candidato = m2.group(1) if m2 else (texto.strip().rstrip("?!. ") if len(texto.split()) <= 4 else None)
        if candidato:
            mun = sim.buscar_municipio(candidato)
            if mun["estado"] == "ok":
                return mun
            if mun["estado"] == "ambiguo":
                return {"ambiguo": mun["opciones"]}
            if mun["estado"] == "aproximado" and m:                        # solo si el usuario dijo «municipality...» / «municipio...»
                return {"aproximado": mun["sugerencia"]}
        provs = sim.nombres_provincia(texto)
        return {"provincia": provs[0]} if provs else None

    def _seguimiento(self, texto: str, t: str, cambios: dict, lugar: dict | None) -> Respuesta:
        if cambios:                                                           # cambió algún dato del CPD
            desc = ", ".join(frase_dato(k, v) for k, v in cambios.items())
            return self._recomendar(T(f"🔄 Done, I recalculated it with this change: {desc}.\n\n", f"🔄 Hecho, lo he recalculado con este cambio: {desc}.\n\n"))
        if lugar and lugar.get("aproximado"):
            return Respuesta(T(f"I can't find that municipality. Do you mean **{lugar['aproximado']}**? If so, write it in full.",
                               f"No encuentro ese municipio. ¿Te refieres a **{lugar['aproximado']}**? Si es así, escríbelo completo."))
        if lugar and lugar.get("ambiguo"):
            return Respuesta(T("There are several municipalities with that name: ", "Hay varios municipios con ese nombre: ") + "; ".join(lugar["ambiguo"])
                             + T(". Which one? Write it like this: “Name, Province”.", ". ¿Cuál? Escríbelo así: “Nombre, Provincia”."))
        if re.search(RE_REGULATORIO, t):        # no hay dato: se dice, no se contesta con otro riesgo
            return Respuesta(T("For now I **have no regulatory risk data** (licenses, permits, the rules of each autonomous community), so "
                               "I can't tell you which areas have less risk on that. The closest thing I measure is the impact on the surroundings "
                               "(electricity and water): ask “and the environmental risk?”. For the legal side you would need to check the rules of each region.",
                               "Por ahora **no tengo datos de riesgo regulatorio** (licencias, permisos, las normas de cada comunidad autónoma), así que "
                               "no puedo decirte qué zonas tienen menos riesgo en eso. Lo más parecido que mido es el impacto en el entorno "
                               "(electricidad y agua): pregunta “¿y el riesgo ambiental?”. Para la parte legal tendrías que consultar las normas de cada región."))
        if re.search(RE_EMPLEO, t) and not re.search(r"\d", t):
            n = self.resultado["entrada"]["personal"]
            pmw = limpio(f.cargar_config()['simulador']['personal_por_mw'], 0)
            return Respuesta(T(f"I don't have real data on the jobs it would create in each province. I assumed **{int(n)} employees** directly "
                               f"({pmw} per MW), the same in every province: it is an assumption, "
                               "not a forecast. If you have another figure, tell me (“with 150 employees”).",
                               f"No tengo datos reales de los empleos que crearía en cada provincia. He supuesto **{int(n)} empleados** directos "
                               f"({pmw} por MW), los mismos en todas las provincias: es un supuesto, "
                               "no una previsión. Si tienes otra cifra, dímela (“con 150 empleados”)."))
        tema = self._tema(t)
        if tema == "energia" and re.search(RE_CAPACIDAD, t):
            r = self._por_provincias(tema) if not (lugar or self.foco) else self._detalle(lugar or {"provincia": self.foco}, tema)
            return Respuesta(T("⚠️ **Something I don't have:** the real capacity of the power grid (substations, free connection points). "
                               "What I do calculate is how much each province's consumption would go up.\n\n",
                               "⚠️ **Algo que no tengo:** la capacidad real de la red eléctrica (subestaciones, puntos de conexión libres). "
                               "Lo que sí calculo es cuánto subiría el consumo de cada provincia.\n\n") + r.texto, r.tabla)
        if tema == "pesos":
            return Respuesta(self._explicar_ranking())
        if tema == "supuestos":
            return Respuesta(T("**What I assumed on my own:** ", "**Lo que he supuesto por mi cuenta:** ")
                             + ("; ".join(self.resultado["supuestos"]) or T("nothing, you gave me all the data", "nada, me diste todos los datos")) +
                             T(".\n\nAll the other numbers I take as given (electricity price, how full the center gets, how much water each type of "
                               "cooling uses...) are in the file `modelos/config_supuestos.toml` and can be changed.",
                               ".\n\nTodos los demás números los tomo como dados (precio de la electricidad, lo lleno que se pone el centro, cuánta agua gasta cada "
                               "tipo de refrigeración...) y están en el fichero `modelos/config_supuestos.toml`, donde se pueden cambiar."))
        if tema == "tabla":
            r = self.resultado["ranking"]
            t10 = r[["posicion", "provincia", "nota_topsis", "riesgo_energia", "riesgo_agua"]].head(10).copy()
            t10["riesgo_energia"] = t10["riesgo_energia"].map(veredicto_llano)
            t10["riesgo_agua"] = t10["riesgo_agua"].map(riesgo)
            return Respuesta(T("The 10 provinces that fit your data center best:", "Las 10 provincias que mejor encajan con tu centro de datos:"),
                             t10.rename(columns={"posicion": T("Position", "Posición"), "provincia": T("Province", "Provincia"),
                                                 "nota_topsis": T("Score (0-100)", "Nota (0-100)"), "riesgo_energia": T("Electricity", "Electricidad"),
                                                 "riesgo_agua": T("Water shortage", "Falta de agua")}).round(1))
        if lugar and (lugar.get("provincia") or lugar.get("municipio")):
            return self._detalle(lugar, tema)
        if tema and not self.foco:                                            # no ha elegido provincia: contesto por cada una de las recomendadas
            return self._por_provincias(tema)
        if tema:
            return self._detalle({"provincia": self.foco or self.resultado["elegida"]}, tema)
        return Respuesta(T("I didn't understand that. Try: “and the water?”, “would it pay off?”, “and in Soria?”, "
                           "“explain the ranking”, “what did you assume?”, “which is the worst province?” or change an input (“with 30 MW”).",
                           "No he entendido eso. Prueba con: “¿y el agua?”, “¿saldría rentable?”, “¿y en Soria?”, "
                           "“explica el ranking”, “¿qué has supuesto?”, “¿cuál es la peor provincia?” o cambia un dato (“con 30 MW”)."))

    @staticmethod
    def _tema(t: str) -> str | None:
        reglas = [("supuestos", r"supuesto|hipotesis|has asumido|assum|hypothes"),
                  ("pesos", r"por que|porque|explica|pesos|criterios|metodo|como se calcula|topsis|\bwhy\b|explain|\bweights?\b|criteria|methodology|\bmethod\b|"
                            r"how (?:is|are|was) (?:it|this|the \w+) (?:calculated|computed|worked out|ranked|scored)|"
                            r"how (?:do|does|did) (?:you|the ranking|the score) (?:rank|calculate|score|choose|work out|work)"),
                  ("tabla", r"ranking|las mejores|alternativas|otras provincias|\blista\b|\btop\b|\btabla\b|comparativ|comparar|"
                            r"\btable\b|\blist\b|alternatives|other provinces|compar(?:e|ed|ing|ison)\b|leaderboard|best ones"),
                  ("futuro", r"10 anos|diez anos|futuro|evolucion|prevision|2035|escenario|"
                             r"10 years?|ten years?|future|evolve|evolution|forecast|projection|outlook|decade|over time|\btrends?\b"),
                  ("agua", r"\bagua|hidric|embalse|sequia|\bwater|hydric|reservoir|drought"),
                  ("roi", r"\broi\b|rentab|retorno|\bvan\b|\btir\b|beneficio|payback|recuper|"
                          r"profit|pay off|pays off|pay for itself|pay back|payoff|\breturns?\b|\bnpv\b|\birr\b|break ?even|worth it|worthwhile|\bearn|"
                          r"make money|money back|recover"),
                  ("coste", r"coste|opex|gasto|cuanto cuesta|\bcosts?\b|expens|\bspend|\bbill\b"),
                  ("ambiental", r"ambient|regulat|emision|co2|huella|riesgo|environment|emission|carbon|footprint|\brisk|pollut|surroundings"),
                  ("energia", r"energ|electric|demanda|capacidad|red electrica|\bdemand\b|capacity|\bgrid\b|substation|\bpower\b"),
                  ("impacto", r"impacto|recursos|consumo|impact|resources|consum|\buse\b")]
        return next((k for k, p in reglas if re.search(p, t)), None)

    # -- curiosidad: la peor (o la mejor) provincia en general, para el tamaño de CPD que elija el usuario
    @staticmethod
    def _tamano(t: str) -> str | None:
        """'pequeno' / 'mediano' / 'grande' si el texto (ya normalizado) habla de un tamaño de centro de datos."""
        if re.search(r"\b(muy grande|grande|enorme|gigante|hiperescala|very large|very big|large|big|huge|enormous|giant|hyperscale|massive)\b", t):
            return "grande"
        if re.search(r"\b(mediano|mediana|medio|medium|mid ?sized?)\b", t):
            return "mediano"
        if re.search(r"\b(pequeno|pequena|chico|chiquito|mini|peque|small|tiny|little)\b", t):
            return "pequeno"
        return None

    def _extremo(self, texto: str, t: str, seguido: bool = False) -> Respuesta | None:
        """Contesta «which is the worst (or best) province for a small / medium / large data center / one of X MW?». Usa el mismo ranking
        que la recomendación, pero mirando el final de la lista. No cambia los datos de la conversación; devuelve None si el mensaje no va de eso."""
        m = re.search(RE_EXTREMO, t)
        if not m or re.search(RE_EXTREMO_NO, t):
            return None
        peor = bool(re.match(r"peor|worst|least", m.group(1)))
        habla_de_lugares = re.search(RE_LUGARES, t)
        corta = len(t.split()) <= 6
        if not (habla_de_lugares or (peor and self.resultado is not None and corta) or (seguido and corta)):
            return None
        nuevos = extraer(texto)
        if errores := [e for k, v in nuevos.items() if (e := validar(k, v))]:
            return Respuesta("⚠️ " + " ".join(errores))
        cfg = f.cargar_config()["simulador"]
        nom = lambda k: _d(NOM_TAMANO, NOM_TAMANO_ES, k)                       # noqa: E731  (pequeño / small...)
        tam = self._tamano(t)
        ref = nuevos.get("refrigeracion") or self.datos.get("refrigeracion") or "aire"
        pue = nuevos.get("pue") or self.datos.get("pue")
        if "potencia_ti_mw" in nuevos:                                           # perfiles = (rótulo, frase, MW)
            mw = nuevos["potencia_ti_mw"]
            perfiles = [(f"{limpio(mw)} MW", T(f"a {limpio(mw)} MW data center", f"un centro de datos de {limpio(mw)} MW"), mw)]
        elif tam:
            mw = cfg[f"tamano_{tam}_mw"]
            perfiles = [(T(f"{nom(tam)} (about {limpio(mw)} MW)", f"{nom(tam)} (unos {limpio(mw)} MW)"),
                         T(f"a {nom(tam)} data center (about {limpio(mw)} MW)", f"un centro de datos {nom(tam)} (unos {limpio(mw)} MW)"), mw)]
        elif self.datos.get("potencia_ti_mw"):
            mw = self.datos["potencia_ti_mw"]
            perfiles = [(T(f"like yours ({limpio(mw)} MW)", f"como el tuyo ({limpio(mw)} MW)"),
                         T(f"a data center like yours ({limpio(mw)} MW)", f"un centro de datos como el tuyo ({limpio(mw)} MW)"), mw)]
        else:                                                                   # sin tamaño ni datos: los tres tamaños de referencia
            perfiles = [(T(f"{nom(k)} (about {limpio(cfg[f'tamano_{k}_mw'])} MW)", f"{nom(k)} (unos {limpio(cfg[f'tamano_{k}_mw'])} MW)"),
                         T(f"a {nom(k)} data center (about {limpio(cfg[f'tamano_{k}_mw'])} MW)", f"un centro de datos {nom(k)} (unos {limpio(cfg[f'tamano_{k}_mw'])} MW)"),
                         cfg[f"tamano_{k}_mw"])
                        for k in ("pequeno", "mediano", "grande")]
        res = []                                                                 # (rótulo, frase, resumen) por cada tamaño pedido
        for rotulo, frase, mw in perfiles:
            entrada = sim.completar({"potencia_ti_mw": mw, "refrigeracion": ref, **({"pue": pue} if pue else {})})[0]
            res.append((rotulo, frase, self._extremo_de(sim.ranking_cpd(entrada), peor)))
        sup = refrig_frase(ref) + (T(f" and an efficiency (PUE) of {limpio(pue, 2)}", f" y una eficiencia (PUE) de {limpio(pue, 2)}") if pue else "")
        mismo = len({x["provincia"] for _, _, x in res}) == 1                    # ¿la misma provincia en todos los tamaños?
        calif = T("worst", "peor") if peor else T("best", "mejor")
        if len(res) == 1:
            _, frase, x = res[0]
            cuerpo = T(f"Assuming {sup}, for {frase}, ", f"Suponiendo {sup}, para {frase}, ") + self._frase_extremo(x, peor)
        elif mismo:
            x0 = res[0][2]
            lineas = [T(f"- **{d[0].upper() + d[1:]}:** score {es(x['nota'], 0)} out of 100. ", f"- **{d[0].upper() + d[1:]}:** nota {es(x['nota'], 0)} sobre 100. ")
                      + (T(f"It would use {es(x['cuota'], 0 if x['cuota'] >= 10 else 1)}% more electricity than is already used there. ",
                           f"Usaría un {es(x['cuota'], 0 if x['cuota'] >= 10 else 1)} % más de electricidad de la que ya se usa allí. ") if peor else "")
                      + T(f"Followed by {self._lista(x['otras'])}.", f"Le siguen {self._lista(x['otras'])}.") for d, _, x in res]
            titulo_pts = T("Weak points", "Puntos débiles") if peor else T("Strong points", "Puntos fuertes")
            cuerpo = (T(f"**{x0['provincia']}** is the {calif} province to set up a data center, whatever its size (assuming {sup}). ",
                        f"**{x0['provincia']}** es la {calif} provincia para montar un centro de datos, sea cual sea su tamaño (suponiendo {sup}). ")
                      + (T("The bigger the center, the worse it scores:", "Cuanto más grande es el centro, peor puntúa:") if peor
                         else T("The numbers by size:", "Los números por tamaño:")) + "\n\n" + "\n".join(lineas)
                      + "\n\n" + T(f"{titulo_pts} of {x0['provincia']}: {x0['puntos']}.", f"{titulo_pts} de {x0['provincia']}: {x0['puntos']}."))
        else:
            cuerpo = (T(f"**The {calif} province depending on the size of the data center** (assuming {sup}):\n\n",
                        f"**La {calif} provincia según el tamaño del centro de datos** (suponiendo {sup}):\n\n")
                      + "\n".join(f"- **{d[0].upper() + d[1:]}:** {self._frase_extremo(x, peor)}" for d, _, x in res))
        if peor:
            nota = T("*It's just a curiosity: the score mixes six things (electricity, climate, internet connection, water, land and skilled workforce) "
                     "across the provinces with complete data. A province coming out last doesn't mean you can't build there, only that it fits worse than the others.*",
                     "*Es solo una curiosidad: la nota mezcla seis cosas (electricidad, clima, conexión a internet, agua, suelo y mano de obra cualificada) "
                     "en las provincias con datos completos. Que una provincia salga la última no significa que no se pueda construir allí, solo que encaja peor que las demás.*")
        else:
            nota = T("*The score mixes six things (electricity, climate, internet connection, water, land and skilled workforce) across the provinces with complete data.*",
                     "*La nota mezcla seis cosas (electricidad, clima, conexión a internet, agua, suelo y mano de obra cualificada) en las provincias con datos completos.*")
        otra = T("best", "mejor") if peor else T("worst", "peor")
        cola = T(f"\n\n{nota} You can ask me for another size, another type of cooling or a specific number of MW (“the {calif} for a 50 MW one with "
                 f"evaporative cooling”) or ask about the {otra} (“and the {otra}?”).",
                 f"\n\n{nota} Puedes pedirme otro tamaño, otro tipo de refrigeración o un número concreto de MW (“la {calif} para uno de 50 MW con "
                 f"refrigeración evaporativa”) o preguntar por la {otra} (“¿y la {otra}?”).")
        seguir = (T("\n\nLet's carry on with your data center.\n\n", "\n\nSigamos con tu centro de datos.\n\n") + self._pregunta(self.esperando)) if self.esperando else ""
        self._tras_extremo = True
        return Respuesta(cuerpo + cola + seguir)

    @staticmethod
    def _lista(items: list[str]) -> str:
        """['A', 'B', 'C'] -> 'A, B and C' (en español, 'A, B y C')."""
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + T(" and ", " y ") + items[-1]

    @staticmethod
    def _extremo_de(r: pd.DataFrame, peor: bool) -> dict:
        """La peor (o mejor) provincia del ranking `r` con sus datos, y las dos siguientes."""
        orden = r.sort_values("nota_topsis", ascending=peor).head(3)
        f0 = orden.iloc[0]
        motivos = []
        if peor:
            if f0["riesgo_energia"] in ("Alto impacto", "Atención"):
                c_ = es(f0['cuota_pct'], 0 if f0['cuota_pct'] >= 10 else 1)
                motivos.append(T(f"the data center would use {c_}% more electricity than is already used there",
                                 f"el centro de datos usaría un {c_} % más de electricidad de la que ya se usa allí"))
            if f0["riesgo_agua"] in ("Alto", "Medio"):
                motivos.append(T(f"{riesgo(f0['riesgo_agua']).lower()} risk of water shortage", f"riesgo {riesgo(f0['riesgo_agua']).lower()} de falta de agua"))
        return {"provincia": f0["provincia"], "nota": f0["nota_topsis"], "n": len(r), "cuota": f0["cuota_pct"], "motivos": motivos,
                "puntos": criterios_llanos(f0["puntos_debiles" if peor else "puntos_fuertes"]),
                "otras": [T(f"**{x['provincia']}** (score {es(x['nota_topsis'], 0)})", f"**{x['provincia']}** (nota {es(x['nota_topsis'], 0)})")
                          for _, x in orden.iloc[1:].iterrows()]}

    def _frase_extremo(self, x: dict, peor: bool) -> str:
        """Una provincia como frase: nota, puesto, puntos débiles (o fuertes), motivos y las siguientes."""
        puesto = T(f"{'the last' if peor else 'the first'} of the {x['n']} provinces compared",
                   f"{'la última' if peor else 'la primera'} de las {x['n']} provincias comparadas")
        return (T(f"the {'worst' if peor else 'best'} one is **{x['provincia']}**, with a score of {es(x['nota'], 0)} out of 100 ({puesto}). "
                  f"{'Weak points' if peor else 'Strong points'}: {x['puntos']}." + (f" Also, {'; '.join(x['motivos'])}." if x["motivos"] else "")
                  + f" Followed by {self._lista(x['otras'])}.",
                  f"la {'peor' if peor else 'mejor'} es **{x['provincia']}**, con una nota de {es(x['nota'], 0)} sobre 100 ({puesto}). "
                  f"{'Puntos débiles' if peor else 'Puntos fuertes'}: {x['puntos']}." + (f" Además, {'; '.join(x['motivos'])}." if x["motivos"] else "")
                  + f" Le siguen {self._lista(x['otras'])}."))

    def _por_provincias(self, tema: str) -> Respuesta:
        """Contesta un tema (agua, rentabilidad...) una vez por cada provincia recomendada, con los datos de cada una."""
        res = self.resultado
        r, e = res["ranking"], res["entrada"]
        partes = []
        for medalla, ev in zip(MEDALLAS, res["recomendadas"]):
            f_ = r[r["provincia"] == ev["provincia"]]
            fila = f_.iloc[0] if len(f_) else None
            if tema in ("energia", "impacto", "agua", "roi", "coste"):
                x = sim.resumen_provincia(ev, fila, r, e)
                nivel, texto = x[{"energia": "electricidad", "impacto": "electricidad", "agua": "agua", "roi": "dinero", "coste": "dinero"}[tema]]
            else:
                x = sim.respuestas(ev, fila, r, e)[TEMAS[tema]]
                nivel, texto = x["nivel"], x.get("corto", x["respuesta"])
            partes.append(f"{EMOJI[nivel]} **{medalla} {ev['provincia']}.** {texto}")
        pie = (T("*The revenue is an assumption of ours: it is useful for comparing options, not as a business plan. ",
                 "*Los ingresos son un supuesto nuestro: sirven para comparar opciones, no como plan de negocio. ") if tema in ("roi", "coste") else "*")
        return Respuesta(T(f"**{_d(TITULO_MULTI, TITULO_MULTI_ES, tema)}** in the three recommended provinces:\n\n",
                           f"**{_d(TITULO_MULTI, TITULO_MULTI_ES, tema)}** en las tres provincias recomendadas:\n\n") + "\n\n".join(partes) +
                         T(f"\n\n{pie}If you want the detail of one, type its name (for example “{res['recomendadas'][0]['provincia']}”).*",
                           f"\n\n{pie}Si quieres el detalle de una, escribe su nombre (por ejemplo “{res['recomendadas'][0]['provincia']}”).*"))

    def _detalle(self, lugar: dict, tema: str | None) -> Respuesta:
        prov = lugar.get("provincia")
        res = self.resultado if prov == self.resultado["elegida"] else self._simular(prov, completo=False)
        self.foco = res["elegida"]
        head = ""
        if lugar.get("municipio"):
            pob = T(f", {es(lugar['poblacion'], 0)} inhabitants", f", {es(lugar['poblacion'], 0)} habitantes") if lugar.get("poblacion") else ""
            est = (T(f", {es(lugar['pct_estudios_superiores'])}% with higher education", f", {es(lugar['pct_estudios_superiores'])} % con estudios superiores")
                   if lugar.get("pct_estudios_superiores") is not None else "")
            head = T(f"**{lugar['municipio']}** ({prov}{pob}{est}). The climate, land, fiber and water data are for the province, so "
                     f"the municipality **inherits the score of {prov}**.\n\n",
                     f"**{lugar['municipio']}** ({prov}{pob}{est}). Los datos de clima, suelo, fibra y agua son de la provincia, así que "
                     f"el municipio **hereda la nota de {prov}**.\n\n")
        if tema in TEMAS:
            x = res["respuestas"][TEMAS[tema]]
            return Respuesta(head + f"{EMOJI[x['nivel']]} {titulo(TEMAS[tema])} ({res['elegida']}) {x['respuesta']}")
        sel = [(i, x) for i, x in enumerate(res["respuestas"]) if i in (0, 1, 2, 3, 6, 7)]
        return Respuesta(head + f"### {res['elegida']}\n\n" + "\n\n".join(f"{EMOJI[x['nivel']]} {titulo(i)} {x.get('corto', x['respuesta'])}" for i, x in sel))

    def _explicar_ranking(self) -> str:
        res = self.resultado
        w = ", ".join(f"{criterio(k)} {pct(es(v, 0))}" for k, v in sorted(res["pesos"].items(), key=lambda kv: -kv[1]))
        mot = motivos_pesos(res["entrada"])
        return T("**How the ranking is calculated.** I give each province a score from 0 to 100 looking at six things: electricity, climate, internet "
                 "connection, water, land and skilled workforce. They don't all weigh the same. The province that most resembles the “ideal province” "
                 "(the one that would score the best on everything at once) wins.\n\n"
                 f"**How much importance I gave each thing for your data center:** {w}." + (f" For your case, I gave {'; '.join(mot)}." if mot else "") +
                 "\n\nThose weights were decided by the team (they can be changed in the simulator). To check that the result doesn't depend on one "
                 "particular number, we tried 1,000 different random combinations and the provinces at the top hardly change. Electricity and "
                 "water are calculated with *your* data center, which is why the ranking changes when you change the inputs.",
                 "**Cómo se calcula el ranking.** A cada provincia le doy una nota de 0 a 100 mirando seis cosas: electricidad, clima, conexión a "
                 "internet, agua, suelo y mano de obra cualificada. No todas pesan igual. Gana la provincia que más se parece a la “provincia ideal” "
                 "(la que sacaría la mejor nota en todo a la vez).\n\n"
                 f"**Cuánta importancia he dado a cada cosa para tu centro de datos:** {w}." + (f" Para tu caso, he dado {'; '.join(mot)}." if mot else "") +
                 "\n\nEsos pesos los decidió el equipo (se pueden cambiar en el simulador). Para comprobar que el resultado no depende de un número "
                 "concreto, probamos 1.000 combinaciones aleatorias distintas y las provincias de arriba casi no cambian. La electricidad y el "
                 "agua se calculan con *tu* centro de datos, por eso el ranking cambia cuando cambias los datos.")

    def _ayuda(self) -> str:
        return T("I recommend **provinces** where you could set up a data center. To start I need to know its **power**, how it will be "
                 "**cooled**, its **efficiency (PUE)** and how much you will **invest** (you can leave the last two as *I don't know*). You can "
                 "tell me everything in one sentence: “a 30 MW data center with air cooling and PUE 1.3”.\n\nAfterwards you can ask me about the "
                 "water, whether it would pay off, the electricity it would use in 10 years, the impact on the surroundings, see the ranking, ask for "
                 "another province or municipality, or change an input. And out of curiosity: “which is the worst province for a large data center?”. "
                 "Type *restart* to start again.",
                 "Te recomiendo **provincias** donde podrías montar un centro de datos. Para empezar necesito saber su **potencia**, cómo se "
                 "**refrigerará**, su **eficiencia (PUE)** y cuánto vas a **invertir** (los dos últimos puedes dejarlos en *no lo sé*). Puedes "
                 "decírmelo todo en una frase: “un centro de datos de 30 MW con refrigeración por aire y PUE 1,3”.\n\nDespués puedes preguntarme por el "
                 "agua, si saldría rentable, la electricidad que usaría dentro de 10 años, el impacto en el entorno, ver el ranking, pedir otra "
                 "provincia o municipio, o cambiar un dato. Y por curiosidad: “¿cuál es la peor provincia para un centro de datos grande?”. "
                 "Escribe *reiniciar* para empezar de nuevo.")


if __name__ == "__main__":
    a = Asistente()
    print("BOT:", a.saludo().texto, "\n")
    for frase in ["hello", "30 MW", "I don't know", "with air cooling", "1.3", "I don't know", "and the water?", "and in Soria?"]:
        print("USER:", frase)
        r = a.responder(frase)
        print("BOT:", r.texto[:900], "\n")
        if r.tabla is not None:
            print(r.tabla.to_string(index=False), "\n")
