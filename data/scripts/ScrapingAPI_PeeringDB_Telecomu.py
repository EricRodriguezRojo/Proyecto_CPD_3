import os
import requests
import pandas as pd

CARPETA = "datos_telecom"
os.makedirs(CARPETA, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0"}

def descargar_peeringdb(endpoint, columnas, archivo_salida):
    url = f"https://www.peeringdb.com/api/{endpoint}?country=ES"
    print(f"Descargando {url} ...")
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    datos = resp.json().get("data", [])
    
    df = pd.DataFrame(datos)
    cols_validas = [c for c in columnas if c in df.columns]
    df = df[cols_validas]
    
    ruta = os.path.join(CARPETA, archivo_salida)
    df.to_csv(ruta, index=False, encoding="utf-8-sig")
    print(f"✅ Guardado '{ruta}' con {len(df)} registros.")

if __name__ == "__main__":
    # 1. Todos los centros de datos (colocation) en España
    descargar_peeringdb(
        "fac",
        ["id", "name", "city", "state", "zipcode", "latitude", "longitude", "net_count", "ix_count"],
        "cpds_existentes_espana.csv"
    )
    # 2. Todos los puntos neutros de internet (IXP) en España
    descargar_peeringdb(
        "ix",
        ["id", "name", "city", "net_count", "fac_count", "tech_email"],
        "nodos_ixp_espana.csv"
    )