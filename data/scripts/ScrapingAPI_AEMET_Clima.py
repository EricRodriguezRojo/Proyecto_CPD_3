import requests
import pandas as pd
import time
from datetime import datetime, timedelta

def descargar_clima_aemet_anual(fecha_ini, fecha_fin, api_key, archivo_salida):
    """Descarga todo el año fraccionando las peticiones en bloques de 15 días."""
    
    headers = {'api_key': api_key}
    datos_totales = []
    
    # Convertimos los textos de fecha en objetos de tiempo de Python
    inicio = datetime.strptime(fecha_ini, "%Y-%m-%d")
    fin_total = datetime.strptime(fecha_fin, "%Y-%m-%d")
    
    print(f"Iniciando descarga masiva de AEMET hasta {fecha_fin}...")
    
    # Bucle que avanzará de 14 en 14 días
    while inicio <= fin_total:
        # Calculamos el final de este pequeño bloque (inicio + 14 días = 15 días totales)
        fin_chunk = min(inicio + timedelta(days=14), fin_total)
        
        str_ini = inicio.strftime("%Y-%m-%d")
        str_fin = fin_chunk.strftime("%Y-%m-%d")
        
        url_base = f"https://opendata.aemet.es/opendata/api/valores/climatologicos/diarios/datos/fechaini/{str_ini}T00:00:00UTC/fechafin/{str_fin}T23:59:59UTC/todasestaciones"
        
        print(f"-> Extrayendo bloque del {str_ini} al {str_fin}...")
        
        try:
            # 1. Pedir enlace temporal
            res_inicial = requests.get(url_base, headers=headers)
            
            # --- MODIFICACIÓN 1: si salta 429, espera 65s y reintenta el mismo bloque ---
            if res_inicial.status_code == 429:
                print("   ⏳ Límite 429 de AEMET. Esperando 65 segundos para reintentar este bloque...")
                time.sleep(65)
                continue
                
            res_inicial.raise_for_status()
            respuesta_json = res_inicial.json()
            
            if respuesta_json.get('estado') == 200:
                # 2. Descargar datos y añadirlos a la lista general
                url_datos = respuesta_json.get('datos')
                res_datos = requests.get(url_datos)
                
                if res_datos.status_code == 429:
                    print("   ⏳ Límite 429 al bajar los datos. Esperando 65 segundos para reintentar...")
                    time.sleep(65)
                    continue
                    
                datos_totales.extend(res_datos.json())
            else:
                print(f"   ⚠️ AEMET rechazó este bloque: {respuesta_json.get('descripcion')}")
                
        except Exception as e:
            print(f"   ❌ Error en la conexión: {e}")
            
        # 3. Avanzamos la fecha de inicio al día siguiente del bloque actual
        inicio = fin_chunk + timedelta(days=1)
        
        # --- MODIFICACIÓN 2: pausa más larga (8s) para evitar el 429 ---
        time.sleep(8)
        
    # Al terminar el bucle, guardamos todo junto
    if datos_totales:
        df = pd.DataFrame(datos_totales)
        df.to_csv(archivo_salida, index=False, encoding='utf-8-sig')
        print(f"\n✅ ¡Completado! Dataset consolidado en '{archivo_salida}' con {len(df)} registros.")
    else:
        print("\n❌ No se extrajo ningún dato.")

# ==========================================
# EJECUCIÓN DEL SCRIPT
# ==========================================
if __name__ == "__main__":
    API_KEY = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJyaXNxdWV6YWRyaWFAZ21haWwuY29tIiwianRpIjoiYzEzYzMzNWEtNmNkYy00Yjk2LWIyMjQtNzhiODc4NmY1NDlhIiwiZXhwIjoxODAzNTc4OTcyLCJpc3MiOiJBRU1FVCIsImlhdCI6MTc5NDkzODk3MiwidXNlcklkIjoiYzEzYzMzNWEtNmNkYy00Yjk2LWIyMjQtNzhiODc4NmY1NDlhIiwicm9sZSI6IiJ9.xmM4s08X4q2RmbOsyuOdZhevktSq0QPKF1MO8bhBF5I"
    
    # Ya puedes pedir el año entero; el código lo cortará solo
    descargar_clima_aemet_anual("2020-01-01", "2020-12-31", API_KEY, "dataset_clima_2020.csv")