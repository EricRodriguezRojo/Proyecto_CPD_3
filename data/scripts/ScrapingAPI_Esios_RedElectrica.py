import requests
import pandas as pd

def descargar_historico_esios(indicador, api_key, fecha_inicio, fecha_fin, archivo_salida):
    """
    Descarga una serie temporal de ESIOS y la formatea en filas limpias.
    Las fechas deben tener formato YYYY-MM-DD.
    """
    # 1. Modificamos la URL para incluir un rango de fechas histórico
    url = f"https://api.esios.ree.es/indicators/{indicador}?start_date={fecha_inicio}T00:00:00&end_date={fecha_fin}T23:59:59&time_trunc=hour&time_agg=avg"
    
    headers = {
        'Accept': 'application/json; application/vnd.esios-api-v1+json',
        'x-api-key': api_key
    }
    
    print(f"Descargando datos desde {fecha_inicio} hasta {fecha_fin}...")
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status() 
        
        data = response.json()
        
        # 2. Vamos directamente a la lista de valores, ignorando la "basura" del JSON
        # La estructura de ESIOS es: {"indicator": {"values": [lista de datos]}}
        valores = data['indicator']['values']
        
        # 3. Al pasarle directamente la lista interna, Pandas crea una fila por cada dato
        df = pd.DataFrame(valores)
        
        # 4. Nos quedamos solo con las columnas que realmente sirven para entrenar la IA
        if not df.empty:
            df = df[['value', 'datetime', 'geo_name']]
            # Renombramos para que quede más profesional
            df.columns = ['Valor', 'Fecha', 'Zona_Geografica']
            df = df[df['Zona_Geografica'].isin(['España', 'Península'])]
            
            df.to_csv(archivo_salida, index=False, encoding='utf-8-sig')
            print(f"✅ ¡Éxito! Se han guardado {len(df)} filas históricas en '{archivo_salida}'.")
        else:
            print("⚠️ La API no devolvió datos para estas fechas.")
            
    except requests.exceptions.RequestException as e:
        print(f"❌ Error de conexión: {e}")
    except KeyError:
        print("❌ Error: La estructura del JSON no es la esperada. Verifica el indicador.")

# ==========================================
# EJECUCIÓN DEL SCRIPT
# ==========================================
if __name__ == "__main__":
    MI_TOKEN = "66fae0f426cd1c105cd6a6e75f660c322ad5ea680511778014f69654b55a9630"
    
    # ID 1001 = Precio de la energía. Puedes probar con meses enteros o un año completo.
    FECHA_INICIO = "2025-01-01" 
    FECHA_FIN = "2025-12-31" 
    
    indicadores_tfm = {
        #600: "precio_energia",
        #1295: "generacion_solar",
        #551: "generacion_eolica",
        1775: "demanda_electrica"
    }
    
    for id_ind, nombre in indicadores_tfm.items():
        archivo = f"dataset_{nombre}_{FECHA_INICIO[:4]}.csv"
        print(f"\n--- Procesando indicador: {nombre} (ID: {id_ind}) ---")
        descargar_historico_esios(id_ind, MI_TOKEN, FECHA_INICIO, FECHA_FIN, archivo)