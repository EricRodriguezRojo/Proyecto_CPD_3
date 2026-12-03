import requests
import pandas as pd

def descargar_poblacion_ine(id_tabla, archivo_salida):
    """Descarga datos del INE filtrando desde 2020 en adelante."""
    
    # MODIFICACIÓN 1: añadimos &nult=24 para bajar solo los últimos 24 periodos (rápido y sin timeouts)
    url = f"https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/{id_tabla}?tip=AM&nult=24"
    
    print(f"Conectando a la API del INEbase (Tabla {id_tabla})...")
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        datos = response.json()
        
        registros = []
        for serie in datos:
            nombre_serie = serie.get('Nombre', '')
            for valor in serie.get('Data', []):
                registros.append({
                    'Municipio_Detalle': nombre_serie,
                    'Año': valor.get('Anyo'),
                    'Periodo': valor.get('T3_Periodo') or (pd.to_datetime(valor.get('Fecha'), unit='ms').strftime('%Y-%m-%d') if valor.get('Fecha') else valor.get('FK_Periodo')),  # Útil si la tabla es trimestral (EPA)
                    'Valor': valor.get('Valor')
                })
                
        df = pd.DataFrame(registros)
        
        # MODIFICACIÓN 2: guardamos de 2020 en adelante en vez de solo el último año
        df_filtrado = df[df['Año'] >= 2020]
        
        df_filtrado.to_csv(archivo_salida, index=False, encoding='utf-8-sig')
        print(f"✅ ¡Éxito! {len(df_filtrado)} filas guardadas en '{archivo_salida}' (años: {sorted(df_filtrado['Año'].dropna().unique())}).")
        
    except Exception as e:
        print(f"❌ Error al conectar con el INE: {e}")

if __name__ == "__main__":
    tablas_ine = {
        #"79278":  "dataset_poblacion_provincias_ine.csv",
        #"65349": "dataset_tasa_paro_provincias_ine.csv",
        #"66636": "dataset_nivel_estudios_ine.csv",
        "1489":  "dataset_envejecimiento_provincias_ine.csv",
    }

    for id_tabla, archivo in tablas_ine.items():
        descargar_poblacion_ine(id_tabla, archivo)