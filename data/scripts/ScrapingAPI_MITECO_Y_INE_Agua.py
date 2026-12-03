import os
import requests
import pandas as pd

os.makedirs("datos_agua", exist_ok=True)

def descargar_y_diagnosticar_agua(id_tabla="53454", archivo_salida="datos_agua/dataset_consumo_agua_ine.csv"):
    url = f"https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/{id_tabla}?tip=AM"
    print(f"Consultando {url} ...")
    
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    datos = resp.json()
    
    print(f"Series recibidas: {len(datos)}")
    
    if not datos:
        print("⚠️ La tabla no ha devuelto series. Buscando tablas de agua activas en el INE...")
        buscar_tablas_agua_ine()
        return

    # Mostramos la primera serie para ver exactamente qué campos trae el INE
    print("Ejemplo de primera serie:", datos[0].get("Nombre"))
    primer_data = datos[0].get("Data", [])
    print("Ejemplo de primer dato bruto:", primer_data[0] if primer_data else "Sin datos en 'Data'")

    registros = []
    for serie in datos:
        nombre = serie.get("Nombre", "")
        for valor in serie.get("Data", []):
            registros.append({
                "Indicador_Territorio": nombre,
                "Año": valor.get("Anyo"),
                "Fecha_raw": valor.get("Fecha"),
                "Periodo": valor.get("T3_Periodo"),
                "Valor": valor.get("Valor")
            })

    df = pd.DataFrame(registros)
    
    if df.empty:
        print("⚠️ Las series vienen sin registros en 'Data'. Buscando tablas de agua activas en el INE...")
        buscar_tablas_agua_ine()
        return

    # Guardamos TODO sin filtrar por años para no perder filas
    df.to_csv(archivo_salida, index=False, encoding="utf-8-sig")
    print(f"✅ Guardado '{archivo_salida}' con {len(df)} filas.")
    print(df.head(5))

def buscar_tablas_agua_ine():
    r = requests.get("https://servicios.ine.es/wstempus/js/ES/OPERACIONES_DISPONIBLES", timeout=60)
    r.raise_for_status()
    ops = [op for op in r.json() if "agua" in op.get("Nombre", "").lower()]
    for op in ops:
        print(f"\nOperación encontrada: [{op['Id']}] {op['Nombre']}")
        rt = requests.get(f"https://servicios.ine.es/wstempus/js/ES/TABLAS_OPERACION/{op['Id']}", timeout=60)
        if rt.ok:
            for t in rt.json()[:10]:
                print(f"   -> ID Tabla: {t['Id']} | {t['Nombre']}")

if __name__ == "__main__":
    descargar_y_diagnosticar_agua()