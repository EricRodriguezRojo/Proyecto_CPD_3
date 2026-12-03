from playwright.sync_api import sync_playwright
import pandas as pd
import random
import time

def scrapear_precios_suelo(url_busqueda, archivo_salida):
    with sync_playwright() as p:
        # headless=False abre el navegador visible para que veas qué hace. 
        # Ponlo a True cuando ya funcione perfecto para que vaya en segundo plano.
        browser = p.chromium.launch(headless=False)
        page = browser.new_page()
        
        print(f"Navegando a la web inmobiliaria...")
        page.goto(url_busqueda)
        
        # 1. Simular comportamiento humano para no ser bloqueados
        time.sleep(random.uniform(2, 5))
        
        # 2. Localizar los elementos HTML (ESTO DEBES CAMBIARLO SEGÚN LA WEB)
        # Tienes que inspeccionar la web (F12) y ver qué clase tienen los precios y m2
        # Ejemplo figurado:
        precios_html = page.locator('.item-price').all_inner_texts()
        metros_html = page.locator('.item-detail').all_inner_texts()
        
        # 3. Limpiar los datos básicos
        datos = []
        for precio, metros in zip(precios_html, metros_html):
            datos.append({
                'Precio_Crudo': precio.replace('\n', ' ').strip(),
                'Metros_Crudos': metros.replace('\n', ' ').strip()
            })
            
        # 4. Guardar a CSV
        if datos:
            df = pd.DataFrame(datos)
            df.to_csv(archivo_salida, index=False, encoding='utf-8-sig')
            print(f"✅ {len(datos)} parcelas extraídas y guardadas en {archivo_salida}")
        else:
            print("❌ No se encontraron datos. Revisa los selectores CSS.")
            
        browser.close()

# EJEMPLO DE USO:
if __name__ == "__main__":
    URL = "https://www.google.com" # Cambia esto por la URL de búsqueda del portal
    scrapear_precios_suelo(URL, "precio_suelo_industrial.csv")