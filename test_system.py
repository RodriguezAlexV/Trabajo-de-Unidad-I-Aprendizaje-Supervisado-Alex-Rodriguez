"""
Script de Prueba para ML Analytics Platform
Verifica que todos los componentes estén funcionando correctamente
"""

import os
import sys

def check_files():
    """Verifica que todos los archivos necesarios existan"""
    print("=" * 50)
    print("1. VERIFICANDO ESTRUCTURA DE ARCHIVOS")
    print("=" * 50)
    
    required_files = {
        'app.py': 'Archivo principal de Flask',
        'templates/index.html': 'Template HTML',
        'static/css/estilos.css': 'Archivo de estilos',
    }
    
    all_ok = True
    for file_path, description in required_files.items():
        if os.path.exists(file_path):
            print(f"✓ {file_path} - {description}")
        else:
            print(f"✗ {file_path} - FALTA!")
            all_ok = False
    
    return all_ok

def check_dependencies():
    """Verifica que todas las dependencias estén instaladas"""
    print("\n" + "=" * 50)
    print("2. VERIFICANDO DEPENDENCIAS")
    print("=" * 50)
    
    required_packages = [
        'flask',
        'pandas',
        'numpy',
        'sklearn'
    ]
    
    all_ok = True
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package} instalado")
        except ImportError:
            print(f"✗ {package} NO instalado!")
            all_ok = False
    
    return all_ok

def check_csv():
    """Verifica si existe el archivo CSV de ejemplo"""
    print("\n" + "=" * 50)
    print("3. VERIFICANDO DATOS DE EJEMPLO")
    print("=" * 50)
    
    if os.path.exists('datos_ejemplo.csv'):
        print("✓ datos_ejemplo.csv encontrado")
        try:
            import pandas as pd
            df = pd.read_csv('datos_ejemplo.csv')
            print(f"  - Filas: {len(df)}")
            print(f"  - Columnas: {list(df.columns)}")
            print(f"  - Tipos de datos:")
            for col, dtype in df.dtypes.items():
                print(f"    • {col}: {dtype}")
            return True
        except Exception as e:
            print(f"✗ Error al leer CSV: {e}")
            return False
    else:
        print("⚠ datos_ejemplo.csv no encontrado (opcional)")
        return True

def test_flask_imports():
    """Prueba que Flask y todas las funciones se importen correctamente"""
    print("\n" + "=" * 50)
    print("4. PROBANDO IMPORTS DE FLASK")
    print("=" * 50)
    
    try:
        from flask import Flask, render_template, request, jsonify
        print("✓ Flask imports OK")
        
        import pandas as pd
        import numpy as np
        from sklearn.model_selection import train_test_split
        from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
        from sklearn.tree import DecisionTreeRegressor
        from sklearn.neighbors import KNeighborsRegressor
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
        print("✓ Scikit-learn imports OK")
        
        return True
    except Exception as e:
        print(f"✗ Error en imports: {e}")
        return False

def show_instructions():
    """Muestra instrucciones para ejecutar la aplicación"""
    print("\n" + "=" * 50)
    print("5. INSTRUCCIONES DE USO")
    print("=" * 50)
    
    print("""
Para ejecutar la aplicación:

1. Ejecuta el servidor Flask:
   python app.py

2. Abre tu navegador en:
   http://127.0.0.1:5000
   o
   http://localhost:5000

3. Pasos para usar la aplicación:
   a) Carga el archivo 'datos_ejemplo.csv'
   b) Selecciona 'calificacion_final' como Target
   c) Marca 'edad', 'experiencia', 'horas_estudio' como Features
   d) Haz clic en "Entrenar" en cualquier algoritmo
   e) Observa los resultados

4. Si hay problemas:
   - Abre la consola del navegador (F12)
   - Verifica errores en la terminal de Flask
   - Revisa la 'Guía de Depuración'
""")

def main():
    """Función principal"""
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 10 + "ML ANALYTICS PLATFORM - VERIFICACIÓN" + " " * 11 + "║")
    print("╚" + "═" * 58 + "╝")
    print()
    
    results = []
    
    # Ejecutar verificaciones
    results.append(("Archivos", check_files()))
    results.append(("Dependencias", check_dependencies()))
    results.append(("CSV Ejemplo", check_csv()))
    results.append(("Imports", test_flask_imports()))
    
    # Resumen
    print("\n" + "=" * 50)
    print("RESUMEN DE VERIFICACIÓN")
    print("=" * 50)
    
    all_passed = True
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("✓✓✓ TODAS LAS VERIFICACIONES PASARON ✓✓✓")
        print("¡Tu aplicación está lista para ejecutarse!")
        show_instructions()
    else:
        print("✗✗✗ ALGUNAS VERIFICACIONES FALLARON ✗✗✗")
        print("\nSoluciones:")
        print("- Archivos faltantes: Crea los archivos indicados")
        print("- Dependencias faltantes: pip install -r requirements.txt")
        print("- Errores de import: Verifica la versión de Python (3.8+)")
    print("=" * 50)

if __name__ == '__main__':
    main()