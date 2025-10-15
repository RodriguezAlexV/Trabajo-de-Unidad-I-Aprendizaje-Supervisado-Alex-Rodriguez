from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
import traceback
import io
import base64

app = Flask(__name__)

# Variable global para almacenar datos
data_store = {}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No se encontró archivo'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No se seleccionó archivo'}), 400
        
        # Leer CSV
        df = pd.read_csv(file)
        
        # Guardar en memoria
        data_store['df'] = df
        data_store['columns'] = df.columns.tolist()
        
        # Identificar columnas numéricas
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_columns = [col for col in df.columns if col not in numeric_columns]
        
        # Información del dataset
        info = {
            'columns': df.columns.tolist(),
            'numeric_columns': numeric_columns,
            'non_numeric_columns': non_numeric_columns,
            'rows': len(df),
            'dtypes': df.dtypes.astype(str).to_dict(),
            'preview': df.head(10).to_dict('records'),
            'stats': df.describe().to_dict()
        }
        
        return jsonify(info)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def generate_tree_text(model, feature_names):
    """Genera representación en texto del árbol"""
    tree_rules = export_text(model, feature_names=feature_names)
    return tree_rules

@app.route('/train/<algorithm>', methods=['POST'])
def train_model(algorithm):
    try:
        if 'df' not in data_store:
            return jsonify({'error': 'No hay datos cargados'}), 400
        
        df = data_store['df'].copy()
        params = request.json
        
        target = params.get('target')
        features = params.get('features', [])
        test_size = params.get('test_size', 0.2)
        
        if not target or not features:
            return jsonify({'error': 'Debe seleccionar target y features'}), 400
        
        if target not in df.columns:
            return jsonify({'error': f'La columna {target} no existe en los datos'}), 400
        
        # Verificar que las features existan
        for feature in features:
            if feature not in df.columns:
                return jsonify({'error': f'La columna {feature} no existe en los datos'}), 400
        
        # Seleccionar solo columnas numéricas
        X = df[features].select_dtypes(include=[np.number])
        
        if X.empty or X.shape[1] == 0:
            return jsonify({'error': 'Las features seleccionadas no contienen datos numéricos'}), 400
        
        y = df[target]
        
        # Verificar que y sea numérico para regresión
        if algorithm != 'logistica' and not np.issubdtype(y.dtype, np.number):
            return jsonify({'error': 'La variable objetivo debe ser numérica para regresión'}), 400
        
        # Eliminar filas con valores faltantes
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]
        
        if len(X) == 0:
            return jsonify({'error': 'No hay suficientes datos después de eliminar valores faltantes'}), 400
        
        # Dividir datos
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        
        # Escalar datos
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        results = {}
        
        if algorithm == 'lineal':
            model = LinearRegression()
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            results = {
                'mse': float(mean_squared_error(y_test, y_pred)),
                'r2': float(r2_score(y_test, y_pred)),
                'coefficients': {str(f): float(c) for f, c in zip(X.columns, model.coef_)},
                'intercept': float(model.intercept_),
                'predictions': [float(p) for p in y_pred[:20]],
                'actual': [float(a) for a in y_test[:20].values]
            }
        
        elif algorithm == 'logistica':
            model = LogisticRegression(max_iter=1000, random_state=42)
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            coef_dict = {}
            if len(model.classes_) == 2:
                coef_dict = {str(f): float(c) for f, c in zip(X.columns, model.coef_[0])}
            else:
                for i, coef_array in enumerate(model.coef_):
                    for j, f in enumerate(X.columns):
                        coef_dict[f'{f}_class_{i}'] = float(coef_array[j])
            
            results = {
                'accuracy': float(accuracy_score(y_test, y_pred)),
                'coefficients': coef_dict,
                'intercept': float(model.intercept_[0]) if len(model.classes_) == 2 else [float(i) for i in model.intercept_],
                'predictions': [str(p) for p in y_pred[:20]],
                'actual': [str(a) for a in y_test[:20].values],
                'classes': [str(c) for c in model.classes_]
            }
        
        elif algorithm == 'ridge':
            alpha = params.get('alpha', 1.0)
            model = Ridge(alpha=alpha, random_state=42)
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            results = {
                'mse': float(mean_squared_error(y_test, y_pred)),
                'r2': float(r2_score(y_test, y_pred)),
                'alpha': float(alpha),
                'coefficients': {str(f): float(c) for f, c in zip(X.columns, model.coef_)},
                'intercept': float(model.intercept_),
                'predictions': [float(p) for p in y_pred[:20]],
                'actual': [float(a) for a in y_test[:20].values]
            }
        
        elif algorithm == 'lasso':
            alpha = params.get('alpha', 1.0)
            model = Lasso(alpha=alpha, random_state=42, max_iter=2000)
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            results = {
                'mse': float(mean_squared_error(y_test, y_pred)),
                'r2': float(r2_score(y_test, y_pred)),
                'alpha': float(alpha),
                'coefficients': {str(f): float(c) for f, c in zip(X.columns, model.coef_)},
                'intercept': float(model.intercept_),
                'predictions': [float(p) for p in y_pred[:20]],
                'actual': [float(a) for a in y_test[:20].values]
            }
        
        elif algorithm == 'cart':
            max_depth = params.get('max_depth', 5)
            model = DecisionTreeRegressor(max_depth=max_depth, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Generar representación textual del árbol
            tree_text = generate_tree_text(model, X.columns.tolist())
            
            results = {
                'mse': float(mean_squared_error(y_test, y_pred)),
                'r2': float(r2_score(y_test, y_pred)),
                'max_depth': int(max_depth),
                'feature_importance': {str(f): float(imp) for f, imp in zip(X.columns, model.feature_importances_)},
                'predictions': [float(p) for p in y_pred[:20]],
                'actual': [float(a) for a in y_test[:20].values],
                'tree_text': tree_text,
                'n_leaves': int(model.get_n_leaves()),
                'tree_depth': int(model.get_depth())
            }
        
        elif algorithm == 'knn':
            n_neighbors = params.get('n_neighbors', 5)
            n_neighbors = min(n_neighbors, len(X_train) - 1)
            model = KNeighborsRegressor(n_neighbors=n_neighbors)
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            results = {
                'mse': float(mean_squared_error(y_test, y_pred)),
                'r2': float(r2_score(y_test, y_pred)),
                'n_neighbors': int(n_neighbors),
                'predictions': [float(p) for p in y_pred[:20]],
                'actual': [float(a) for a in y_test[:20].values]
            }
        
        elif algorithm == 'neural':
            hidden_layers = params.get('hidden_layers', [100, 50])
            model = MLPRegressor(hidden_layer_sizes=tuple(hidden_layers), max_iter=2000, random_state=42, early_stopping=True)
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            results = {
                'mse': float(mean_squared_error(y_test, y_pred)),
                'r2': float(r2_score(y_test, y_pred)),
                'hidden_layers': hidden_layers,
                'n_iterations': int(model.n_iter_),
                'predictions': [float(p) for p in y_pred[:20]],
                'actual': [float(a) for a in y_test[:20].values]
            }
        
        else:
            return jsonify({'error': f'Algoritmo no reconocido: {algorithm}'}), 400
        
        return jsonify(results)
    
    except Exception as e:
        error_trace = traceback.format_exc()
        print(f"Error en train_model: {error_trace}")
        return jsonify({'error': f'Error interno: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)