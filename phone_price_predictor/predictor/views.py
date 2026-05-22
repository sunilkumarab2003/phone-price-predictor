import os
import pickle
import numpy as np
from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.conf import settings


# ── Load models once at startup ──────────────────────────────────────────────
def _load(filename):
    path = os.path.join(settings.ML_MODELS_DIR, filename)
    with open(path, 'rb') as f:
        return pickle.load(f)

MODELS       = _load('models.pkl')
SCALER       = _load('scaler.pkl')
ACCURACIES   = _load('accuracies.pkl')
FEATURE_NAMES = _load('feature_names.pkl')

PRICE_LABELS = {
    0: ('Budget', 'Low cost phone — great everyday value.', 'success'),
    1: ('Mid-Range', 'Good balance of features and price.', 'info'),
    2: ('Upper Mid-Range', 'Premium features at a fair price.', 'warning'),
    3: ('High-End', 'Flagship performance and cutting-edge specs.', 'danger'),
}

FIELD_META = [
    ('battery_power', 'Battery Power', 'mAh', 501, 1998, 1200,
     'Total energy stored in the battery'),
    ('blue',          'Bluetooth',     '',    0,   1,    1,
     '1 = Has Bluetooth, 0 = No Bluetooth'),
    ('clock_speed',   'Clock Speed',   'GHz', 0.5, 3.0,  2.2,
     'Speed of processor microchips'),
    ('dual_sim',      'Dual SIM',      '',    0,   1,    0,
     '1 = Has Dual SIM, 0 = Single SIM'),
    ('fc',            'Front Camera',  'MP',  8,   48,   16,
     'Front camera megapixels'),
    ('five_g',        '5G Support',    '',    0,   1,    1,
     '1 = Has 5G, 0 = No 5G'),
    ('int_memory',    'Internal Memory','GB', 32,  256,   64,
     'Internal storage in Gigabytes'),
    ('m_dep',         'Mobile Depth',  'cm',  0.1, 1.0,  0.5,
     'Depth/thickness of mobile phone'),
    ('mobile_wt',     'Mobile Weight', 'g',   80,  200,  140,
     'Weight of the mobile phone'),
    ('n_cores',       'Number of Cores','',   1,   8,    4,
     'Number of processor cores'),
    ('pc',            'Primary Camera','MP',  0,   20,   12,
     'Primary (rear) camera megapixels'),
    ('px_height',     'Pixel Height',  'px',  0,   1960, 800,
     'Pixel resolution height'),
    ('px_width',      'Pixel Width',   'px',  500, 1998, 1080,
     'Pixel resolution width'),
    ('ram',           'RAM',           'MB',  256, 3998, 2048,
     'Random Access Memory in Megabytes'),
    ('sc_h',          'Screen Height', 'cm',  5,   19,   12,
     'Screen height of mobile in cm'),
    ('sc_w',          'Screen Width',  'cm',  0,   18,   6,
     'Screen width of mobile in cm'),
    ('talk_time',     'Talk Time',     'hrs', 2,   20,   10,
     'Longest call time on single battery charge'),
    ('three_g',       '3G Support',    '',    0,   1,    1,
     '1 = Has 3G, 0 = No 3G'),
    ('touch_screen',  'Touch Screen',  '',    0,   1,    1,
     '1 = Has Touch Screen, 0 = No Touch Screen'),
    ('wifi',          'WiFi',          '',    0,   1,    1,
     '1 = Has WiFi, 0 = No WiFi'),
]


@login_required
def predict_view(request):
    result = None
    form_values = {}

    if request.method == 'POST':
        try:
            features = []
            for name, *_ in FIELD_META:
                val = float(request.POST.get(name, 0))
                features.append(val)
                form_values[name] = val

            X = np.array(features).reshape(1, -1)
            X_scaled = SCALER.transform(X)

            # Best model prediction (Logistic Regression)
            best_model_name = max(ACCURACIES, key=ACCURACIES.get)
            best_model = MODELS[best_model_name]
            pred_class = int(best_model.predict(X_scaled)[0])

            # All models predictions
            all_preds = {}
            for mname, model in MODELS.items():
                p = int(model.predict(X_scaled)[0])
                all_preds[mname] = {
                    'prediction': p,
                    'label': PRICE_LABELS[p][0],
                    'accuracy': ACCURACIES[mname],
                }

            label, desc, badge = PRICE_LABELS[pred_class]
            sorted_acc = sorted(ACCURACIES.items(), key=lambda x: x[1], reverse=True)

            result = {
                'price_range': pred_class,
                'label': label,
                'description': desc,
                'badge': badge,
                'best_model': best_model_name,
                'best_accuracy': ACCURACIES[best_model_name],
                'all_preds': all_preds,
                'sorted_accuracies': sorted_acc,
            }
        except Exception as e:
            result = {'error': str(e)}

    # Build sorted accuracies for the sidebar (always shown)
    sorted_acc = sorted(ACCURACIES.items(), key=lambda x: x[1], reverse=True)

    context = {
        'fields': FIELD_META,
        'result': result,
        'form_values': form_values,
        'sorted_accuracies': sorted_acc,
        'best_model': max(ACCURACIES, key=ACCURACIES.get),
    }
    return render(request, 'predictor/predict.html', context)
