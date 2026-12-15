from pathlib import Path
import pickle
import math
import os
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)
BASE = Path(__file__).resolve().parent
with open(BASE / 'insurance_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open(BASE / 'feature_columns.pkl', 'rb') as f:
    columns = list(pickle.load(f))

# Verify these mappings against the encoders in your training notebook.
SEX = {'female': 0, 'male': 1}
SMOKER = {'no': 0, 'yes': 1}
REGION = {'northeast': 0, 'northwest': 1, 'southeast': 2, 'southwest': 3}

@app.route('/', methods=['GET', 'POST'])
def index():
    values = {'age': '25', 'bmi': '24.5', 'children': '0', 'sex': 'male', 'smoker': 'no', 'region': 'southwest'}
    prediction = error = None
    if request.method == 'POST':
        values.update({key: request.form.get(key, '') for key in values})
        try:
            age, bmi, children = int(values['age']), float(values['bmi']), int(values['children'])
            if not (18 <= age <= 64 and 15 <= bmi <= 54 and 0 <= children <= 5):
                raise ValueError('Enter age 18–64, BMI 15–54 and children 0–5.')
            row = {'age': age, 'sex': SEX[values['sex']], 'bmi': bmi, 'children': children, 'smoker': SMOKER[values['smoker']], 'region': REGION[values['region']]}
            if 'region' not in columns:
                row.pop('region')
                for region in REGION:
                    if 'region_' + region in columns:
                        row['region_' + region] = int(values['region'] == region)
            if 'children' not in columns:
                row.pop('children')
            if set(columns) != set(row):
                raise ValueError('Saved feature columns do not match the six expected inputs.')
            X = pd.DataFrame([row], columns=columns)
            result = float(model.predict(X if hasattr(model, 'feature_names_in_') else X.to_numpy())[0])
            if not math.isfinite(result) or result < 0:
                raise ValueError('The model returned an invalid estimate.')
            # Set USD_TO_INR to a verified rate if the training target is USD.
            rate = float(os.environ.get('USD_TO_INR', '1'))
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError('Invalid currency conversion rate.')
            whole, fraction = f'{result * rate:.2f}'.split('.')
            tail = whole[-3:]
            head = whole[:-3]
            groups = []
            while head:
                groups.insert(0, head[-2:])
                head = head[:-2]
            prediction = ','.join(groups + [tail]) + '.' + fraction
        except (ValueError, KeyError) as exc:
            error = str(exc)
    return render_template('index.html', values=values, prediction=prediction, error=error, currency_configured=os.environ.get('USD_TO_INR') is not None, has_children='children' in columns)

if __name__ == '__main__':
    app.run(debug=False)
