from flask import Flask, render_template, request, redirect, url_for, flash
import os
import pandas as pd
from joblib import load
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)
app.secret_key = os.urandom(24)

# Load saved model pipeline on startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model', 'loan_model.pkl')
model = None
try:
    model = load(MODEL_PATH)
    print(f"Loaded model pipeline from: {MODEL_PATH}")
except Exception as e:
    print(f"Could not load model pipeline at {MODEL_PATH}: {e}")


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['GET'])
def predict_form():
    # Render the HTML form for user input
    return render_template('form.html')


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        flash('Model not loaded. Please train the model first.')
        return redirect(url_for('index'))

    # Collect all form fields; map to the model's expected input columns.
    form_vals = {
        'person_name': request.form.get('person_name'),
        'person_age': request.form.get('person_age'),
        'person_gender': request.form.get('person_gender'),
        'person_education': request.form.get('person_education'),
        'person_income': request.form.get('person_income'),
        'person_emp_exp': request.form.get('person_emp_exp'),
        'person_home_ownership': request.form.get('person_home_ownership'),
        'loan_amnt': request.form.get('loan_amnt'),
        'loan_intent': request.form.get('loan_intent'),
        'loan_int_rate': request.form.get('loan_int_rate'),
        'loan_percent_income': request.form.get('loan_percent_income'),
        'cb_person_cred_hist_length': request.form.get('cb_person_cred_hist_length'),
        'credit_score': request.form.get('credit_score'),
        'previous_loan_defaults_on_file': request.form.get('previous_loan_defaults_on_file')
    }

    # Convert numeric fields to floats/ints where appropriate
    numeric_fields = ['person_age', 'person_income', 'person_emp_exp', 'loan_amnt', 'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length', 'credit_score']
    for nf in numeric_fields:
        val = form_vals.get(nf)
        try:
            form_vals[nf] = float(val) if val is not None and val != '' else pd.NA
        except Exception:
            form_vals[nf] = pd.NA

    # Build the DataFrame for the model. Use exactly the columns the preprocessor expects.
    model_input_cols = [
        'person_age',
        'person_gender',
        'person_education',
        'person_income',
        'person_emp_exp',
        'person_home_ownership',
        'loan_amnt',
        'loan_intent',
        'loan_int_rate',
        'loan_percent_income',
        'cb_person_cred_hist_length',
        'credit_score',
        'previous_loan_defaults_on_file'
    ]

    data = {col: form_vals.get(col, pd.NA) for col in model_input_cols}
    X_user = pd.DataFrame([data])

    # Predict using the loaded pipeline (it includes preprocessing)
    try:
        pred = model.predict(X_user)
        result = pred[0]
        # Map numeric prediction to human-readable label (assumes 1 == approved)
        try:
            result_label = 'Approved' if int(result) == 1 else 'Rejected'
        except Exception:
            result_label = str(result)

        # Try to get probability for the positive class
        prob_val = None
        try:
            proba = model.predict_proba(X_user)
            # If two columns, assume column 1 is positive class probability
            if proba.shape[1] == 2:
                prob_val = float(proba[0, 1])
            else:
                prob_val = float(proba[0, 0])
        except Exception:
            prob_val = None

        # --- Logging prediction to data/predictions_log.csv ---
        try:
            log_dir = os.path.join(os.path.dirname(__file__), 'data')
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, 'predictions_log.csv')

            log_row = {
                'person_age': form_vals.get('person_age'),
                'person_gender': form_vals.get('person_gender'),
                'person_education': form_vals.get('person_education'),
                'person_income': form_vals.get('person_income'),
                'person_emp_exp': form_vals.get('person_emp_exp'),
                'person_home_ownership': form_vals.get('person_home_ownership'),
                'loan_amnt': form_vals.get('loan_amnt'),
                'loan_intent': form_vals.get('loan_intent'),
                'loan_int_rate': form_vals.get('loan_int_rate'),
                'loan_percent_income': form_vals.get('loan_percent_income'),
                'cb_person_cred_hist_length': form_vals.get('cb_person_cred_hist_length'),
                'credit_score': form_vals.get('credit_score'),
                'previous_loan_defaults_on_file': form_vals.get('previous_loan_defaults_on_file'),
                'prediction': int(result) if (result is not None and str(result) != 'nan') else pd.NA,
                'probability': float(prob_val) if (prob_val is not None) else pd.NA
            }

            df_log_row = pd.DataFrame([log_row])
            write_header = not os.path.exists(log_path)
            df_log_row.to_csv(log_path, mode='a', index=False, header=write_header)
        except Exception as e:
            # Logging should not break prediction flow; print for debugging
            print(f"Failed to write prediction log: {e}")

        return render_template('result.html', result=result_label, probability=prob_val)
    except Exception as e:
        flash(f'Prediction failed: {e}')
        return redirect(url_for('predict_form'))


@app.route('/dashboard')
def dashboard():
    """Generate dashboard charts and render dashboard page.

    Charts are saved under the `static/` folder so they can be served by Flask.
    """
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'loan_data.csv')
    if not os.path.exists(data_path):
        flash('Dataset not found for dashboard. Please ensure data/loan_data.csv exists.')
        return redirect(url_for('index'))

    df = pd.read_csv(data_path)

    static_dir = os.path.join(os.path.dirname(__file__), 'static')
    os.makedirs(static_dir, exist_ok=True)

    # Bar chart: approvals vs rejections (assumes loan_status with 1==approved, 0==rejected)
    try:
        status_map = df['loan_status'].map({1: 'Approved', 0: 'Rejected'})
        counts = status_map.value_counts()
    except Exception:
        # Fallback: try values directly
        counts = df['loan_status'].value_counts()

    bar_path = os.path.join(static_dir, 'dashboard_bar.png')
    plt.figure(figsize=(6, 4))
    # Ensure consistent order
    counts = counts.reindex(['Approved', 'Rejected']).fillna(0)
    colors = ['#28a745', '#dc3545']
    counts.plot(kind='bar', color=colors)
    plt.title('Loan Approvals vs Rejections')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(bar_path, dpi=150)
    plt.close()

    # Pie chart: loan intent distribution
    pie_path = os.path.join(static_dir, 'dashboard_pie.png')
    plt.figure(figsize=(6, 6))
    intent_counts = df['loan_intent'].value_counts()
    intent_counts.plot(kind='pie', autopct='%1.1f%%', startangle=140)
    plt.ylabel('')
    plt.title('Loan Intent Distribution')
    plt.tight_layout()
    plt.savefig(pie_path, dpi=150)
    plt.close()

    return render_template('dashboard.html', bar_image='/static/dashboard_bar.png', pie_image='/static/dashboard_pie.png')


@app.route('/admin')
def admin():
    """Admin page with multiple charts: approvals pie, intent bar, credit score histogram."""
    # Read from predictions log instead of original dataset
    log_path = os.path.join(os.path.dirname(__file__), 'data', 'predictions_log.csv')
    if not os.path.exists(log_path):
        return "No predictions yet. Submit some forms first!"

    df = pd.read_csv(log_path)
    if df.empty:
        return "No predictions yet. Submit some forms first!"
    static_dir = os.path.join(os.path.dirname(__file__), 'static')
    os.makedirs(static_dir, exist_ok=True)

    # Pie chart: Approved vs Rejected
    try:
        status_map = df['loan_status'].map({1: 'Approved', 0: 'Rejected'})
        counts = status_map.value_counts()
    except Exception:
        counts = df['loan_status'].value_counts()

    pie_path = os.path.join(static_dir, 'admin_pie.png')
    plt.figure(figsize=(5,5))
    counts = counts.reindex(['Approved', 'Rejected']).fillna(0)
    counts.plot(kind='pie', autopct='%1.1f%%', colors=['#28a745','#dc3545'], startangle=140)
    plt.ylabel('')
    plt.title('Approved vs Rejected')
    plt.tight_layout()
    plt.savefig(pie_path, dpi=150)
    plt.close()

    # Bar chart: loan intent distribution
    bar_path = os.path.join(static_dir, 'admin_bar_intent.png')
    plt.figure(figsize=(7,4))
    intent_counts = df['loan_intent'].value_counts()
    intent_counts.plot(kind='bar', color='#0d6efd')
    plt.xticks(rotation=45, ha='right')
    plt.title('Loan Intent Distribution')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(bar_path, dpi=150)
    plt.close()

    # Histogram: credit score distribution
    hist_path = os.path.join(static_dir, 'admin_hist_credit.png')
    plt.figure(figsize=(7,4))
    plt.hist(df['credit_score'].dropna(), bins=20, color='#0d6efd', edgecolor='white')
    plt.title('Credit Score Distribution')
    plt.xlabel('Credit Score')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(hist_path, dpi=150)
    plt.close()

    return render_template('admin.html', pie_image='/static/admin_pie.png', bar_image='/static/admin_bar_intent.png', hist_image='/static/admin_hist_credit.png')


if __name__ == '__main__':
    app.run(debug=True)
