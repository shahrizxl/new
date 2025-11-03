import os
from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
from supabase import create_client, Client
from dotenv import load_dotenv
from nlp_utils import analyze_message 
from predictor import predict_all_horizons 
import datetime


# --- ENVIRONMENT SETUP ---
basedir = os.path.abspath(os.path.dirname(__file__))
load_dotenv(os.path.join(basedir, '.env'))

# --- Flask Setup ---
app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY")

# --- Supabase Setup ---
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# --- UTILITIES ---
def format_datetime(value, format_string='%Y-%m-%d'):
    """Format a datetime string into a short date string."""
    if not value:
        return ""
    try:
        dt_object = datetime.datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        return dt_object.strftime(format_string)
    except Exception:
        return str(value).split('T')[0]

app.jinja_env.filters['datetimeformat'] = format_datetime

# --- ROUTES ---
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '').strip()
        try:
            supabase.auth.sign_up({"email": email, "password": password})
            return redirect(url_for('login', message='Registration successful! Please log in.'))
        except Exception as e:
            return render_template('register.html', error=f'Registration failed: {e}')
    return render_template('register.html')

@app.route('/', methods=['GET', 'POST'])
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '').strip()
        try:
            user_data = supabase.auth.sign_in_with_password({"email": email, "password": password})
            session['user'] = user_data.user.id
            print(f"✅ Logged in as: {session['user']}")
            return redirect(url_for('dashboard'))
        except Exception as e:
            print("❌ Login error:", e)
            return render_template('login.html', error='Invalid email or password.')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

# --- DASHBOARD ROUTE ---
@app.route('/dashboard', methods=['GET', 'POST'])
def dashboard():
    user_id = session.get('user')
    if not user_id:
        return redirect(url_for('login'))

    transactions = []

    # --- POST: Add new transaction ---
    if request.method == 'POST':
        message = request.form.get('message', '').strip()
        if message:
            parsed_transactions = analyze_message(message) or []
            print("Analyzed transactions:", parsed_transactions)
            for t in parsed_transactions:
                if t.get('amount') and t.get('type') != 'unknown':
                    try:
                        supabase.table('transactions').insert({
                            "user_id": user_id,
                            "description": message,
                            "type": t['type'],
                            "amount": t['amount'],
                            "category": t.get('category')
                        }).execute()
                        print(f"✅ Inserted transaction: {t} for user {user_id}")
                    except Exception as e:
                        print(f"❌ Failed to insert transaction: {e}")
        return redirect(url_for('dashboard'))

    # --- GET: Fetch user transactions ---
    try:
        res = supabase.table('transactions').select('*').eq('user_id', user_id).execute()
        transactions = res.data or []
    except Exception as e:
        print("Supabase fetch error:", e)
        transactions = []

    # --- Convert transactions to DataFrame for ML/Summary ---
    df = pd.DataFrame(transactions) if transactions else pd.DataFrame(columns=['created_at', 'amount', 'category', 'type'])
    if not df.empty:
        if 'created_at' in df.columns:
            df.rename(columns={'created_at': 'date'}, inplace=True)
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce', utc=True)
            df.dropna(subset=['date', 'amount'], inplace=True)
            df.sort_values(by='date', inplace=True)
        
    # --- RUN PREDICTION --- 
    prediction_message, next_day, next_week, next_month, metrics = predict_all_horizons(df) 

    # --- Prepare transactions for display ---
    transactions_list = sorted(transactions, key=lambda t: t.get('created_at', ''), reverse=True)[:60]
    total_expense = sum(t['amount'] for t in transactions_list if t['type'] == 'expense')
    total_income = sum(t['amount'] for t in transactions_list if t['type'] == 'income')

    return render_template(
        'dashboard.html',
        transactions=transactions_list,
        total_expense=total_expense,
        total_income=total_income,
        prediction_message=prediction_message,
        next_day=f"{next_day:,.2f}",
        next_week=f"{next_week:,.2f}",
        next_month=f"{next_month:,.2f}",
        metrics=metrics, 
    )

@app.route('/delete/<int:transaction_id>', methods=['POST'])
def delete_transaction(transaction_id):
    user_id = session.get('user')
    if not user_id:
        return redirect(url_for('login'))
    try:
        supabase.table('transactions').delete().eq('id', transaction_id).eq('user_id', user_id).execute()
    except Exception as e:
        print(f"❌ Failed to delete transaction ID {transaction_id}: {e}")
    return redirect(url_for('dashboard'))

if __name__ == '__main__':
    app.run(debug=True)
