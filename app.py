from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify, send_file
import pickle, os, csv, io, re
import numpy as np
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm


app = Flask(__name__)
app.secret_key = 'fetal_health_secret_2024'


from flask_mysqldb import MySQL

app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = 'Rubiga.05'
app.config['MYSQL_DB'] = 'fetalguard'
mysql = MySQL(app)


with open('models/gb_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('models/feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

# ── In-memory DB ──────────────────────────────────────────
users = {'admin': {'password': 'admin123', 'role': 'doctor', 'name': 'Dr. Admin'}}
patient_counter = [3]

def _vals(baseline, acc, stv, ltv, hist_mean):
    return {
        'baseline value': baseline, 'accelerations': acc,
        'fetal_movement': 0.0, 'uterine_contractions': 0.005,
        'light_decelerations': 0.003, 'severe_decelerations': 0.0,
        'prolongued_decelerations': 0.0, 'abnormal_short_term_variability': stv,
        'mean_value_of_short_term_variability': 0.6,
        'percentage_of_time_with_abnormal_long_term_variability': ltv,
        'mean_value_of_long_term_variability': 10.0,
        'histogram_width': 68, 'histogram_min': 100, 'histogram_max': 168,
        'histogram_number_of_peaks': 4, 'histogram_number_of_zeroes': 0,
        'histogram_mode': 141, 'histogram_mean': hist_mean,
        'histogram_median': 140, 'histogram_variance': 12,
        'histogram_tendency': 1
    }

patients_db = {
    'FG-2026-0001': {
        'name': 'Priya Ramesh',
        'phone': '+91 9876543210',
        'age': '29',
        'gestational_age': '36 Weeks',
        'blood_group': 'A+',
        'referred_by': 'Dr. S. Kavitha',
        'address': 'Rasipuram, Tamil Nadu',
        'registered_on': '2026-05-20',
        'registered_by': 'Dr. Admin',
        'doctor_username': 'admin',
        'visits': [
            {
                'user': 'admin', 'patient_id': 'FG-2026-0001', 'patient_name': 'Priya Ramesh',
                'patient_phone': '+91 9876543210', 'status': 'Normal', 'confidence': 92.1,
                'precautions': ['Continue regular prenatal check-ups as scheduled.', 'Maintain a balanced diet rich in iron, folic acid, and calcium.'],
                'timestamp': '2026-05-20 09:30',
                'values': _vals(132, 0.006, 32, 4, 136),
                'history_context': ''
            },
            {
                'user': 'admin', 'patient_id': 'FG-2026-0001', 'patient_name': 'Priya Ramesh',
                'patient_phone': '+91 9876543210', 'status': 'Suspect', 'confidence': 81.4,
                'precautions': ['Schedule an immediate follow-up appointment with your doctor.', 'Increase monitoring frequency — daily fetal movement count.'],
                'timestamp': '2026-06-05 10:15',
                'values': _vals(145, 0.002, 58, 16, 128),
                'history_context': ''
            },
            {
                'user': 'admin', 'patient_id': 'FG-2026-0001', 'patient_name': 'Priya Ramesh',
                'patient_phone': '+91 9876543210', 'status': 'Normal', 'confidence': 94.6,
                'precautions': ['Continue regular prenatal check-ups as scheduled.', 'Stay hydrated — drink at least 8-10 glasses of water daily.'],
                'timestamp': '2026-06-13 11:28',
                'values': _vals(132, 0.006, 32, 4, 136),
                'history_context': ''
            }
        ]
    },
    'FG-2026-0002': {
        'name': 'Divya Krishnan',
        'phone': '+91 9123456789',
        'age': '27',
        'gestational_age': '32 Weeks',
        'blood_group': 'B+',
        'referred_by': 'Dr. M. Rajan',
        'address': 'Salem, Tamil Nadu',
        'registered_on': '2026-06-12',
        'registered_by': 'Dr. Admin',
        'doctor_username': 'admin',
        'visits': []
    }
}

FEATURE_LABELS = {
    'baseline value': 'Baseline Value (FHR)',
    'accelerations': 'Accelerations',
    'fetal_movement': 'Fetal Movement',
    'uterine_contractions': 'Uterine Contractions',
    'light_decelerations': 'Light Decelerations',
    'severe_decelerations': 'Severe Decelerations',
    'prolongued_decelerations': 'Prolonged Decelerations',
    'abnormal_short_term_variability': 'Abnormal Short-Term Variability',
    'mean_value_of_short_term_variability': 'Mean Short-Term Variability',
    'percentage_of_time_with_abnormal_long_term_variability': '% Abnormal Long-Term Variability',
    'mean_value_of_long_term_variability': 'Mean Long-Term Variability',
    'histogram_width': 'Histogram Width',
    'histogram_min': 'Histogram Min',
    'histogram_max': 'Histogram Max',
    'histogram_number_of_peaks': 'Histogram Peaks',
    'histogram_number_of_zeroes': 'Histogram Zeroes',
    'histogram_mode': 'Histogram Mode',
    'histogram_mean': 'Histogram Mean',
    'histogram_median': 'Histogram Median',
    'histogram_variance': 'Histogram Variance',
    'histogram_tendency': 'Histogram Tendency',
}

PDF_TO_FEATURE = {
    'Baseline Fetal Heart Rate (FHR)': 'baseline value',
    'Accelerations': 'accelerations',
    'Fetal Movement': 'fetal_movement',
    'Uterine Contractions': 'uterine_contractions',
    'Light Decelerations': 'light_decelerations',
    'Severe Decelerations': 'severe_decelerations',
    'Prolonged Decelerations': 'prolongued_decelerations',
    'Abnormal Short-Term Variability': 'abnormal_short_term_variability',
    'Mean Short-Term Variability': 'mean_value_of_short_term_variability',
    '% Abnormal Long-Term Variability': 'percentage_of_time_with_abnormal_long_term_variability',
    'Mean Long-Term Variability': 'mean_value_of_long_term_variability',
    'Histogram Width': 'histogram_width',
    'Histogram Minimum': 'histogram_min',
    'Histogram Maximum': 'histogram_max',
    'Histogram Number of Peaks': 'histogram_number_of_peaks',
    'Histogram Number of Zeroes': 'histogram_number_of_zeroes',
    'Histogram Mode': 'histogram_mode',
    'Histogram Mean': 'histogram_mean',
    'Histogram Median': 'histogram_median',
    'Histogram Variance': 'histogram_variance',
    'Histogram Tendency': 'histogram_tendency',
}

# Normal clinical ranges for visual health-check display
NORMAL_RANGES = {
    'baseline value':                 {'min': 110, 'max': 160, 'unit': 'bpm',  'icon': '💓', 'short': 'FHR'},
    'accelerations':                  {'min': 0.002, 'max': 0.020, 'unit': '', 'icon': '📈', 'short': 'Accelerations'},
    'fetal_movement':                 {'min': 0.0, 'max': 0.48, 'unit': '', 'icon': '🤰', 'short': 'Fetal Movement'},
    'uterine_contractions':           {'min': 0.0, 'max': 0.015, 'unit': '', 'icon': '〜', 'short': 'Contractions'},
    'light_decelerations':            {'min': 0.0, 'max': 0.008, 'unit': '', 'icon': '📉', 'short': 'Light Decel.'},
    'severe_decelerations':           {'min': 0.0, 'max': 0.001, 'unit': '', 'icon': '⚠️', 'short': 'Severe Decel.'},
    'prolongued_decelerations':       {'min': 0.0, 'max': 0.001, 'unit': '', 'icon': '⏬', 'short': 'Prolonged Decel.'},
    'abnormal_short_term_variability':{'min': 0, 'max': 50, 'unit': '%', 'icon': '🌊', 'short': 'Short-Term Var.'},
    'mean_value_of_short_term_variability': {'min': 0.5, 'max': 2.0, 'unit': '', 'icon': '📊', 'short': 'Mean STV'},
    'percentage_of_time_with_abnormal_long_term_variability': {'min': 0, 'max': 20, 'unit': '%', 'icon': '🕒', 'short': 'Long-Term Var. %'},
    'mean_value_of_long_term_variability': {'min': 5, 'max': 25, 'unit': '', 'icon': '📈', 'short': 'Mean LTV'},
    'histogram_mean':                 {'min': 120, 'max': 155, 'unit': 'bpm', 'icon': '📐', 'short': 'Histogram Mean'},
    'histogram_variance':             {'min': 0, 'max': 30, 'unit': '', 'icon': '📏', 'short': 'Histogram Variance'},
}

def analyze_parameters(values_dict):
    """Returns list of param analysis: name, value, status (normal/abnormal), pct for gauge"""
    results = []
    for key, rng in NORMAL_RANGES.items():
        if key not in values_dict:
            continue
        val = float(values_dict[key])
        is_normal = rng['min'] <= val <= rng['max']
        span = rng['max'] - rng['min'] if rng['max'] != rng['min'] else 1
        pct = max(0, min(100, ((val - rng['min']) / span) * 100))
        results.append({
            'key': key, 'label': FEATURE_LABELS.get(key, key), 'short': rng['short'],
            'icon': rng['icon'], 'value': round(val, 4), 'unit': rng['unit'],
            'min': rng['min'], 'max': rng['max'],
            'is_normal': is_normal, 'pct': round(pct, 1)
        })
    return results

def generate_patient_id():
    pid = f"FG-{datetime.now().year}-{patient_counter[0]:04d}"
    patient_counter[0] += 1
    return pid

def predict_health(values):
    arr = np.array([values])
    scaled = scaler.transform(arr)
    pred = model.predict(scaled)[0]
    proba = model.predict_proba(scaled)[0]
    confidence = round(max(proba) * 100, 1)
    return {1: 'Normal', 2: 'Suspect', 3: 'Pathological'}[pred], confidence

def get_precautions(status):
    return {
        'Normal': [
            'Continue regular prenatal check-ups as scheduled.',
            'Maintain a balanced diet rich in iron, folic acid, and calcium.',
            'Stay hydrated — drink at least 8-10 glasses of water daily.',
            'Engage in light exercise such as walking or prenatal yoga.',
            'Avoid stress and ensure adequate rest (7-8 hours of sleep).',
            'Take prescribed prenatal vitamins regularly.',
        ],
        'Suspect': [
            'Schedule an immediate follow-up appointment with your doctor.',
            'Increase monitoring frequency — daily fetal movement count.',
            'Avoid strenuous activity and prioritize bed rest.',
            'Monitor blood pressure and report any unusual symptoms.',
            'Ensure proper nutrition and hydration.',
            'Avoid smoking, alcohol, and unprescribed medications.',
        ],
        'Pathological': [
            'Seek immediate medical attention — contact your doctor NOW.',
            'Hospitalization may be required for continuous monitoring.',
            'Emergency intervention may be necessary — do not delay.',
            'Inform family members and keep emergency contacts ready.',
            'Follow all medical instructions strictly.',
            'Do not take any self-medication without doctor approval.',
        ]
    }.get(status, [])

def get_ai_context(patient_id):
    if not patient_id or patient_id not in patients_db:
        return ""
    p = patients_db[patient_id]
    visits = p.get('visits', [])
    if not visits:
        return ""
    lines = [f"Patient: {p['name']}, Age: {p.get('age','N/A')}, Gestational Age: {p.get('gestational_age','N/A')}"]
    lines.append(f"Total visits: {len(visits)}")
    for i, v in enumerate(visits[-5:], 1):
        lines.append(f"Visit {i} ({v['timestamp']}): {v['status']} ({v['confidence']}% confidence)")
    return "\n".join(lines)

# ── Routes ────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        u = request.form['username']
        p = request.form['password']
        if u in users and users[u]['password'] == p:
            session['user'] = u
            session['role'] = users[u]['role']
            session['name'] = users[u]['name']
            return redirect(url_for('doctor_dashboard') if users[u]['role'] == 'doctor' else url_for('patient_dashboard'))
        flash('Invalid credentials!')
    return render_template('login.html')

@app.route('/patient_login', methods=['POST'])
def patient_login():
    pid = request.form.get('patient_id', '').strip().upper()
    name = request.form.get('patient_name', '').strip().lower()
    if pid in patients_db and patients_db[pid]['name'].strip().lower() == name:
        session['user'] = pid
        session['role'] = 'patient'
        session['name'] = patients_db[pid]['name']
        session['patient_id'] = pid
        return redirect(url_for('patient_dashboard'))
    flash('Invalid Patient ID or Name. Please check with your doctor.')
    return redirect(url_for('login'))

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/register_doctor', methods=['GET', 'POST'])
def register_doctor():
    if request.method == 'POST':
        username = request.form['username'].strip()
        password = request.form['password']
        name = request.form['name'].strip()
        specialization = request.form.get('specialization', '')
        phone = request.form.get('phone', '')
        if not username or not password or not name:
            flash('Please fill all required fields.')
            return redirect(url_for('register_doctor'))
        if username in users:
            flash('Username already exists! Please choose another.')
            return redirect(url_for('register_doctor'))
        users[username] = {
            'password': password,
            'role': 'doctor',
            'name': name,
            'specialization': specialization,
            'phone': phone,
        }
        flash(f'✅ Doctor account created! Please login with username: {username}')
        return redirect(url_for('login'))
    return render_template('register_doctor.html')

@app.route('/register_patient', methods=['GET', 'POST'])
def register_patient():
    if session.get('role') != 'doctor':
        return redirect(url_for('login'))
    if request.method == 'POST':
        phone = request.form['phone']
        for pid, pd in patients_db.items():
            if pd.get('phone') == phone:
                flash(f'Patient already exists! ID: {pid}')
                return redirect(url_for('doctor_dashboard'))
        pid = generate_patient_id()
        patients_db[pid] = {
            'name': request.form['name'],
            'phone': phone,
            'age': request.form.get('age', ''),
            'gestational_age': request.form.get('gestational_age', ''),
            'blood_group': request.form.get('blood_group', 'N/A'),
            'referred_by': request.form.get('referred_by', ''),
            'address': request.form.get('address', ''),
            'registered_on': datetime.now().strftime('%Y-%m-%d'),
            'registered_by': session['name'],
            'doctor_username': session['user'],
            'visits': []
        }
        flash(f'✅ Patient registered! Patient ID: {pid}')
        return redirect(url_for('doctor_dashboard'))
    return render_template('register_patient.html')

@app.route('/visit_detail/<patient_id>/<int:visit_idx>')
def visit_detail(patient_id, visit_idx):
    if 'user' not in session:
        return redirect(url_for('login'))
    if patient_id not in patients_db:
        flash('Patient not found!')
        return redirect(url_for('login'))
    # Access control: doctors see their own patients (or admin sees all); patients see only themselves
    if session.get('role') == 'doctor':
        if session['user'] != 'admin' and patients_db[patient_id].get('doctor_username') != session['user']:
            flash('Access denied.')
            return redirect(url_for('doctor_dashboard'))
        back_url = url_for('patient_profile', patient_id=patient_id)
    else:
        if session.get('patient_id') != patient_id:
            flash('Access denied.')
            return redirect(url_for('patient_dashboard'))
        back_url = url_for('patient_dashboard')

    patient = patients_db[patient_id]
    visits = patient['visits']
    if visit_idx < 0 or visit_idx >= len(visits):
        flash('Visit not found!')
        return redirect(back_url)
    visit = visits[visit_idx]
    params = analyze_parameters(visit.get('values', {}))
    abnormal_count = sum(1 for p in params if not p['is_normal'])
    return render_template('visit_detail.html',
        patient=patient, patient_id=patient_id, visit=visit, visit_number=visit_idx+1,
        total_visits=len(visits), params=params, abnormal_count=abnormal_count, back_url=back_url)

@app.route('/doctor')
def doctor_dashboard():
    if session.get('role') != 'doctor':
        return redirect(url_for('login'))
    if session['user'] == 'admin':
        my_patients = patients_db  # admin sees all patients (hospital admin view)
    else:
        my_patients = {pid: pd for pid, pd in patients_db.items()
                        if pd.get('doctor_username') == session['user']}
    return render_template('doctor_dashboard.html', patients=my_patients)

@app.route('/patient_profile/<patient_id>')
def patient_profile(patient_id):
    if session.get('role') != 'doctor':
        return redirect(url_for('login'))
    if patient_id not in patients_db:
        flash('Patient not found!')
        return redirect(url_for('doctor_dashboard'))
    return render_template('patient_profile.html',
        patient=patients_db[patient_id], patient_id=patient_id, labels=FEATURE_LABELS)

@app.route('/patient')
def patient_dashboard():
    if 'user' not in session:
        return redirect(url_for('login'))
    if session.get('role') != 'patient':
        return redirect(url_for('doctor_dashboard'))
    pid = session.get('patient_id')
    if not pid or pid not in patients_db:
        flash('Patient record not found.')
        session.clear()
        return redirect(url_for('login'))
    return render_template('patient_dashboard.html', patient=patients_db[pid], patient_id=pid)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'user' not in session:
        return redirect(url_for('login'))
    if session.get('role') != 'doctor':
        flash('Only doctors can create new predictions. Please contact your doctor.')
        return redirect(url_for('patient_dashboard'))
    result = None
    selected_pid = request.args.get('pid', '')
    prefill_name, prefill_phone = '', ''
    if selected_pid and selected_pid in patients_db:
        prefill_name = patients_db[selected_pid]['name']
        prefill_phone = patients_db[selected_pid]['phone']

    if request.method == 'POST':
        try:
            values = [float(request.form.get(f, 0)) for f in feature_names]
            status, confidence = predict_health(values)
            precautions = get_precautions(status)
            selected_pid = request.form.get('patient_id', '')
            patient_name = request.form.get('patient_name', session['name'])
            patient_phone = request.form.get('patient_phone', '')
            if selected_pid and selected_pid in patients_db:
                patient_name = patients_db[selected_pid]['name']
                patient_phone = patients_db[selected_pid]['phone']
            visit = {
                'user': session['user'],
                'patient_id': selected_pid,
                'patient_name': patient_name,
                'patient_phone': patient_phone,
                'status': status,
                'confidence': confidence,
                'precautions': precautions,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M'),
                'values': dict(zip(feature_names, values)),
                'history_context': get_ai_context(selected_pid)
            }
            if selected_pid and selected_pid in patients_db:
                patients_db[selected_pid]['visits'].append(visit)
            result = visit
        except Exception as e:
            flash(f'Error: {str(e)}')

    return render_template('predict.html',
        features=feature_names, labels=FEATURE_LABELS,
        result=result, patient_list=patients_db,
        selected_pid=selected_pid, prefill_name=prefill_name, prefill_phone=prefill_phone)

@app.route('/upload_csv', methods=['POST'])
def upload_csv():
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400
    f = request.files['file']
    content = f.read().decode('utf-8')
    reader = csv.DictReader(io.StringIO(content))
    rows = list(reader)
    if not rows:
        return jsonify({'error': 'Empty file'}), 400
    row = rows[0]
    result = {}
    for feat in feature_names:
        for key in row:
            k1 = key.strip().lower().replace(' ','_').replace('-','_')
            k2 = feat.strip().lower().replace(' ','_').replace('-','_')
            if k1 == k2:
                result[feat] = row[key].strip()
                break
    return jsonify(result)

@app.route('/upload_pdf', methods=['POST'])
def upload_pdf():
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400
    f = request.files['file']
    import pdfplumber
    result = {}
    try:
        with pdfplumber.open(f) as pdf:
            full_text = ""
            for page in pdf.pages:
                for table in page.extract_tables():
                    for row in table:
                        if row and len(row) >= 2:
                            param = (row[0] or '').strip()
                            val = (row[1] or '').strip()
                            if param in PDF_TO_FEATURE:
                                num = re.search(r'[\d.]+', val)
                                if num:
                                    result[PDF_TO_FEATURE[param]] = num.group()
                full_text += page.extract_text() or ""
            name_m = re.search(r'Patient Name:\s+([A-Za-z ]+?)\s+Report', full_text)
            if name_m:
                result['patient_name'] = name_m.group(1).strip()
            phone_m = re.search(r'Contact:\s+(\+?[\d\s]+)', full_text)
            if phone_m:
                result['patient_phone'] = phone_m.group(1).strip()
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    return jsonify(result)

@app.route('/download_report', methods=['POST'])
def download_report():
    data = request.json
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    story = []
    ts = ParagraphStyle('T', parent=styles['Title'], fontSize=18, textColor=colors.HexColor('#00d4ff'), spaceAfter=10)
    ss = ParagraphStyle('S', parent=styles['Normal'], fontSize=11, textColor=colors.HexColor('#333'), spaceAfter=6)
    hs = ParagraphStyle('H', parent=styles['Heading2'], fontSize=13, textColor=colors.HexColor('#0a0a1a'), spaceAfter=8)
    story.append(Paragraph('FetalGuard Health Report', ts))
    story.append(Paragraph(f"Patient: {data.get('patient_name','N/A')}", ss))
    if data.get('patient_id'):
        story.append(Paragraph(f"Patient ID: {data.get('patient_id')}", ss))
    story.append(Paragraph(f"Date: {data.get('timestamp', '')}", ss))
    story.append(Spacer(1, 0.4*cm))
    sc = {'Normal':'#22c55e','Suspect':'#f59e0b','Pathological':'#ef4444'}.get(data.get('status',''),'#333')
    story.append(Paragraph(f"Result: {data.get('status','')}", ParagraphStyle('R', parent=styles['Normal'], fontSize=16, textColor=colors.HexColor(sc), spaceAfter=8)))
    story.append(Paragraph(f"Confidence: {data.get('confidence','')}%", ss))
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph('Recommendations', hs))
    for p in data.get('precautions', []):
        story.append(Paragraph(f"- {p}", ss))
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph('Parameters', hs))
    td = [['Parameter','Value']]
    for k, v in data.get('values', {}).items():
        td.append([FEATURE_LABELS.get(k, k), str(round(float(v), 4))])
    t = Table(td, colWidths=[10*cm, 5*cm])
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#00d4ff')),
        ('TEXTCOLOR',(0,0),(-1,0),colors.white),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#f8f9fa'),colors.white]),
        ('GRID',(0,0),(-1,-1),0.5,colors.HexColor('#ccc')),
        ('FONTSIZE',(0,0),(-1,-1),9),('PADDING',(0,0),(-1,-1),5),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.5*cm))
    story.append(Paragraph('Generated by FetalGuard | Muthayammal Engineering College', ParagraphStyle('f', parent=styles['Normal'], fontSize=8, textColor=colors.grey)))
    doc.build(story)
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name='fetal_report.pdf', mimetype='application/pdf')

@app.route('/gemini_chat', methods=['POST'])
def gemini_chat():
    data = request.json
    user_msg = data.get('message', '').lower()
    status = data.get('status', '')
    history_context = data.get('history_context', '')
    
    try:
        import google.generativeai as genai
        api_key = os.environ.get('GEMINI_API_KEY', '')
        if not api_key:
            raise Exception("No key")
        genai.configure(api_key=api_key)
        m = genai.GenerativeModel('gemini-1.5-flash')
        ctx = f"""You are a medical assistant for a fetal health monitoring system.
Current fetal status: {status}
Patient history: {history_context or 'No previous visits.'}
Answer concisely and caringly. Question: {user_msg}"""
        return jsonify({'reply': m.generate_content(ctx).text})
    except:
        # Smart keyword-based fallback
        reply = smart_reply(user_msg, status, history_context)
        return jsonify({'reply': reply})

def smart_reply(msg, status, history):
    msg = msg.lower()
    hist = f" Based on patient history: {history[:80]}..." if history else ""
    
    if any(w in msg for w in ['fever','temperature','hot']):
        return f"⚠️ Fever during pregnancy needs immediate attention!{hist} Mild fever (below 38°C) — take paracetamol (doctor-approved dose), stay hydrated. High fever (above 38°C) — visit your doctor immediately as it can affect fetal health."
    
    elif any(w in msg for w in ['headache','head pain','migraine']):
        return f"🤕 Headache in pregnancy can be due to dehydration, low blood pressure, or stress.{hist} Drink water, rest in a dark room. If severe or persistent, consult your doctor immediately — it could indicate preeclampsia."
    
    elif any(w in msg for w in ['fever','headache','both','heavy']):
        return f"🚨 Fever with headache together during pregnancy is serious!{hist} Please visit your doctor TODAY. It could indicate infection or preeclampsia. Do not self-medicate."
    
    elif any(w in msg for w in ['vomit','nausea','morning sickness']):
        return f"🤢 Nausea is common in pregnancy.{hist} Eat small frequent meals, avoid spicy food, stay hydrated. If vomiting is severe (can't keep fluids down), see your doctor."
    
    elif any(w in msg for w in ['pain','cramp','stomach','abdomen']):
        return f"⚠️ Abdominal pain during pregnancy needs attention.{hist} Mild cramps are normal. Sharp or persistent pain — visit doctor immediately."
    
    elif any(w in msg for w in ['kick','movement','baby moving','fetal movement']):
        return f"👶 Fetal movement monitoring is important!{hist} You should feel at least 10 kicks in 2 hours. If movement has reduced significantly, contact your doctor right away."
    
    elif any(w in msg for w in ['diet','food','eat','nutrition']):
        return f"🥗 Diet during pregnancy:{hist} Include iron-rich foods (spinach, lentils), calcium (milk, yogurt), folic acid (green vegetables). Avoid raw fish, unpasteurized dairy, excess caffeine."
    
    elif any(w in msg for w in ['sleep','rest','tired','fatigue']):
        return f"😴 Rest is crucial during pregnancy!{hist} Sleep 7-9 hours. Sleep on your left side after 20 weeks for better blood flow. Avoid heavy activity."
    
    elif any(w in msg for w in ['medicine','medication','tablet','drug']):
        return f"💊 Never take medication without doctor approval during pregnancy!{hist} Only paracetamol is generally safe for pain/fever. Avoid ibuprofen, aspirin unless prescribed."
    
    elif any(w in msg for w in ['normal','result','status','prediction']):
        replies = {
            'Normal': f"✅ Great news! Fetal health is Normal.{hist} Continue regular check-ups and healthy lifestyle.",
            'Suspect': f"⚠️ Status is Suspect.{hist} Please schedule a follow-up with your doctor soon.",
            'Pathological': f"🚨 Status is Pathological.{hist} Seek immediate medical attention."
        }
        return replies.get(status, "Please consult your doctor for detailed information.")
    
    else:
        return f"Based on current fetal status ({status}){hist} — for your query about '{msg[:30]}', I recommend consulting your doctor for personalized advice. Generally, maintain regular check-ups, stay hydrated, and eat well during pregnancy."
if __name__ == '__main__':
    app.run(debug=True, port=5000)
