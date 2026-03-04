"""
🩸 BLOODCONNECT v3.0
SQLite + ML joblib + Auth Admin/Agent + Suppression donneurs

RUN:
pip install streamlit pandas numpy plotly scikit-learn imbalanced-learn joblib
streamlit run bloodconnect_app.py

COMPTE ADMINISTRATEUR :
  admin  / admin123   → Accès total (toutes les pages + suppression)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix, roc_curve
import sqlite3, os, re, joblib, hashlib
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False

DB_PATH    = "bloodconnect.db"
MODEL_PATH = "bloodconnect_model.joblib"

st.set_page_config(page_title="BloodConnect", page_icon="🩸", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {
  --primary:#C62828; --secondary:#EF5350; --success:#10b981; --warning:#f59e0b;
  --muted:#6b7280; --shadow:0 4px 6px -1px rgba(0,0,0,0.10),0 2px 4px -1px rgba(0,0,0,0.06);
  --shadow-lg:0 10px 15px -3px rgba(0,0,0,0.10),0 4px 6px -2px rgba(0,0,0,0.05);
  --radius:12px; --transition:all 0.3s cubic-bezier(0.4,0,0.2,1);
}
* { font-family:'Inter',-apple-system,sans-serif; }
@keyframes fadeIn { from{opacity:0;transform:translateY(10px)} to{opacity:1;transform:translateY(0)} }
.main { background:linear-gradient(135deg,#f5f7fa 0%,#e8ecf1 100%); animation:fadeIn 0.5s ease-out; }
.header { background:linear-gradient(135deg,var(--primary) 0%,var(--secondary) 100%); padding:2rem; border-radius:var(--radius); box-shadow:var(--shadow-lg); margin-bottom:2rem; text-align:center; }
.header h1 { color:white;margin:0;font-size:2.5rem;font-weight:800;text-shadow:2px 2px 4px rgba(0,0,0,0.2);letter-spacing:2px; }
.header p  { color:rgba(255,255,255,0.95);margin:0.5rem 0 0;font-size:1rem;font-weight:500; }
[data-testid="stMetric"] { background:white;border-radius:var(--radius);border:1px solid rgba(0,0,0,0.06);box-shadow:var(--shadow);padding:1.5rem;transition:var(--transition); }
[data-testid="stMetric"]:hover { transform:translateY(-4px);box-shadow:var(--shadow-lg);border-color:var(--primary); }
[data-testid="stMetricValue"] { font-size:2.2rem!important;font-weight:800!important;color:var(--primary)!important; }
[data-testid="stMetricLabel"] { font-size:0.85rem!important;font-weight:600!important;color:var(--muted)!important;text-transform:uppercase;letter-spacing:0.5px; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#FAF6F0 0%,#F3EDE4 100%);box-shadow:var(--shadow-lg); }
[data-testid="stSidebar"] .stMarkdown,[data-testid="stSidebar"] label { color:#2D2B28!important; }
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 { color:#1A1816!important;font-weight:700!important; }
.stTabs [data-baseweb="tab-list"] { gap:0.5rem;padding:0.5rem;border-radius:var(--radius);background:white;box-shadow:var(--shadow); }
.stTabs [data-baseweb="tab"] { height:50px;padding:0 1.5rem;border-radius:8px;font-weight:600;font-size:0.95rem;transition:var(--transition); }
.stTabs [data-baseweb="tab"]:hover { background:rgba(198,40,40,0.1); }
.stTabs [aria-selected="true"] { background:linear-gradient(135deg,var(--primary),var(--secondary))!important;color:white!important;box-shadow:var(--shadow); }
.stButton>button { background:linear-gradient(135deg,var(--primary) 0%,var(--secondary) 100%);color:white;border:none;padding:0.75rem 2rem;border-radius:8px;font-weight:600;font-size:0.95rem;transition:var(--transition);box-shadow:var(--shadow); }
.stButton>button:hover { transform:translateY(-2px);box-shadow:var(--shadow-lg); }
.card-fidele   { background:linear-gradient(135deg,#dcfce7,#bbf7d0);border:2px solid #16a34a;border-radius:var(--radius);padding:20px;text-align:center;animation:fadeIn 0.4s ease-out; }
.card-occasion { background:linear-gradient(135deg,#fef9c3,#fde68a);border:2px solid #d97706;border-radius:var(--radius);padding:20px;text-align:center;animation:fadeIn 0.4s ease-out; }
.card-match      { background:white;border-radius:var(--radius);border:1px solid rgba(0,0,0,0.06);box-shadow:var(--shadow);padding:14px 18px;margin-bottom:10px;transition:var(--transition); }
.card-match:hover { transform:translateY(-2px);box-shadow:var(--shadow-lg);border-color:var(--primary); }
.card-match-best { background:linear-gradient(135deg,#fff5f5,#fee2e2);border:2px solid var(--primary);border-radius:var(--radius);box-shadow:var(--shadow);padding:14px 18px;margin-bottom:10px; }
.badge-admin  { background:linear-gradient(135deg,#C62828,#EF5350);color:white;padding:4px 12px;border-radius:20px;font-size:0.78rem;font-weight:700; }
.badge-agent  { background:linear-gradient(135deg,#3b82f6,#6366f1);color:white;padding:4px 12px;border-radius:20px;font-size:0.78rem;font-weight:700; }
.badge-dispo  { background:#dcfce7;color:#166534;padding:3px 10px;border-radius:20px;font-size:0.78rem;font-weight:700; }
.badge-indispo{ background:#fee2e2;color:#991b1b;padding:3px 10px;border-radius:20px;font-size:0.78rem;font-weight:700; }
.danger-zone  { background:#fff5f5;border:2px solid #fca5a5;border-radius:var(--radius);padding:16px;margin-top:12px; }
hr { border-color:#fecaca;opacity:0.4; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# AUTH
# =============================================================================
USERS = {
    "admin" : {"password": hashlib.sha256("admin123".encode()).hexdigest(), "role": "Admin"},
}

def verifier_login(username, password):
    user = USERS.get(username.strip())
    if user and user["password"] == hashlib.sha256(password.encode()).hexdigest():
        return user["role"]
    return None

def is_admin():  return st.session_state.get("role") == "Admin"
def is_logged(): return st.session_state.get("logged_in", False)


# =============================================================================
# SQLITE
# =============================================================================
def init_db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS donneurs (
        id INTEGER PRIMARY KEY AUTOINCREMENT, donor_id TEXT UNIQUE,
        name TEXT, contact_number TEXT, blood_group TEXT NOT NULL, city TEXT NOT NULL,
        availability TEXT DEFAULT 'Yes', disponible INTEGER DEFAULT 1,
        number_of_donation INTEGER DEFAULT 0, pints_donated REAL DEFAULT 0,
        months_since_first_donation INTEGER DEFAULT 1, anciennete_ans INTEGER DEFAULT 0,
        source TEXT DEFAULT 'manuel', created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )""")
    con.commit(); con.close()

def get_con(): return sqlite3.connect(DB_PATH)

def valider_telephone(tel):
    return bool(re.match(r'^\+?[0-9]{8,15}$', re.sub(r'[\s\-\(\)]','',tel)))

def donneur_existe(tel, groupe):
    con = get_con(); cur = con.cursor()
    cur.execute("SELECT id FROM donneurs WHERE contact_number=? AND blood_group=?", (tel, groupe))
    row = cur.fetchone(); con.close(); return row is not None

def inserer_donneur(row):
    con = get_con(); cur = con.cursor()
    try:
        cur.execute("""INSERT OR IGNORE INTO donneurs
            (donor_id,name,contact_number,blood_group,city,availability,disponible,
             number_of_donation,pints_donated,months_since_first_donation,anciennete_ans,source,created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
            row.get('donor_id',''), row.get('name',''), row.get('contact_number',''),
            row['blood_group'], row['city'], row.get('availability','Yes'),
            int(row.get('disponible',1)), int(row.get('number_of_donation',0)),
            float(row.get('pints_donated',0)), int(row.get('months_since_first_donation',1)),
            int(row.get('anciennete_ans',0)), row.get('source','csv'),
            str(row.get('created_at', datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        ))
        inserted = cur.rowcount; con.commit()
    except: inserted = 0
    finally: con.close()
    return inserted

def lire_donneurs(disponibles_seulement=False):
    con = get_con()
    q = "SELECT * FROM donneurs" + (" WHERE disponible=1" if disponibles_seulement else "")
    df = pd.read_sql_query(q, con); con.close(); return df

def basculer_disponible(donor_id, nouvel_etat):
    con = get_con()
    con.execute("UPDATE donneurs SET disponible=?, availability=? WHERE donor_id=?",
                (nouvel_etat, "Yes" if nouvel_etat==1 else "No", donor_id))
    con.commit(); con.close()

def supprimer_donneur(donor_id):
    con = get_con()
    con.execute("DELETE FROM donneurs WHERE donor_id=?", (donor_id,))
    con.commit(); con.close()

def compter_donneurs():
    con = get_con(); cur = con.cursor()
    cur.execute("SELECT COUNT(*) FROM donneurs"); n = cur.fetchone()[0]; con.close(); return n

def importer_csv_vers_db(fichier):
    df_csv = pd.read_csv(fichier)
    df_csv = df_csv.drop(columns=['email','password'], errors='ignore')
    df_csv['disponible']     = (df_csv['availability'] == 'Yes').astype(int)
    df_csv['created_at']     = pd.to_datetime(df_csv['created_at'], errors='coerce')
    df_csv['anciennete_ans'] = 2025 - df_csv['created_at'].dt.year.fillna(2020)
    df_csv['source']         = 'csv'
    inseres = doublons = 0
    for _, row in df_csv.iterrows():
        tel = str(row.get('contact_number','')); groupe = str(row.get('blood_group',''))
        if tel and groupe and donneur_existe(tel, groupe): doublons += 1
        else: inseres += inserer_donneur(row.to_dict())
    return inseres, doublons


# =============================================================================
# ML
# =============================================================================
def preparer_features(df):
    df = df.copy()
    df['frequence_don']  = df.apply(lambda r: round(r['number_of_donation']/r['months_since_first_donation'],3) if r['months_since_first_donation']>0 else 0, axis=1)
    df['pintes_par_don'] = df.apply(lambda r: round(r['pints_donated']/r['number_of_donation'],2) if r['number_of_donation']>0 else 0, axis=1)
    sq = df['frequence_don'].quantile(0.60); sd = df['number_of_donation'].quantile(0.60)
    df['donneur_fidele'] = ((df['frequence_don']>=sq)&(df['number_of_donation']>=sd)).astype(int)
    df['score_fidelite'] = (df['number_of_donation']/df['number_of_donation'].max()*100).round(1)
    return df

def entrainer_et_sauvegarder(df):
    df = preparer_features(df)
    le_bg = LabelEncoder(); le_city = LabelEncoder()
    _d = df.copy()
    _d['blood_group_encoded'] = le_bg.fit_transform(_d['blood_group'])
    _d['city_encoded']        = le_city.fit_transform(_d['city'])
    FEATURES = ['months_since_first_donation','pintes_par_don','anciennete_ans','blood_group_encoded','city_encoded']
    X = _d[FEATURES]; y = _d['donneur_fidele']
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    avant_smote = {0:int((ytr==0).sum()),1:int((ytr==1).sum())}
    if SMOTE_AVAILABLE:
        sm = SMOTE(random_state=42, k_neighbors=5)
        Xtr,ytr = sm.fit_resample(Xtr,ytr)
        apres_smote = {0:int((pd.Series(ytr)==0).sum()),1:int((pd.Series(ytr)==1).sum())}
    else:
        apres_smote = avant_smote.copy()
    m = RandomForestClassifier(n_estimators=200,max_depth=10,random_state=42,n_jobs=-1)
    m.fit(Xtr,ytr); yp=m.predict(Xte); ypr=m.predict_proba(Xte)[:,1]
    artefacts = {'modele':m,'le_bg':le_bg,'le_city':le_city,'features':FEATURES,
        'auc':round(roc_auc_score(yte,ypr),4),'f1':round(f1_score(yte,yp),4),
        'X_test':Xte,'y_test':yte,'y_pred':yp,'y_proba':ypr,
        'avant_smote':avant_smote,'apres_smote':apres_smote,
        'trained_at':datetime.now().strftime("%d/%m/%Y %H:%M"),'n_train':len(Xtr)}
    joblib.dump(artefacts, MODEL_PATH); return artefacts

def charger_modele(): return joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

def theme(fig, h=400):
    fig.update_layout(height=h,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter",color="#1f2937"),margin=dict(l=20,r=20,t=50,b=20),
        xaxis=dict(gridcolor="#f1f5f9",linecolor="#e2e8f0"),yaxis=dict(gridcolor="#f1f5f9",linecolor="#e2e8f0"))
    return fig


# =============================================================================
# CONSTANTES
# =============================================================================
COMPATIBILITE = {
    'O-':['O-','O+','A-','A+','B-','B+','AB-','AB+'],'O+':['O+','A+','B+','AB+'],
    'A-':['A-','A+','AB-','AB+'],'A+':['A+','AB+'],'B-':['B-','B+','AB-','AB+'],
    'B+':['B+','AB+'],'AB-':['AB-','AB+'],'AB+':['AB+'],
}
def est_compatible(d, p): return p in COMPATIBILITE.get(d, [])
GROUPES    = ['O+','O-','A+','A-','B+','B-','AB+','AB-']
VILLES_DEF = ['Sydney','Melbourne','Perth','Brisbane','Canberra','Darwin','Adelaide','Hobart']


# =============================================================================
# INITIALISATION
# =============================================================================
init_db()

for k,v in [("logged_in",False),("username",None),("role",None),("page","Dashboard"),
            ("csv_importe",False),("csv_nom",None),("ml_artefacts",None),("confirm_delete",None)]:
    if k not in st.session_state: st.session_state[k] = v

if st.session_state.ml_artefacts is None:
    st.session_state.ml_artefacts = charger_modele()


# =============================================================================
# PAGE LOGIN
# =============================================================================
if not is_logged():
    st.markdown("""
    <div style='display:flex;justify-content:center;align-items:center;min-height:15vh'>
        <div style='text-align:center'>
            <div style='font-size:4rem'>🩸</div>
            <h1 style='color:#C62828;font-weight:800;letter-spacing:3px;margin:0'>BLOODCONNECT</h1>
            <p style='color:#6b7280;margin-top:4px'>Plateforme de Gestion des Donneurs de Sang</p>
        </div>
    </div>""", unsafe_allow_html=True)

    _, col, _ = st.columns([1,1.2,1])
    with col:
        st.markdown("""
        <div style='background:white;border-radius:20px;padding:36px;
             box-shadow:0 10px 40px rgba(198,40,40,0.15)'>
            <h3 style='color:#C62828;text-align:center;font-weight:800;margin-bottom:4px'>🔐 Connexion</h3>
            <p style='color:#6b7280;text-align:center;font-size:0.85rem;margin-bottom:20px'>
                Accès réservé au personnel autorisé</p>
        </div>""", unsafe_allow_html=True)

        username = st.text_input("👤 Identifiant", placeholder="admin")
        password = st.text_input("🔑 Mot de passe", type="password", placeholder="••••••••")
        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("🔓 Se connecter", width='stretch'):
            role = verifier_login(username, password)
            if role:
                st.session_state.logged_in = True
                st.session_state.username  = username.strip()
                st.session_state.role      = role
                st.rerun()
            else:
                st.error("❌ Identifiant ou mot de passe incorrect")

    st.stop()


# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    role_badge = "<span class='badge-admin'>👑 Admin</span>" if is_admin() \
            else "<span class='badge-agent'>👤 Agent</span>"
    st.markdown(f"""
    <div style='text-align:center;padding:16px 0 8px'>
        <div style='font-size:2.5rem'>🩸</div>
        <div style='font-size:1.4rem;font-weight:800;color:#C62828;letter-spacing:2px'>BLOODCONNECT</div>
        <div style='margin-top:6px'>{role_badge}</div>
        <div style='font-size:0.8rem;color:#6b7280;margin-top:4px'>
            Connecté : <b>{st.session_state.username}</b></div>
    </div>""", unsafe_allow_html=True)
    st.markdown("---")

    n_db = compter_donneurs()
    if not st.session_state.csv_importe and n_db == 0:
        fichier = st.file_uploader("📂 Importer blood_donor_dataset.csv", type=["csv"])
        if fichier is not None:
            with st.spinner("⏳ Import en cours..."):
                ins, dup = importer_csv_vers_db(fichier)
            st.session_state.csv_importe = True
            st.session_state.csv_nom     = fichier.name
            st.success(f"✅ {ins:,} donneurs · {dup} doublons ignorés")
            st.rerun()
    else:
        statut = f"📄 {st.session_state.csv_nom}" if st.session_state.csv_nom else "📄 Base SQLite"
        st.markdown(f"""
        <div style='background:#dcfce7;border:1px solid #16a34a;border-radius:10px;
             padding:10px 14px;font-size:0.82rem;color:#166534'>
            ✅ <b>Base chargée</b><br>{statut}<br>👥 <b>{n_db:,}</b> donneurs
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    PAGES = [("🏠","Dashboard"),("🔍","Recherche Donneurs"),("➕","Ajouter un Donneur"),
             ("🤖","Prédiction ML"),("⚡","Matching Patient"),("📊","Performance ML")]
    if is_admin():
        PAGES.append(("⚙️","Administration"))

    st.markdown("<div style='font-size:0.75rem;font-weight:700;color:#9ca3af;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>Navigation</div>", unsafe_allow_html=True)
    for icon, label in PAGES:
        if st.sidebar.button(f"{icon}  {label}", key=f"nav_{label}", width='stretch'):
            st.session_state.page = label; st.rerun()

    page = st.session_state.page
    st.markdown("---")

    df_s = lire_donneurs()
    if len(df_s) > 0:
        st.markdown("<div style='font-size:0.75rem;font-weight:700;color:#9ca3af;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>Résumé</div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style='background:white;border-radius:10px;padding:12px;font-size:0.82rem'>
            👥 <b>{len(df_s):,}</b> donneurs<br>✅ <b>{df_s['disponible'].sum():,}</b> disponibles<br>
            🩸 <b>{df_s['blood_group'].nunique()}</b> groupes<br>🏙️ <b>{df_s['city'].nunique()}</b> villes
        </div>""", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<div style='font-size:0.75rem;font-weight:700;color:#9ca3af;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>Exporter</div>", unsafe_allow_html=True)
        st.download_button("⬇️ Exporter tout", df_s.to_csv(index=False).encode('utf-8'),
            "bloodconnect_complet.csv","text/csv",width='stretch')
        st.download_button("✅ Exporter disponibles",
            df_s[df_s['disponible']==1].to_csv(index=False).encode('utf-8'),
            "bloodconnect_disponibles.csv","text/csv",width='stretch')

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🚪 Déconnexion", width='stretch'):
        for k in ["logged_in","username","role","csv_importe","csv_nom","ml_artefacts","confirm_delete"]:
            st.session_state[k] = False if k in ["logged_in","csv_importe"] else None
        st.session_state.page = "Dashboard"; st.rerun()

    st.markdown("""<div style='font-size:11px;color:#9ca3af;text-align:center;margin-top:8px'>
        BloodConnect <br>Master SSD — 2025</div>""", unsafe_allow_html=True)


# =============================================================================
# DONNÉES + ML
# =============================================================================
df = lire_donneurs()
if len(df) == 0:
    st.markdown("""<div class='header'><h1>🩸 BLOODCONNECT</h1>
    <p>Plateforme Intelligente de Gestion des Donneurs de Sang</p></div>""", unsafe_allow_html=True)
    st.info("👈 **Uploadez** `blood_donor_dataset.csv` dans la barre latérale pour commencer.")
    st.stop()

df  = preparer_features(df)
art = st.session_state.ml_artefacts

def get_ml():
    return (art['modele'],art['le_bg'],art['le_city'],art['features'],
            art['auc'],art['f1'],art['X_test'],art['y_test'],art['y_pred'],art['y_proba'],
            art['avant_smote'],art['apres_smote'])

if art is not None:
    modele,le_bg,le_city,FEATURES,auc,f1,X_test,y_test,y_pred,y_proba,avant_smote,apres_smote = get_ml()


# =============================================================================
# PAGE 1 — DASHBOARD
# =============================================================================
if page == "Dashboard":
    st.markdown("""<div class='header'><h1>🩸 BLOODCONNECT</h1>
    <p>Tableau de Bord — Analyse des Donneurs</p></div>""", unsafe_allow_html=True)

    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: st.metric("👥 Total Donneurs", f"{len(df):,}")
    with c2: st.metric("✅ Disponibles",     f"{df['disponible'].sum():,}")
    with c3: st.metric("🩸 Groupes",         df['blood_group'].nunique())
    with c4: st.metric("🏙️ Villes",          df['city'].nunique())
    with c5: st.metric("⭐ Taux Fidèles",    f"{df['donneur_fidele'].mean()*100:.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["📊 Statistiques Générales","📈 Analyses Avancées"])

    with tab1:
        c1,c2 = st.columns(2)
        with c1:
            g=df['blood_group'].value_counts().reset_index(); g.columns=['Groupe','Nombre']
            fig=px.bar(g,x='Groupe',y='Nombre',color='Nombre',color_continuous_scale='Reds',
                       title="🩸 Répartition des Groupes Sanguins",text='Nombre')
            fig.update_traces(marker_line_color='white',marker_line_width=1.5,textposition='outside')
            fig.update_coloraxes(showscale=False); st.plotly_chart(theme(fig), width='stretch')
        with c2:
            d=df.groupby('city')['disponible'].mean().reset_index()
            d.columns=['Ville','Taux']; d['Taux']=(d['Taux']*100).round(1); d=d.sort_values('Taux')
            fig=px.bar(d,x='Taux',y='Ville',orientation='h',color='Taux',color_continuous_scale='RdYlGn',
                       title="📍 Disponibilité par Ville (%)",text='Taux')
            fig.update_traces(texttemplate='%{text:.1f}%',textposition='outside')
            fig.add_vline(x=50,line_dash="dash",line_color="#C62828",opacity=0.5)
            fig.update_coloraxes(showscale=False); st.plotly_chart(theme(fig), width='stretch')

        c1,c2 = st.columns(2)
        with c1:
            fig=px.histogram(df,x='number_of_donation',nbins=25,color_discrete_sequence=['#EF5350'],
                             title="📈 Distribution du Nombre de Dons")
            fig.add_vline(x=df['number_of_donation'].mean(),line_dash="dash",line_color="#C62828",
                          annotation_text=f"Moy. {df['number_of_donation'].mean():.1f}")
            st.plotly_chart(theme(fig), width='stretch')
        with c2:
            df_dates = df.copy()
            df_dates['created_at'] = pd.to_datetime(df_dates['created_at'], errors='coerce')
            df_dates = df_dates.dropna(subset=['created_at'])
            df_dates['annee'] = df_dates['created_at'].dt.year
            df_dates = df_dates[df_dates['annee'] < 2026]
            if len(df_dates) > 0 and df_dates['annee'].nunique() > 1:
                a = df_dates['annee'].value_counts().sort_index().reset_index()
                a.columns=['Année','Inscriptions']
                fig=px.area(a,x='Année',y='Inscriptions',color_discrete_sequence=['#C62828'],
                            title="📅 Évolution des Inscriptions par Année")
                fig.update_traces(fill='tozeroy',fillcolor='rgba(198,40,40,0.1)')
                st.plotly_chart(theme(fig), width='stretch')
            else:
                a = df.groupby('anciennete_ans').size().reset_index(name='Donneurs')
                a['Année approx.'] = 2025 - a['anciennete_ans']
                fig=px.bar(a,x='Année approx.',y='Donneurs',color_discrete_sequence=['#EF5350'],
                           title="📅 Répartition par Ancienneté (estimée)")
                st.plotly_chart(theme(fig), width='stretch')

    with tab2:
        c1,c2 = st.columns(2)
        with c1:
            p=df.groupby('blood_group')['pints_donated'].mean().reset_index()
            p.columns=['Groupe','Pintes']; p=p.sort_values('Pintes')
            fig=px.bar(p,x='Pintes',y='Groupe',orientation='h',color='Pintes',
                       color_continuous_scale='Reds',title="🩸 Pintes Moyennes / Groupe",text='Pintes')
            fig.update_traces(texttemplate='%{text:.1f}',textposition='outside')
            fig.update_coloraxes(showscale=False); st.plotly_chart(theme(fig), width='stretch')
        with c2:
            s=df['donneur_fidele'].value_counts().reset_index(); s.columns=['Type','Nombre']
            s['Type']=s['Type'].map({1:'⭐ Fidèle',0:'🟡 Occasionnel'})
            fig=px.pie(s,names='Type',values='Nombre',color_discrete_sequence=['#C62828','#FCA5A5'],
                       title="👥 Fidèles vs Occasionnels",hole=0.5)
            fig.update_traces(textinfo='percent+label',pull=[0.05,0])
            st.plotly_chart(theme(fig), width='stretch')


# =============================================================================
# PAGE 2 — RECHERCHE
# =============================================================================
elif page == "Recherche Donneurs":
    st.markdown("""<div class='header'><h1>🔍 Recherche des Donneurs</h1>
    <p>Filtrez et explorez la base de données</p></div>""", unsafe_allow_html=True)

    df_all = lire_donneurs()
    with st.expander("🔽 Filtres", expanded=True):
        c1,c2,c3 = st.columns(3)
        with c1: fg=st.multiselect("🩸 Groupe",sorted(df_all['blood_group'].unique()),default=sorted(df_all['blood_group'].unique()))
        with c2: fv=st.multiselect("📍 Ville",sorted(df_all['city'].unique()),default=sorted(df_all['city'].unique()))
        with c3: fd=st.radio("✅ Disponibilité",["Tous","Disponibles","Non disponibles"],horizontal=True)

    dff = df_all[df_all['blood_group'].isin(fg) & df_all['city'].isin(fv)]
    if fd == "Disponibles":       dff = dff[dff['disponible']==1]
    elif fd == "Non disponibles": dff = dff[dff['disponible']==0]

    st.markdown("---")
    c1,c2,c3,c4 = st.columns(4)
    with c1: st.metric("Résultats",   f"{len(dff):,}")
    with c2: st.metric("Disponibles", f"{dff['disponible'].sum():,}")
    with c3: st.metric("CSV",         f"{(dff['source']=='csv').sum():,}")
    with c4: st.metric("Manuel",      f"{(dff['source']=='manuel').sum():,}")

    st.markdown("<br>", unsafe_allow_html=True)
    cols_aff = [c for c in ['donor_id','name','contact_number','blood_group','city',
                              'availability','number_of_donation','pints_donated','anciennete_ans','source'] if c in dff.columns]
    st.dataframe(dff[cols_aff].rename(columns={
        'donor_id':'ID','name':'Nom','contact_number':'Téléphone','blood_group':'Groupe',
        'city':'Ville','availability':'Dispo','number_of_donation':'Dons',
        'pints_donated':'Pintes','anciennete_ans':'Ancienneté','source':'Source'
    }), width='stretch', height=420)
    st.download_button("⬇️ Télécharger (CSV)",dff[cols_aff].to_csv(index=False).encode('utf-8'),"donneurs_filtres.csv","text/csv")


# =============================================================================
# PAGE 3 — AJOUTER / GÉRER
# =============================================================================
elif page == "Ajouter un Donneur":
    st.markdown("""<div class='header'><h1>➕ Gérer les Donneurs</h1>
    <p>Ajouter · Modifier la disponibilité</p></div>""", unsafe_allow_html=True)

    tab_ajout, tab_gerer = st.tabs(["➕ Ajouter un donneur","⚙️ Gérer la disponibilité"])

    with tab_ajout:
        villes_choix = sorted(df['city'].unique().tolist()) + ["🌍 Autre ville..."]
        with st.form("form_ajout", clear_on_submit=True):
            c1,c2 = st.columns(2)
            with c1:
                nom          = st.text_input("👤 Nom complet *")
                telephone    = st.text_input("📞 Téléphone * (ex: +22236001234)")
                groupe       = st.selectbox("🩸 Groupe Sanguin *", GROUPES)
                ville_select = st.selectbox("📍 Ville *", villes_choix)
                ville_autre  = st.text_input("✏️ Saisir la nouvelle ville") if ville_select == "🌍 Autre ville..." else ""
            with c2:
                dispo       = st.radio("✅ Disponible ?",["Oui","Non"],horizontal=True)
                premier_don = st.checkbox("🩸 Premier don (jamais donné avant)")
                nb_dons     = st.number_input("💉 Nombre de dons",min_value=0,value=0 if premier_don else 1)
                pintes      = st.number_input("🩸 Pintes données",min_value=0.0,value=0.0 if premier_don else 2.0,step=0.5)
                mois        = 1 if premier_don else st.number_input("📅 Mois depuis premier don",min_value=1,value=12)
            st.markdown("<br>", unsafe_allow_html=True)
            submit = st.form_submit_button("➕ Enregistrer dans la base", width='stretch')

        if submit:
            ville_finale = ville_autre.strip() if ville_select == "🌍 Autre ville..." else ville_select
            erreurs = []
            if not nom.strip():  erreurs.append("Nom obligatoire")
            if not telephone.strip(): erreurs.append("Téléphone obligatoire")
            elif not valider_telephone(telephone): erreurs.append("Format téléphone invalide (8-15 chiffres)")
            if ville_select == "🌍 Autre ville..." and not ville_finale: erreurs.append("Saisir le nom de la ville")
            if erreurs:
                for e in erreurs: st.error(f"❌ {e}")
            elif donneur_existe(telephone.strip(), groupe):
                st.warning(f"⚠️ Ce téléphone + groupe **{groupe}** existe déjà.")
            else:
                nid = f"MAN{datetime.now().strftime('%Y%m%d%H%M%S')}"
                mois_val = 1 if premier_don else int(mois)
                inserer_donneur({'donor_id':nid,'name':nom.strip(),'contact_number':telephone.strip(),
                    'blood_group':groupe,'city':ville_finale,'availability':"Yes" if dispo=="Oui" else "No",
                    'disponible':1 if dispo=="Oui" else 0,'number_of_donation':int(nb_dons),
                    'pints_donated':float(pintes),'months_since_first_donation':mois_val,
                    'anciennete_ans':max(0,round(mois_val/12)),'source':'manuel'})
                st.success(f"✅ **{nom}** ajouté ! ID : `{nid}`")
                c1,c2,c3,c4 = st.columns(4)
                with c1: st.metric("Groupe",groupe)
                with c2: st.metric("Ville",ville_finale)
                with c3: st.metric("Dons",nb_dons)
                with c4: st.metric("Statut",dispo)
                st.rerun()

    with tab_gerer:
        st.markdown("### ⚙️ Modifier la Disponibilité")
        df_tous = lire_donneurs()
        with st.expander("🔽 Filtres", expanded=True):
            c1,c2 = st.columns(2)
            with c1: fg2 = st.selectbox("🩸 Groupe",["Tous"]+sorted(df_tous['blood_group'].unique().tolist()))
            with c2: fd2 = st.radio("✅ Disponibilité",["Tous","Disponibles","Non disponibles"],horizontal=True)
        df_g = df_tous.copy()
        if fg2 != "Tous":           df_g = df_g[df_g['blood_group']==fg2]
        if fd2 == "Disponibles":    df_g = df_g[df_g['disponible']==1]
        elif fd2 == "Non disponibles": df_g = df_g[df_g['disponible']==0]

        st.markdown(f"**{len(df_g)} donneurs**")
        st.markdown("<br>", unsafe_allow_html=True)
        for _, row in df_g.head(30).iterrows():
            est_dispo = row['disponible'] == 1
            badge     = "<span class='badge-dispo'>✅ Disponible</span>" if est_dispo else "<span class='badge-indispo'>❌ Non disponible</span>"
            col_info, col_btn = st.columns([4,1])
            with col_info:
                st.markdown(f"""
                <div style='background:white;border-radius:10px;padding:12px 16px;
                     box-shadow:0 1px 4px rgba(0,0,0,0.08);margin-bottom:8px'>
                    {badge} &nbsp;<b style='color:#C62828'>{row.get('blood_group','—')}</b> &nbsp;|&nbsp;
                    {row.get('name','—')} &nbsp;|&nbsp; 📞 {row.get('contact_number','—')} &nbsp;|&nbsp;
                    📍 {row.get('city','—')} &nbsp;|&nbsp; 💉 {int(row.get('number_of_donation',0))} dons
                    <span style='font-size:0.75rem;color:#9ca3af;margin-left:8px'>({row.get('source','—')})</span>
                </div>""", unsafe_allow_html=True)
            with col_btn:
                btn_lbl = "🔴 pas disponible" if est_dispo else "🟢 Disponible"
                if st.button(btn_lbl, key=f"dispo_{row['donor_id']}_{est_dispo}"):
                    basculer_disponible(row['donor_id'], 0 if est_dispo else 1); st.rerun()


# =============================================================================
# PAGE 4 — PRÉDICTION ML
# =============================================================================
elif page == "Prédiction ML":
    st.markdown("""<div class='header'><h1>🤖 Prédiction ML</h1>
    <p>Random Forest + SMOTE · Sauvegardé avec joblib</p></div>""", unsafe_allow_html=True)

    if art is None:
        st.warning("⚠️ Aucun modèle entraîné.")
        if st.button("🚀 Entraîner le modèle maintenant", width='stretch'):
            with st.spinner("⏳"): art = entrainer_et_sauvegarder(df); st.session_state.ml_artefacts = art
            st.success(f"✅ AUC={art['auc']:.4f} · F1={art['f1']:.4f}"); st.rerun()
        st.stop()

    modele,le_bg,le_city,FEATURES,auc,f1,X_test,y_test,y_pred,y_proba,avant_smote,apres_smote = get_ml()

    col_info, col_btn = st.columns([3,1])
    with col_info:
        st.markdown(f"""<div style='background:white;border-radius:12px;padding:14px;box-shadow:var(--shadow);margin-bottom:16px'>
            🏆 <b>Random Forest + SMOTE</b> &nbsp;|&nbsp; AUC = <b style='color:#C62828'>{auc:.4f}</b>
            &nbsp;|&nbsp; F1 = <b style='color:#C62828'>{f1:.4f}</b>
            &nbsp;|&nbsp; Entraîné le <b>{art.get("trained_at","—")}</b></div>""", unsafe_allow_html=True)
    with col_btn:
        if st.button("🔄 Ré-entraîner", width='stretch'):
            with st.spinner("⏳"): art = entrainer_et_sauvegarder(df); st.session_state.ml_artefacts = art
            st.success(f"✅ AUC={art['auc']:.4f}"); st.rerun()

    c1,c2 = st.columns(2)
    with c1:
        st.markdown("### 📋 Profil du Donneur")
        months = st.slider("📅 Mois depuis premier don",1,120,24)
        pintes = st.slider("🩸 Pintes moyennes par don",0.5,5.0,2.0,step=0.1)
        ancien = st.slider("🗓️ Ancienneté (années)",0,10,3)
        groupe = st.selectbox("🩸 Groupe Sanguin", sorted(list(le_bg.classes_)))
        vilp   = st.selectbox("📍 Ville",          sorted(list(le_city.classes_)))
        st.markdown("<br>", unsafe_allow_html=True)
        btn = st.button("🔍 Lancer la Prédiction", width='stretch')

    with c2:
        st.markdown("### 📊 Résultat")
        if btn:
            Xi = pd.DataFrame([{'months_since_first_donation':months,'pintes_par_don':pintes,
                'anciennete_ans':ancien,'blood_group_encoded':le_bg.transform([groupe])[0],
                'city_encoded':le_city.transform([vilp])[0]}])[FEATURES]
            pr = modele.predict_proba(Xi)[0][1]; pred = modele.predict(Xi)[0]
            if pred == 1:
                st.markdown(f"""<div class='card-fidele'><div style='font-size:2.5rem'>⭐</div>
                    <div style='font-size:1.5rem;font-weight:800;color:#166534'>DONNEUR FIDÈLE</div>
                    <div style='color:#166534;margin-top:4px'>Score : {pr*100:.1f}%</div></div>""", unsafe_allow_html=True)
                st.success("✅ Contacter en priorité.")
            else:
                st.markdown(f"""<div class='card-occasion'><div style='font-size:2.5rem'>🟡</div>
                    <div style='font-size:1.5rem;font-weight:800;color:#854d0e'>DONNEUR OCCASIONNEL</div>
                    <div style='color:#854d0e;margin-top:4px'>Score : {pr*100:.1f}%</div></div>""", unsafe_allow_html=True)
                st.warning("🟡 Programme de sensibilisation.")
            fig = go.Figure(go.Indicator(mode="gauge+number",value=pr*100,
                number={'suffix':"%",'font':{'size':50,'color':"#C62828"}},
                title={'text':"Score de Fidélité",'font':{'size':16}},
                gauge={'axis':{'range':[0,100]},'bar':{'color':"#C62828",'thickness':0.75},
                       'bgcolor':"white",'borderwidth':2,'bordercolor':"#e2e8f0",
                       'steps':[{'range':[0,45],'color':"#fef9c3"},{'range':[45,70],'color':"#fed7aa"},{'range':[70,100],'color':"#dcfce7"}],
                       'threshold':{'line':{'color':"#C62828",'width':3},'thickness':0.8,'value':50}}))
            fig.update_layout(height=260,margin=dict(t=50,b=0,l=20,r=20),paper_bgcolor="rgba(0,0,0,0)",font={'family':"Inter"})
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("👈 Remplissez le profil et cliquez sur **Lancer la Prédiction**")


# =============================================================================
# PAGE 5 — MATCHING
# =============================================================================
elif page == "Matching Patient":
    st.markdown("""<div class='header'><h1>⚡ Matching Donneur → Patient</h1>
    <p>Trouvez le meilleur donneur compatible en temps réel</p></div>""", unsafe_allow_html=True)

    c1,c2 = st.columns([1,2])
    with c1:
        st.markdown("### 🏥 Informations Patient")
        gp   = st.selectbox("🩸 Groupe Sanguin", GROUPES)
        vp   = st.selectbox("📍 Ville", sorted(df['city'].unique()))
        urg  = st.select_slider("🚨 Urgence",["🟡 Normal","🟠 Urgent","🔴 Critique"],value="🟠 Urgent")
        topk = st.slider("🔢 Résultats",3,20,5)
        st.markdown("<br>", unsafe_allow_html=True)
        btn_m = st.button("⚡ Lancer le Matching", width='stretch')
        n_c = df[(df['disponible']==1)&df['blood_group'].apply(lambda g:est_compatible(g,gp))].shape[0]
        st.metric("Donneurs compatibles disponibles", f"{n_c:,}")

    with c2:
        st.markdown("### 🎯 Résultats")
        if btn_m:
            elig = df[df['disponible']==1].copy()
            elig['compat'] = elig['blood_group'].apply(lambda g: est_compatible(g,gp))
            comp = elig[elig['compat']].copy()
            if len(comp) == 0:
                st.error(f"❌ Aucun donneur compatible pour {gp}")
            else:
                comp['score'] = (
                    (comp['number_of_donation']/comp['number_of_donation'].max()*45)+
                    (comp['pints_donated']/comp['pints_donated'].max()*25)+
                    (comp['anciennete_ans']/(comp['anciennete_ans'].max()+1)*15)+
                    (comp['city']==vp).astype(int)*10+
                    (comp['blood_group']=='O-').astype(int)*5
                ).round(1)
                top = comp.sort_values('score',ascending=False).head(topk)
                st.success(f"✅ **{len(top)} donneurs** compatibles pour **{gp}**")
                for i,(_,r) in enumerate(top.iterrows()):
                    nom_d=r.get('name','—') or '—'; tel_d=r.get('contact_number','—') or '—'
                    badge="🥇 MEILLEUR MATCH" if i==0 else f"#{i+1}"
                    bg="card-match-best" if i==0 else "card-match"; c_txt="#C62828" if i==0 else "#374151"
                    pts_dons=round(r['number_of_donation']/comp['number_of_donation'].max()*45,1)
                    pts_pintes=round(r['pints_donated']/comp['pints_donated'].max()*25,1)
                    pts_ancien=round(r['anciennete_ans']/(comp['anciennete_ans'].max()+1)*15,1)
                    pts_ville=10 if r['city']==vp else 0; pts_univ=5 if r['blood_group']=='O-' else 0
                    st.markdown(f"""
                    <div class='{bg}'>
                        <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:8px'>
                            <div><span style='font-weight:800;color:{c_txt}'>{badge}</span>
                            &nbsp;|&nbsp;<span style='color:#C62828;font-weight:700'>{r['blood_group']}</span>
                            &nbsp;|&nbsp;<span style='color:#475569'>{r['city']}</span></div>
                            <span style='color:#C62828;font-weight:800;font-size:1.2rem'>🎯 {r['score']:.1f}/100</span>
                        </div>
                        <div style='display:flex;gap:16px;font-size:0.85rem;border-top:1px solid #f1f5f9;padding-top:8px;flex-wrap:wrap'>
                            <div>👤 <b>Nom</b> : {nom_d}</div><div>📞 <b>Tél</b> : {tel_d}</div>
                            <div>💉 {int(r['number_of_donation'])} dons <span style='color:#C62828'>({pts_dons}pts)</span></div>
                            <div>🩸 {int(r['pints_donated'])} pintes <span style='color:#C62828'>({pts_pintes}pts)</span></div>
                            <div>📅 {int(r['anciennete_ans'])}ans <span style='color:#C62828'>({pts_ancien}pts)</span></div>
                            <div>📍 <span style='color:#C62828'>+{pts_ville}pts</span></div>
                            <div>🌍 <span style='color:#C62828'>+{pts_univ}pts</span></div>
                        </div>
                    </div>""", unsafe_allow_html=True)
        else:
            st.info("👈 Renseignez les infos du patient et cliquez sur **Lancer le Matching**")


# =============================================================================
# PAGE 6 — PERFORMANCE ML
# =============================================================================
elif page == "Performance ML":
    st.markdown("""<div class='header'><h1>📊 Performance du Modèle ML</h1>
    <p>Random Forest + SMOTE + joblib</p></div>""", unsafe_allow_html=True)

    if art is None:
        st.warning("⚠️ Aucun modèle entraîné.")
        if st.button("🚀 Entraîner maintenant", width='stretch'):
            with st.spinner("⏳"): art = entrainer_et_sauvegarder(df); st.session_state.ml_artefacts = art
            st.rerun()
        st.stop()

    modele,le_bg,le_city,FEATURES,auc,f1,X_test,y_test,y_pred,y_proba,avant_smote,apres_smote = get_ml()

    c1,c2,c3,c4 = st.columns(4)
    with c1: st.metric("🏆 Modèle",   "Random Forest")
    with c2: st.metric("📈 AUC-ROC",  f"{auc:.4f}")
    with c3: st.metric("🎯 F1-Score", f"{f1:.4f}")
    with c4: st.metric("🧪 Test set", f"{len(X_test):,}")

    st.markdown("<br>", unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["📊 Métriques","🔍 Analyse des Scores"])

    with tab1:
        c1,c2 = st.columns(2)
        with c1:
            cm=confusion_matrix(y_test,y_pred)
            fig=px.imshow(cm,labels=dict(x="Prédit",y="Réel"),x=["Occasionnel","Fidèle"],y=["Occasionnel","Fidèle"],
                          color_continuous_scale="Reds",text_auto=True,title="Matrice de Confusion")
            fig.update_coloraxes(showscale=False); st.plotly_chart(theme(fig), width='stretch')
        with c2:
            imp=modele.feature_importances_
            fig=px.bar(x=imp,y=FEATURES,orientation='h',color=imp,color_continuous_scale='Reds',
                       title="Importance des Variables",labels={'x':'Importance','y':'Variable'},text=imp)
            fig.update_traces(texttemplate='%{text:.3f}',textposition='outside')
            fig.update_coloraxes(showscale=False); st.plotly_chart(theme(fig), width='stretch')

        fpr,tpr,_=roc_curve(y_test,y_proba)
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=fpr,y=tpr,mode='lines',name=f'AUC={auc:.4f}',line=dict(color='#C62828',width=3)))
        fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode='lines',name='Aléatoire',line=dict(color='gray',width=1,dash='dash')))
        fig.update_layout(title="Courbe ROC",xaxis_title="Taux Faux Positifs",yaxis_title="Taux Vrais Positifs")
        st.plotly_chart(theme(fig,350), width='stretch')

    with tab2:
        _d2=df.copy()
        _d2['blood_group_encoded']=le_bg.transform(_d2['blood_group'])
        _d2['city_encoded']=le_city.transform(_d2['city'])
        sc=modele.predict_proba(_d2[FEATURES])[:,1]
        fig=px.histogram(x=sc,nbins=40,color_discrete_sequence=['#EF5350'],
                         title="Distribution des Scores de Fidélité",labels={'x':'Score','y':'Nb donneurs'})
        fig.add_vline(x=0.5,line_dash="dash",line_color="#C62828",annotation_text="Seuil 50%")
        st.plotly_chart(theme(fig,320), width='stretch')
        t=pd.DataFrame({'Seuil':['< 0.45','0.45–0.70','> 0.70'],'Profil':['🔴 Faible','🟡 Moyen','🟢 Élevé'],
            'Action':['Programme sensibilisation','Relancer','Contacter en priorité'],
            'Nombre':[int((sc<0.45).sum()),int(((sc>=0.45)&(sc<0.70)).sum()),int((sc>=0.70).sum())]})
        st.dataframe(t, width='stretch', hide_index=True)


# =============================================================================
# PAGE 7 — ADMINISTRATION (Admin uniquement)
# =============================================================================
elif page == "Administration":
    if not is_admin():
        st.error("🚫 Accès refusé. Page réservée aux Administrateurs.")
        st.stop()

    st.markdown("""<div class='header'><h1>⚙️ Administration</h1>
    <p>Gestion avancée · Accès Admin uniquement 👑</p></div>""", unsafe_allow_html=True)

    tab_sup, tab_users = st.tabs(["🗑️ Supprimer des Donneurs","👥 Comptes Utilisateurs"])

    with tab_sup:
        st.markdown("### 🗑️ Supprimer un Donneur de la Base")
        st.markdown("""<div class='danger-zone'>
            ⚠️ <b>Zone de danger</b> — La suppression est <b>définitive et irréversible</b>.
            Préférez modifier la disponibilité si possible.
        </div>""", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        df_tous = lire_donneurs()
        with st.expander("🔽 Filtres", expanded=True):
            c1,c2 = st.columns(2)
            with c1: fg_s = st.selectbox("🩸 Groupe",["Tous"]+sorted(df_tous['blood_group'].unique().tolist()),key="fg_sup")
            with c2: src_s = st.radio("📁 Source",["Tous","CSV","Manuel"],horizontal=True,key="src_sup")

        df_g = df_tous.copy()
        if fg_s  != "Tous":    df_g = df_g[df_g['blood_group']==fg_s]
        if src_s == "CSV":     df_g = df_g[df_g['source']=='csv']
        elif src_s == "Manuel": df_g = df_g[df_g['source']=='manuel']

        st.markdown(f"**{len(df_g)} donneurs** — cliquez 🗑️ puis confirmez avec ✅")
        st.markdown("<br>", unsafe_allow_html=True)

        for _, row in df_g.head(50).iterrows():
            did = row['donor_id']
            col_info, col_btn = st.columns([4,1])
            with col_info:
                badge_d = "<span class='badge-dispo'>✅</span>" if row['disponible']==1 else "<span class='badge-indispo'>❌</span>"
                st.markdown(f"""
                <div style='background:white;border-radius:10px;padding:12px 16px;
                     box-shadow:0 1px 4px rgba(0,0,0,0.08);margin-bottom:6px'>
                    {badge_d} &nbsp;
                    <b style='color:#C62828'>{row.get('blood_group','—')}</b> &nbsp;|&nbsp;
                    <b>{row.get('name','—')}</b> &nbsp;|&nbsp;
                    📞 {row.get('contact_number','—')} &nbsp;|&nbsp;
                    📍 {row.get('city','—')} &nbsp;|&nbsp;
                    💉 {int(row.get('number_of_donation',0))} dons &nbsp;|&nbsp;
                    <span style='font-size:0.75rem;color:#9ca3af'>{row.get('source','—')} · {did}</span>
                </div>""", unsafe_allow_html=True)
            with col_btn:
                if st.session_state.confirm_delete == did:
                    cc1, cc2 = st.columns(2)
                    with cc1:
                        if st.button("✅", key=f"oui_{did}"):
                            supprimer_donneur(did)
                            st.session_state.confirm_delete = None
                            st.success(f"Donneur `{did}` supprimé.")
                            st.rerun()
                    with cc2:
                        if st.button("❌", key=f"non_{did}"):
                            st.session_state.confirm_delete = None; st.rerun()
                else:
                    if st.button("🗑️", key=f"del_{did}"):
                        st.session_state.confirm_delete = did; st.rerun()

        if st.session_state.confirm_delete:
            st.warning(f"⚠️ Confirmez la suppression de `{st.session_state.confirm_delete}` → cliquez ✅")

    with tab_users:
        st.markdown("### 👥 Comptes Utilisateurs")
        st.markdown("""
        <div style='background:white;border-radius:12px;padding:20px;box-shadow:var(--shadow)'>
            <table style='width:100%;border-collapse:collapse;font-size:0.9rem'>
                <tr style='background:#f8fafc;font-weight:700'>
                    <td style='padding:10px'>Identifiant</td><td style='padding:10px'>Rôle</td>
                    <td style='padding:10px'>Permissions</td>
                </tr>
                <tr style='border-top:1px solid #f1f5f9'>
                    <td style='padding:10px'><b>admin</b></td>
                    <td style='padding:10px'><span class='badge-admin'>👑 Admin</span></td>
                    <td style='padding:10px'>Toutes les pages + <b>Administration + Suppression</b></td>
                </tr>
                <tr style='border-top:1px solid #f1f5f9'>
                    <td style='padding:10px'><b>agent1</b></td>
                    <td style='padding:10px'><span class='badge-agent'>👤 Agent</span></td>
                    <td style='padding:10px'>Dashboard · Recherche · Ajouter · ML · Matching · Performance</td>
                </tr>
                <tr style='border-top:1px solid #f1f5f9'>
                    <td style='padding:10px'><b>agent2</b></td>
                    <td style='padding:10px'><span class='badge-agent'>👤 Agent</span></td>
                    <td style='padding:10px'>Dashboard · Recherche · Ajouter · ML · Matching · Performance</td>
                </tr>
            </table>
        </div>""", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.info("ℹ️ Pour modifier les mots de passe, éditez le dictionnaire `USERS` dans le code source.")


# =============================================================================
# FOOTER
# =============================================================================
st.markdown("---")
st.markdown("""
<div style="text-align:center;padding:2rem;background:linear-gradient(135deg,#C62828 0%,#EF5350 100%);border-radius:12px;color:white;">
    <h3 style="margin:0;font-family:'Inter',sans-serif;font-weight:800">🩸 BLOODCONNECT</h3>
    <p style="margin:0.5rem 0 0;opacity:0.9;font-family:'Inter',sans-serif">
        © 2025 Master SSD  - Développée avec Streamlit
    </p>
</div>
""", unsafe_allow_html=True)