import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
from sklearn.ensemble import IsolationForest
import shap
import numpy as np
import random
import datetime
from datetime import timedelta
import os 
import io 
import json
from typing import List, Dict, Any
from contextlib import asynccontextmanager

# --- (NEW) IMPORTS FOR IMAGE ANALYSIS ---
from transformers import ViTFeatureExtractor, ViTForImageClassification
from PIL import Image
import torch
# ----------------------------------------

# Import our Firebase logic
from firebase_config import db, verify_token

# --- (NEW) LOAD VISION AI MODEL ---
# Load the pre-trained model and feature extractor from Hugging Face
print("--- Loading Vision AI Model (google/vit-base-patch16-224) ---")
image_feature_extractor = ViTFeatureExtractor.from_pretrained('google/vit-base-patch16-224')
image_model = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224')
print("--- Vision AI Model Loaded ---")
# ----------------------------------

# Get the absolute path to this file's directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- KAGGLE DATASET CONFIGURATION ---
COLUMN_RENAME_MAP = {
    'policy_number': 'claim_id', # Using policy_number as the unique claim_id
    'total_claim_amount': 'claim_amount',
    'age': 'policyholder_age',
    'months_as_customer': 'claims_in_past_year', # Re-purposing this field
    'incident_type': 'claim_category',
    'incident_severity': 'incident_subtype',
    'collision_type': 'claim_status',
    'policy_annual_premium': 'premium_paid',
    'policy_bind_date': 'policy_start_date',
    'incident_date': 'incident_date',
    'police_report_available': 'documents_provided',
    'fraud_reported': 'fraud_reported'
}
# --- End Configuration ---

# --- DUAL DATA SOURCE LOGIC ---
USE_DUMMY_DATA = True
df_real_data = pd.DataFrame()
REAL_DATA_FILE = os.path.join(BASE_DIR, "claims_data.csv") 

if os.path.exists(REAL_DATA_FILE):
    try:
        df_raw = pd.read_csv(REAL_DATA_FILE)
        mapped_cols = list(COLUMN_RENAME_MAP.keys())
        
        if not all(col in df_raw.columns for col in mapped_cols):
            print("="*50)
            print("WARNING: Column map mismatch. Your CSV does not match the Kaggle dataset structure.")
            print(f"Missing columns: {[col for col in mapped_cols if col not in df_raw.columns]}")
            print("Falling back to dummy data.")
            print("="*50)
        else:
            df_real_data = df_raw.rename(columns=COLUMN_RENAME_MAP)
            # Call helper to fill missing fields
            df_real_data = fill_missing_fields(df_real_data, COLUMN_RENAME_MAP.values()) 
            USE_DUMMY_DATA = False
            print("--- Loaded REAL data from claims_data.csv (Kaggle) ---")
    except Exception as e:
        print(f"Error loading {REAL_DATA_FILE}: {e}. Falling back to dummy data.")
else:
    print(f"--- '{REAL_DATA_FILE}' not found. Falling back to dummy data. ---")


# --- Pydantic Models ---
class Claim(BaseModel):
    claim_id: str
    claim_amount: float
    insured_value: float
    policyholder_age: int
    claims_in_past_year: int
    claim_category: str
    incident_subtype: str
    claim_status: str
    premium_paid: float
    policy_start_date: str
    policy_end_date: str
    incident_date: str
    policy_valid: bool
    documents_provided: bool
    fraud_reported: str = "N/A"

class Settings(BaseModel):
    sensitivity: float
    amount_threshold: float
    frequency_threshold: float
    age_threshold: float

class BatchPayload(BaseModel):
    claims: List[Claim]
    settings: Settings

class SingleClaimPayload(BaseModel):
    claim: Claim
    settings: Settings

class SettlementPayload(BaseModel):
    claim_id: str
    analyst_name: str
    settlement_amount: float

class FlagClaimPayload(BaseModel):
    claim: Dict[str, Any]
    reasoning: str
    risk_level: str

# --- Lifespan Event Handler ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # On startup
    load_initial_data()
    yield
    # On shutdown
    pass

# --- App Setup ---
app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)
model_cache = {}
current_data_df = pd.DataFrame()

# --- Helpers ---
def set_current_data(df: pd.DataFrame):
    global current_data_df
    current_data_df = df.copy()

def fill_missing_fields(df, mapped_fields):
    if 'insured_value' not in mapped_fields:
        try:
            df['insured_value'] = df['premium_paid'] * 30
        except Exception:
            df['insured_value'] = df['claim_amount']
            
    if 'policy_end_date' not in mapped_fields:
        try:
             df['policy_end_date'] = pd.to_datetime(df['policy_start_date']) + pd.DateOffset(years=1)
        except Exception:
             df['policy_end_date'] = datetime.date.today().isoformat()
             
    if 'policy_valid' not in mapped_fields:
        try:
            df['policy_valid'] = (
                (pd.to_datetime(df['incident_date']) >= pd.to_datetime(df['policy_start_date'])) &
                (pd.to_datetime(df['incident_date']) <= pd.to_datetime(df['policy_end_date']))
            )
        except Exception:
            df['policy_valid'] = True
            
    for col in Claim.model_fields.keys():
        if col not in df.columns:
            if col in ['documents_provided']:
                df[col] = True
            elif col in ['claim_id', 'claim_category', 'incident_subtype', 'claim_status', 'policy_start_date', 'policy_end_date', 'incident_date']:
                df[col] = "Unknown"
            elif col == 'fraud_reported':
                df[col] = "N/A"
            else:
                df[col] = 0
                
    if 'claim_id' not in mapped_fields:
         df['claim_id'] = [f"C-{random.randint(1000, 9999)}" for _ in range(len(df))]
         
    try:
        df['claim_amount'] = pd.to_numeric(df['claim_amount'], errors='coerce').fillna(0)
        df['insured_value'] = pd.to_numeric(df['insured_value'], errors='coerce').fillna(0)
        df['policyholder_age'] = pd.to_numeric(df['policyholder_age'], errors='coerce').fillna(0).astype(int)
        df['claims_in_past_year'] = pd.to_numeric(df['claims_in_past_year'], errors='coerce').fillna(0).astype(int)
        df['premium_paid'] = pd.to_numeric(df['premium_paid'], errors='coerce').fillna(0)
        
        df['documents_provided'] = df['documents_provided'].apply(lambda x: True if str(x).lower() in ['true', 'yes', 'y', '1'] else False)
        df['policy_valid'] = df['policy_valid'].apply(lambda x: True if str(x).lower() in ['true', 'yes', 'y', '1'] else False)
        
        df['policy_start_date'] = df['policy_start_date'].astype(str)
        df['policy_end_date'] = df['policy_end_date'].astype(str)
        df['incident_date'] = df['incident_date'].astype(str)
        
    except Exception as e:
        print(f"Error coercing types: {e}")
        raise ValueError("Error in data file: Could not convert amount/age/premium fields to numbers.")

    return df

def load_initial_data():
    global current_data_df
    if not USE_DUMMY_DATA:
        current_data_df = df_real_data.copy()
    else:
        print(f"--- '{REAL_DATA_FILE}' not found. Using dummy data. ---")
        current_data_df = pd.DataFrame([_generate_claim(i) for i in range(20)])

def get_category_profiles():
    return {
        'Auto': (1000, 2000, 0.8, 2.5, 1.2, ['Collision', 'Theft', 'Vandalism']),
        'Property': (2500, 5000, 0.2, 1.2, 1.1, ['Fire', 'Theft', 'Natural Disaster']),
        'Healthcare': (1500, 2500, 0.1, 0.6, 1.3, ['Hospital Bill', 'Prescription', 'Specialist']),
        'Life': (8000, 12000, 0.5, 1.1, 1.0, ['Death Certificate']),
        'Travel': (500, 1000, 0.1, 0.9, 1.0, ['Lost Baggage', 'Medical', 'Cancellation']),
        'Marine': (10000, 20000, 0.3, 1.3, 1.5, ['Lost Cargo', 'Piracy', 'Damage']),
        'Business': (20000, 30000, 0.4, 1.0, 1.4, ['Fire', 'Theft', 'Supply Chain'])
    }
def _generate_claim(claim_id, is_fraud=False):
    today = datetime.date.today()
    category_profiles = get_category_profiles()
    category = random.choice(list(category_profiles.keys()))
    profile = category_profiles[category]
    base_premium = random.randint(profile[0], profile[1])
    
    policy_start_date = today - timedelta(days=random.randint(365, 1095))
    policy_end_date = policy_start_date + timedelta(days=365)

    fraud_type = 'valid'
    fraud_reported = "N"
    if is_fraud:
        fraud_type = random.choice(['early_claim', 'lapsed_policy', 'exceeds_value'])
        fraud_reported = "Y"
    
    if fraud_type == 'valid':
        incident_date = policy_start_date + timedelta(days=random.randint(60, 364))
    elif fraud_type == 'early_claim':
        incident_date = policy_start_date + timedelta(days=random.randint(1, 60))
    else: 
        incident_date = policy_end_date + timedelta(days=random.randint(1, 30))
        
    policy_valid = (policy_start_date <= incident_date <= policy_end_date)
    
    if is_fraud or fraud_type == 'early_claim':
        age = random.randint(18, 25)
    else:
        age = random.randint(18, 75)
        
    premium_paid = base_premium
    if age < 25:
        premium_paid *= profile[4]
    
    insured_value = round(premium_paid * random.randint(20, 50), 2)
    
    if is_fraud:
        prior_claims = random.randint(2, 4)
        documents_provided = False
        if fraud_type == 'exceeds_value':
            claim_amount = round(insured_value * random.uniform(1.1, 1.5), 2)
        else:
            claim_amount = round(insured_value * random.uniform(0.5, 0.8), 2)
    else:
        prior_claims = random.choice([0, 0, 1])
        documents_provided = True
        claim_multiplier = random.uniform(profile[2], profile[3])
        if category == 'Auto':
             # (FIXED) Changed 0.1 to 0.09 to make sure it passes the <= 0.1 check
             claim_amount = round(insured_value * random.uniform(0.05, 0.09), 2)
        else:
             claim_amount = round(insured_value * claim_multiplier * 0.1, 2) 
        
    incident_subtype = random.choice(profile[5])
        
    return {
        'claim_id': f'C-{claim_id}',
        'claim_amount': claim_amount,
        'insured_value': insured_value,
        'policyholder_age': age,
        'claims_in_past_year': prior_claims,
        'claim_category': category,
        'incident_subtype': incident_subtype,
        'claim_status': random.choice(['Settled', 'Submitted', 'Under Review']),
        'premium_paid': round(premium_paid, 2),
        'policy_start_date': policy_start_date.isoformat(),
        'policy_end_date': policy_end_date.isoformat(),
        'incident_date': incident_date.isoformat(),
        'policy_valid': policy_valid,
        'documents_provided': documents_provided,
        'fraud_reported': fraud_reported
    }
    
def clean_header(header: str) -> str:
    return str(header).lower().replace("_", "").replace(" ", "")

TARGET_SCHEMA = {
    'claim_id': ['id', 'claimid', 'policynumber', 'claim_number'],
    'claim_amount': ['amount', 'claimamount', 'totalclaim', 'claim_value'],
    'insured_value': ['insuredvalue', 'policyvalue', 'vehicle_value'],
    'policyholder_age': ['age', 'holderage', 'clientage', 'customer_age'],
    'claims_in_past_year': ['priorclaims', 'pastclaims', 'totalclaimcount', 'months_as_customer'],
    'claim_category': ['category', 'type', 'incidenttype', 'claim_type'],
    'incident_subtype': ['subtype', 'severity', 'incidentseverity'],
    'claim_status': ['status', 'claimstatus', 'collisiontype'],
    'premium_paid': ['premium', 'annualpremium', 'policypremium'],
    'policy_start_date': ['startdate', 'policystart', 'binddate'],
    'policy_end_date': ['enddate', 'policyend'],
    'incident_date': ['incidentdate', 'dateofloss', 'accidentdate'],
    'policy_valid': ['active', 'valid', 'policyactive'],
    'documents_provided': ['docs', 'documents', 'reportavailable', 'docssubmitted', 'police_report_available'],
    'fraud_reported': ['fraud', 'fraudreported', 'is_fraud']
}

def auto_map_columns(csv_headers: List[str]) -> Dict[str, Any]:
    mapped = {}
    unmapped = []
    clean_headers = {clean_header(h): h for h in csv_headers}
    
    for target_field, keywords in TARGET_SCHEMA.items():
        found = False
        for keyword in keywords:
            for clean_h, original_h in clean_headers.items():
                if keyword in clean_h:
                    mapped[target_field] = original_h
                    found = True
                    break
            if found:
                break
        if not found:
            unmapped.append(target_field)
            
    if 'claim_amount' not in mapped or 'policyholder_age' not in mapped:
        return {"error": f"Auto Mapper Failed: Could not find required fields 'claim_amount' or 'policyholder_age'. Found: {csv_headers}"}
        
    print(f"Auto-mapped columns: {mapped}")
    print(f"Unmapped columns (will use defaults): {unmapped}")
    return {"map": mapped, "unmapped": unmapped}

def map_docs_to_int(value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        val_lower = value.lower()
        if val_lower in ['y', 'yes', 'true', '1']:
            return 1
    return 0

# --- Central Analysis Logic Function ---
def analyze_dataframe(df: pd.DataFrame, settings: Settings) -> Dict[str, Any]:
    
    # --- AI Pre-processing ---
    try:
        df['policy_duration_days'] = (
            pd.to_datetime(df['policy_end_date']) - 
            pd.to_datetime(df['policy_start_date'])
        ).dt.days
        
        df['days_since_start_to_incident'] = (
            pd.to_datetime(df['incident_date']) - 
            pd.to_datetime(df['policy_start_date'])
        ).dt.days
    except Exception as e:
        print(f"Warning: Could not parse dates, defaulting to 0. Error: {e}")
        df['policy_duration_days'] = 365
        df['days_since_start_to_incident'] = 180

    df['docs_provided_int'] = df['documents_provided'].apply(map_docs_to_int)

    categorical_cols = ['claim_category', 'incident_subtype', 'claim_status']
    all_unique_values = {
        col: df[col].dropna().unique().tolist() for col in categorical_cols if col in df.columns
    }
    
    df_processed = pd.get_dummies(df, columns=categorical_cols, drop_first=False)
    
    features_to_analyze = [
        'claim_amount', 
        'insured_value',
        'policyholder_age', 
        'claims_in_past_year',
        'premium_paid',
        'policy_duration_days',
        'days_since_start_to_incident',
        'docs_provided_int'
    ]
    
    dummy_cols = [col for col in df_processed.columns if any(col.startswith(cat) for cat in categorical_cols)]
    features_to_analyze.extend(dummy_cols)
    
    features_to_analyze = sorted(list(set(features_to_analyze)))
    
    train_df_final = df_processed.reindex(columns=features_to_analyze, fill_value=0)
    
    # Handle NaNs that might have been introduced
    train_df_final = train_df_final.fillna(0)

    # --- Run AI Model & SHAP ---
    model = IsolationForest(contamination=settings.sensitivity, random_state=42)
    model.fit(train_df_final)
    
    df['risk_score'] = model.decision_function(train_df_final)
    df['ai_flag'] = model.predict(train_df_final)
    
    explainer = shap.Explainer(model)
    shap_values = explainer(train_df_final)

    # --- Risk Logic (with Domain Knowledge) ---
    reasons_list = []
    risk_levels_list = []
    shap_data_list = []

    for index, row in df.iterrows():
        reasons = []
        is_high_risk = False 

        if not row['policy_valid']:
            reasons.append("Policy was not active on incident date")
            is_high_risk = True 
            
        if (row['days_since_start_to_incident'] < 60) and row['policy_valid']:
            reasons.append("Early Claim (incident < 60 days from policy start)")
            
        if row['insured_value'] > 0 and row['claim_amount'] > row['insured_value']:
            reasons.append("Claim exceeds Insured Value")
            is_high_risk = True
            
        if not row['documents_provided']:
             reasons.append("Missing supporting documents")

        if row['claim_amount'] > settings.amount_threshold:
            reasons.append(f"Amount ({row['claim_amount']:,}) > threshold (₹{settings.amount_threshold:,})")
        if row['claims_in_past_year'] >= settings.frequency_threshold:
            reasons.append(f"Prior Claims ({row['claims_in_past_year']}) >= threshold ({settings.frequency_threshold})")
        if row['policyholder_age'] < settings.age_threshold:
            reasons.append(f"Age ({row['policyholder_age']}) < threshold ({settings.age_threshold})")
        
        shap_for_row = {}
        if row['ai_flag'] == -1:
            shap_row_values = shap_values.values[index]
            max_feature_index = np.argmax(np.abs(shap_row_values))
            max_feature_name = features_to_analyze[max_feature_index].replace("claim_category_", "").replace("claim_status_", "").replace("incident_subtype_","")
            reasons.append(f"AI Anomaly (Main Driver: {max_feature_name})")
            shap_for_row = {f: float(v) for f, v in zip(features_to_analyze, shap_row_values)}
        
        shap_data_list.append(shap_for_row)

        if not reasons:
            risk_levels_list.append('Low')
            reasons_list.append('Passes all checks')
        else:
            reasons_list.append(" | ".join(reasons))
            if is_high_risk or len(reasons) >= 2:
                risk_levels_list.append('High')
            else:
                risk_levels_list.append('Medium')
            
    df['reasoning'] = reasons_list
    df['risk_level'] = risk_levels_list
    df['shap_data'] = shap_data_list 
    
    global model_cache
    model_cache = {
        "model": model,
        "training_columns": train_df_final.columns.tolist(),
        "features_to_analyze": features_to_analyze,
        "all_unique_values": all_unique_values,
    }
    
    analyzed_data_list = []
    for index, row in df.iterrows():
        row_dict = row.to_dict()
        for col in row_dict:
            if isinstance(row_dict[col], (np.integer, np.int64)):
                row_dict[col] = int(row_dict[col])
            elif isinstance(row_dict[col], (np.floating, np.float64)):
                row_dict[col] = float(row_dict[col])
            elif isinstance(row_dict[col], (np.bool_)):
                row_dict[col] = bool(row_dict[col])
            elif pd.isna(row_dict[col]):
                row_dict[col] = None 
        
        analyzed_data_list.append(row_dict)
    
    model_info_for_react = {
        "training_columns": [str(col) for col in train_df_final.columns],
        "features_to_analyze": [str(f) for f in features_to_analyze],
        "all_unique_values": all_unique_values,
    }

    return {
        "analyzed_data": analyzed_data_list,
        "model_info": model_info_for_react
    }

# --- (NEW) Security Dependency ---
async def get_current_user(authorization: str = Header(None)):
    """Verifies Firebase token and returns user data."""
    if authorization is None:
        # This will fail for any protected endpoint, but allows public endpoints
        return None
        
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid Authorization header")
    token = authorization.split("Bearer ")[1]
    
    if db is None:
         raise HTTPException(status_code=500, detail="Firebase Admin SDK not initialized. Check 'serviceAccountKey.json'.")
    
    user = verify_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return user

# --- API Endpoints ---

@app.get("/get_demo_data")
async def get_demo_data():
    """ 
    (FIXED) Sends a sample of the *currently loaded* data.
    This endpoint is now public (no auth dependency) to fix 422 errors.
    """
    global current_data_df, USE_DUMMY_DATA
    try:
        # (FIXED) If in dummy mode, *always* generate new data for this call
        if USE_DUMMY_DATA:
            print("--- Generating NEW dummy data for /get_demo_data ---")
            new_dummy_data = pd.DataFrame([_generate_claim(i) for i in range(20)])
            set_current_data(new_dummy_data) # Update the global df
            return new_dummy_data.to_dict('records')
        
        # If using REAL data, sample from it
        elif not current_data_df.empty:
            sample_size = min(20, len(current_data_df))
            return current_data_df.sample(sample_size).replace({pd.NaT: None}).to_dict('records')
            
        # Fallback if something went wrong
        else:
            return [_generate_claim(i) for i in range(20)]

    except Exception as e:
        print(f"Error in /get_demo_data: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/get_random_claim")
async def get_random_claim(user: dict = Depends(get_current_user)):
    """ (FIXED) Serves 1 random claim from the *currently loaded* data. """
    if not user: raise HTTPException(status_code=401, detail="Not authenticated")
    global current_data_df
    if current_data_df.empty:
        return _generate_claim(random.randint(3000, 9999))
        
    return current_data_df.sample(1).replace({pd.NaT: None}).to_dict('records')[0]


@app.post("/analyze_batch")
async def analyze_batch(payload: BatchPayload, user: dict = Depends(get_current_user)):
    """ Analyzes a batch of *demo* data. """
    if not user: raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        df = pd.DataFrame([c.dict() for c in payload.claims])
        settings = payload.settings
        set_current_data(df)
        analysis_result = analyze_dataframe(df, settings)
        analysis_result["suggested_settings"] = settings.dict()
        return analysis_result
    except Exception as e:
        print(f"Error in /analyze_batch: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}

# --- (NEW) ENDPOINT FOR FILE UPLOAD ---
@app.post("/upload_and_analyze")
async def upload_and_analyze(file: UploadFile = File(...), settings: str = Form(...), user: dict = Depends(get_current_user)):
    if not user: raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        contents = await file.read()
        df_raw = pd.read_csv(io.BytesIO(contents))
        csv_headers = df_raw.columns.tolist()
        
        map_result = auto_map_columns(csv_headers)
        
        if "error" in map_result:
            return {"error": f"Auto-Mapping Failed: {map_result['error']}"}
        
        rename_map = {v: k for k, v in map_result["map"].items()}
        df_mapped = df_raw.rename(columns=rename_map)

        df_final = fill_missing_fields(df_mapped, map_result["map"].values())

        settings_dict = json.loads(settings)
        analysis_settings = Settings(**settings_dict)
        
        # --- (NEW) Auto-Calibrate Settings ---
        print("Auto-calibrating settings from uploaded data...")
        
        analysis_settings.amount_threshold = int(df_final['claim_amount'].quantile(0.90))
        analysis_settings.age_threshold = int(df_final['policyholder_age'].quantile(0.25))
        freq_threshold = int(df_final['claims_in_past_year'].quantile(0.90))
        analysis_settings.frequency_threshold = max(1, freq_threshold) 
        
        if 'fraud_reported' in df_final.columns:
            try:
                # Convert 'Y'/'N' or True/False to 1/0
                fraud_map = {'y': 1, 'n': 0, 'true': 1, 'false': 0, '1': 1, '0': 0, 1: 1, 0: 0}
                fraud_series = df_final['fraud_reported'].astype(str).str.lower().map(fraud_map)
                
                if fraud_series.notna().any():
                    fraud_rate = fraud_series.mean()
                    if 0.01 < fraud_rate < 0.5:
                        analysis_settings.sensitivity = round(fraud_rate, 2)
            except Exception as e:
                print(f"Could not auto-calibrate sensitivity: {e}")
                pass 
                
        print(f"New Calibrated Settings: {analysis_settings.dict()}")
        # --- End Auto-Calibration ---
        
        set_current_data(df_final)

        analysis_result = analyze_dataframe(df_final, analysis_settings)
        
        analysis_result["suggested_settings"] = analysis_settings.dict()
        
        return analysis_result

    except Exception as e:
        print(f"Error in /upload_and_analyze: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


@app.post("/adjudicate_single")
async def adjudicate_single(payload: SingleClaimPayload, user: dict = Depends(get_current_user)):
    if not user: raise HTTPException(status_code=401, detail="Not authenticated")
    global model_cache
    try:
        if "model" not in model_cache:
            return {"error": "Model is not trained. Please run Batch Analysis first."}
            
        model = model_cache["model"]
        training_columns = model_cache["training_columns"]
        all_unique_values = model_cache["all_unique_values"]
        
        claim_dict = payload.claim.dict()
        settings = payload.settings
        new_df = pd.DataFrame([claim_dict])

        # --- AI Pre-processing ---
        new_df['policy_duration_days'] = (pd.to_datetime(new_df['policy_end_date']) - pd.to_datetime(new_df['policy_start_date'])).dt.days
        new_df['days_since_start_to_incident'] = (pd.to_datetime(new_df['incident_date']) - pd.to_datetime(new_df['policy_start_date'])).dt.days
        
        new_df['docs_provided_int'] = new_df['documents_provided'].apply(map_docs_to_int)

        for col_name, categories in all_unique_values.items():
            if col_name in new_df.columns:
                for cat in categories:
                    dummy_col_name = f"{col_name}_{cat}"
                    if dummy_col_name in training_columns:
                        new_df[dummy_col_name] = 1 if new_df.loc[0, col_name] == cat else 0

        new_df_reindexed = new_df.reindex(columns=training_columns, fill_value=0)
        
        # Handle NaNs
        new_df_reindexed = new_df_reindexed.fillna(0)
        
        risk_score = model.decision_function(new_df_reindexed)[0]
        ai_flag = model.predict(new_df_reindexed)[0]

        # --- Risk Logic ---
        reasons = []
        is_high_risk = False
        
        if not claim_dict['policy_valid']:
            reasons.append("Policy was not active on incident date")
            is_high_risk = True
        if (new_df.loc[0, 'days_since_start_to_incident'] < 60) and claim_dict['policy_valid']:
            reasons.append("Early Claim (incident < 60 days from policy start)")
        if claim_dict['insured_value'] > 0 and claim_dict['claim_amount'] > claim_dict['insured_value']:
            reasons.append("Claim exceeds Insured Value")
            is_high_risk = True
        if not claim_dict['documents_provided']:
            reasons.append("Missing supporting documents")
        if claim_dict['claim_amount'] > settings.amount_threshold:
            reasons.append(f"Amount ({claim_dict['claim_amount']:,}) > threshold (₹{settings.amount_threshold:,})")
        if claim_dict['claims_in_past_year'] >= settings.frequency_threshold:
            reasons.append(f"Prior Claims ({claim_dict['claims_in_past_year']}) >= threshold ({settings.frequency_threshold})")
        if claim_dict['policyholder_age'] < settings.age_threshold:
            reasons.append(f"Age ({claim_dict['policyholder_age']}) < threshold ({settings.age_threshold})")
        if ai_flag == -1:
            reasons.append("AI Anomaly")

        if not reasons:
            risk_level = "Low"
            reasoning_str = "Passes all checks."
        else:
            reasoning_str = " | ".join(reasons)
            risk_level = 'High' if is_high_risk or len(reasons) >= 2 else 'Medium'
        
        return {
            **claim_dict,
            "risk_level": risk_level,
            "reasoning": reasoning_str,
            "risk_score": float(risk_score),
            "ai_flag": int(ai_flag)
        }
    except Exception as e:
        print(f"Error in /adjudicate_single: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}

@app.post("/settle_claim")
async def settle_claim(payload: SettlementPayload, user: dict = Depends(get_current_user)):
    if not user: raise HTTPException(status_code=401, detail="Not authenticated")
    print("="*30)
    print(f"✅ [AUDIT LOG] Claim '{payload.claim_id}' approved for 'Settlement on the Spot'.")
    print(f"✅ [AUDIT LOG] Settlement Amount: ₹{payload.settlement_amount:,.2f}")
    print(f"✅ [AUDIT LOG] Analyst: {user.get('email', 'Unknown')}")
    print(f"✅ [AUDIT LOG] Timestamp: {datetime.datetime.now().isoformat()}")
    print("="*30)
    
    try:
        case_ref = db.collection('cases').document(str(payload.claim_id))
        case_ref.update({
            'status': 'Settled',
            'settled_by': user.get('email'),
            'settled_at': datetime.datetime.now(datetime.timezone.utc),
            'settlement_amount': payload.settlement_amount
        })
    except Exception as e:
        print(f"Error updating case in Firestore: {e}")
        # Don't fail the request, just log the error
    
    return {"status": "success", "message": f"Claim {payload.claim_id} has been settled."}

# --- (NEW) CASE MANAGEMENT ENDPOINTS ---

@app.post("/flag_claim")
async def flag_claim(payload: FlagClaimPayload, user: dict = Depends(get_current_user)):
    """Creates a new 'case' in the Firestore database."""
    if not user: raise HTTPException(status_code=401, detail="Not authenticated")
    if not db:
        raise HTTPException(status_code=500, detail="Database not initialized")
        
    try:
        claim_id = payload.claim.get('claim_id', f"C-{random.randint(1000,9999)}")
        
        case_ref = db.collection('cases').document(str(claim_id))
        
        case_data = {
            'status': 'Open',
            'flagged_by': user.get('email'),
            'flagged_at': datetime.datetime.now(datetime.timezone.utc),
            'user_id': user.get('uid'),
            'claim_details': payload.claim,
            'reasoning': payload.reasoning,
            'risk_level': payload.risk_level,
            'notes': []
        }
        
        case_ref.set(case_data, merge=True) 
        
        return {"status": "success", "case_id": claim_id}
    except Exception as e:
        print(f"Error flagging claim: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/get_cases")
async def get_cases(user: dict = Depends(get_current_user)):
    """Gets all open cases from Firestore."""
    if not user: raise HTTPException(status_code=401, detail="Not authenticated")
    if not db:
        raise HTTPException(status_code=500, detail="Database not initialized")
        
    try:
        cases_ref = db.collection('cases').where('status', '==', 'Open')
        cases = []
        for doc in cases_ref.stream():
            case_data = doc.to_dict()
            case_data['id'] = doc.id # Use 'id' for the frontend
            cases.append(case_data)
            
        return {"cases": cases}
    except Exception as e:
        print(f"Error getting cases: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# --- (NEW) IMAGE ANALYSIS ENDPOINT ---

@app.post("/analyze_image")
async def analyze_image(file: UploadFile = File(...), user: dict = Depends(get_current_user)):
    """
    Receives an image, runs it through a Vision AI model,
    and returns the top 5 detected labels.
    """
    if not user: raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        # 1. Read the image file from the upload
        contents = await file.read()
        
        # (FIXED) Convert to "RGB" to handle PNGs with transparency
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # 2. Process the image for the AI
        inputs = image_feature_extractor(images=image, return_tensors="pt")
        
        # 3. Get predictions
        with torch.no_grad(): # Run without calculating gradients (faster)
            outputs = image_model(**inputs)
        
        logits = outputs.logits
        
        # 4. Get the top 5 predictions
        top5_probs, top5_indices = torch.topk(logits, 5)
        
        labels = []
        for i in range(top5_indices.shape[1]):
            label_index = top5_indices[0, i].item()
            label = image_model.config.id2label[label_index]
            labels.append(label)
            
        print(f"Image Analysis Complete. Top Labels: {labels}")

        # 5. Return the human-readable labels
        return {"labels": labels}

    except Exception as e:
        print(f"Error analyzing image: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)