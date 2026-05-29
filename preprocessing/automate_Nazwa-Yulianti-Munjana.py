"""
Automate Preprocessing - Nazwa Yulianti Munjana
================================================
Script otomatisasi preprocessing Titanic Dataset.
Mengkonversi langkah-langkah eksperimen notebook menjadi pipeline otomatis.

Dataset: Titanic Dataset (Seaborn/Kaggle)
Task: Binary Classification (Survived: 0/1)

Tahapan Preprocessing:
1. Load Data
2. Exploratory Data Analysis (ringkasan)
3. Handle Missing Values
4. Drop Irrelevant Columns
5. Encode Categorical Features
6. Handle Outliers (IQR Method)
7. Normalize/Standardize Features
8. Save Preprocessed Data
"""

import pandas as pd
import numpy as np
import os
import warnings

from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings('ignore')


# ============================================================
# 1. LOAD DATA
# ============================================================
def load_data(filepath):
    """
    Memuat dataset dari file CSV.
    
    Parameters:
        filepath (str): Path ke file CSV dataset
        
    Returns:
        pd.DataFrame: DataFrame yang dimuat dari CSV
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File tidak ditemukan: {filepath}")
    
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset berhasil dimuat dari: {filepath}")
    print(f"[INFO] Jumlah baris: {df.shape[0]}, Jumlah kolom: {df.shape[1]}")
    return df


# ============================================================
# 2. EXPLORATORY DATA ANALYSIS (Ringkasan)
# ============================================================
def explore_data(df):
    """
    Melakukan eksplorasi data dasar dan menampilkan informasi penting.
    
    Parameters:
        df (pd.DataFrame): DataFrame yang akan dieksplorasi
        
    Returns:
        dict: Dictionary berisi ringkasan EDA
    """
    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    
    # Info dataset
    print(f"\n--- Shape Dataset ---")
    print(f"Baris: {df.shape[0]}, Kolom: {df.shape[1]}")
    
    # Tipe data
    print(f"\n--- Tipe Data ---")
    print(df.dtypes)
    
    # Statistik deskriptif
    print(f"\n--- Statistik Deskriptif ---")
    print(df.describe())
    
    # Missing values
    missing = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df)) * 100
    missing_info = pd.DataFrame({
        'Missing Count': missing,
        'Missing Percentage (%)': missing_pct.round(2)
    })
    print(f"\n--- Missing Values ---")
    print(missing_info[missing_info['Missing Count'] > 0])
    
    # Duplikat
    duplicates = df.duplicated().sum()
    print(f"\n--- Duplikat ---")
    print(f"Jumlah baris duplikat: {duplicates}")
    
    # Distribusi target variable
    if 'survived' in df.columns:
        print(f"\n--- Distribusi Target (survived) ---")
        print(df['survived'].value_counts())
        print(f"Persentase survived=1: {(df['survived'].mean()*100):.2f}%")
    
    eda_summary = {
        'shape': df.shape,
        'missing_values': missing[missing > 0].to_dict(),
        'duplicates': duplicates,
        'dtypes': df.dtypes.value_counts().to_dict()
    }
    
    return eda_summary


# ============================================================
# 3. HANDLE MISSING VALUES
# ============================================================
def handle_missing_values(df):
    """
    Menangani missing values pada dataset.
    
    Strategi:
    - age: Diisi dengan median (karena distribusi skewed)
    - embarked: Diisi dengan modus (nilai paling sering)
    - embark_town: Diisi dengan modus
    - deck: Drop kolom (terlalu banyak missing > 77%)
    
    Parameters:
        df (pd.DataFrame): DataFrame dengan missing values
        
    Returns:
        pd.DataFrame: DataFrame setelah penanganan missing values
    """
    df = df.copy()
    
    print("\n" + "=" * 60)
    print("HANDLE MISSING VALUES")
    print("=" * 60)
    
    # age -> isi dengan median
    if 'age' in df.columns:
        median_age = df['age'].median()
        missing_age = df['age'].isnull().sum()
        df['age'] = df['age'].fillna(median_age)
        print(f"[INFO] 'age': {missing_age} missing values diisi dengan median ({median_age})")
    
    # embarked -> isi dengan modus
    if 'embarked' in df.columns:
        mode_embarked = df['embarked'].mode()[0]
        missing_embarked = df['embarked'].isnull().sum()
        df['embarked'] = df['embarked'].fillna(mode_embarked)
        print(f"[INFO] 'embarked': {missing_embarked} missing values diisi dengan modus ('{mode_embarked}')")
    
    # embark_town -> isi dengan modus
    if 'embark_town' in df.columns:
        mode_embark_town = df['embark_town'].mode()[0]
        missing_embark_town = df['embark_town'].isnull().sum()
        df['embark_town'] = df['embark_town'].fillna(mode_embark_town)
        print(f"[INFO] 'embark_town': {missing_embark_town} missing values diisi dengan modus ('{mode_embark_town}')")
    
    # deck -> drop kolom (terlalu banyak missing values)
    if 'deck' in df.columns:
        missing_deck = df['deck'].isnull().sum()
        missing_pct = (missing_deck / len(df)) * 100
        df.drop(columns=['deck'], inplace=True)
        print(f"[INFO] 'deck': Kolom dihapus ({missing_deck} missing, {missing_pct:.1f}%)")
    
    # Verifikasi
    remaining_missing = df.isnull().sum().sum()
    print(f"\n[INFO] Total missing values tersisa: {remaining_missing}")
    
    return df


# ============================================================
# 4. DROP IRRELEVANT COLUMNS
# ============================================================
def drop_irrelevant_columns(df):
    """
    Menghapus kolom yang tidak relevan untuk pemodelan.
    
    Kolom yang dihapus:
    - alive: Redundan dengan 'survived'
    - who: Redundan, informasi sudah ada di 'sex' dan 'age'
    - class: Redundan dengan 'pclass'
    - embark_town: Redundan dengan 'embarked'
    - adult_male: Redundan dengan 'sex' dan 'age'
    
    Parameters:
        df (pd.DataFrame): DataFrame input
        
    Returns:
        pd.DataFrame: DataFrame setelah kolom tidak relevan dihapus
    """
    df = df.copy()
    
    print("\n" + "=" * 60)
    print("DROP IRRELEVANT COLUMNS")
    print("=" * 60)
    
    cols_to_drop = ['alive', 'who', 'class', 'embark_town', 'adult_male']
    existing_cols = [col for col in cols_to_drop if col in df.columns]
    
    if existing_cols:
        df.drop(columns=existing_cols, inplace=True)
        print(f"[INFO] Kolom dihapus: {existing_cols}")
    
    print(f"[INFO] Kolom tersisa ({len(df.columns)}): {list(df.columns)}")
    
    return df


# ============================================================
# 5. ENCODE CATEGORICAL FEATURES
# ============================================================
def encode_categorical(df):
    """
    Melakukan encoding pada fitur kategorikal.
    
    Strategi:
    - sex: Label Encoding (binary: male=1, female=0)
    - embarked: One-Hot Encoding (3 kategori: C, Q, S)
    
    Parameters:
        df (pd.DataFrame): DataFrame dengan fitur kategorikal
        
    Returns:
        pd.DataFrame: DataFrame setelah encoding
    """
    df = df.copy()
    
    print("\n" + "=" * 60)
    print("ENCODE CATEGORICAL FEATURES")
    print("=" * 60)
    
    # sex -> Label Encoding
    if 'sex' in df.columns:
        le = LabelEncoder()
        df['sex'] = le.fit_transform(df['sex'])
        print(f"[INFO] 'sex': Label Encoding diterapkan {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    # embarked -> One-Hot Encoding
    if 'embarked' in df.columns:
        embarked_dummies = pd.get_dummies(df['embarked'], prefix='embarked', dtype=int)
        df = pd.concat([df.drop(columns=['embarked']), embarked_dummies], axis=1)
        print(f"[INFO] 'embarked': One-Hot Encoding diterapkan -> {list(embarked_dummies.columns)}")
    
    # alone -> konversi boolean ke int
    if 'alone' in df.columns:
        df['alone'] = df['alone'].astype(int)
        print(f"[INFO] 'alone': Konversi boolean ke integer (True=1, False=0)")
    
    print(f"[INFO] Kolom setelah encoding ({len(df.columns)}): {list(df.columns)}")
    
    return df


# ============================================================
# 6. HANDLE OUTLIERS (IQR Method)
# ============================================================
def handle_outliers(df):
    """
    Mendeteksi dan menangani outlier menggunakan metode IQR.
    
    Outlier di-cap (clipping) ke batas Q1 - 1.5*IQR dan Q3 + 1.5*IQR.
    Diterapkan pada kolom numerik: age, fare, sibsp, parch.
    
    Parameters:
        df (pd.DataFrame): DataFrame input
        
    Returns:
        pd.DataFrame: DataFrame setelah outlier ditangani
    """
    df = df.copy()
    
    print("\n" + "=" * 60)
    print("HANDLE OUTLIERS (IQR Method)")
    print("=" * 60)
    
    numerical_cols = ['age', 'fare', 'sibsp', 'parch']
    existing_num_cols = [col for col in numerical_cols if col in df.columns]
    
    for col in existing_num_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers_before = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        
        # Clipping outliers
        df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
        
        print(f"[INFO] '{col}': {outliers_before} outlier(s) di-clip "
              f"[{lower_bound:.2f}, {upper_bound:.2f}]")
    
    return df


# ============================================================
# 7. NORMALIZE/STANDARDIZE FEATURES
# ============================================================
def normalize_features(df):
    """
    Melakukan normalisasi/standarisasi fitur numerik menggunakan StandardScaler.
    
    Kolom target (survived) tidak di-normalize.
    
    Parameters:
        df (pd.DataFrame): DataFrame input
        
    Returns:
        pd.DataFrame: DataFrame setelah normalisasi
    """
    df = df.copy()
    
    print("\n" + "=" * 60)
    print("NORMALIZE FEATURES (StandardScaler)")
    print("=" * 60)
    
    # Pisahkan target variable
    target_col = 'survived'
    feature_cols = [col for col in df.columns if col != target_col]
    
    # Identifikasi kolom numerik yang perlu dinormalisasi
    numerical_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    
    scaler = StandardScaler()
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    
    print(f"[INFO] StandardScaler diterapkan pada: {numerical_cols}")
    print(f"[INFO] Shape akhir: {df.shape}")
    
    return df


# ============================================================
# 8. FULL PREPROCESSING PIPELINE
# ============================================================
def preprocess(input_path, output_path):
    """
    Pipeline preprocessing lengkap yang menjalankan semua tahapan secara berurutan.
    
    Tahapan:
    1. Load data
    2. Explore data (EDA ringkasan)
    3. Handle missing values
    4. Drop irrelevant columns
    5. Encode categorical features
    6. Handle outliers
    7. Normalize features
    8. Save preprocessed data
    
    Parameters:
        input_path (str): Path ke file CSV dataset mentah
        output_path (str): Path untuk menyimpan dataset yang sudah dipreprocess
        
    Returns:
        pd.DataFrame: DataFrame yang sudah dipreprocess dan siap untuk pelatihan
    """
    print("=" * 60)
    print("PREPROCESSING PIPELINE - Titanic Dataset")
    print("Nama: Nazwa Yulianti Munjana")
    print("=" * 60)
    
    # Step 1: Load Data
    df = load_data(input_path)
    
    # Step 2: EDA
    eda_summary = explore_data(df)
    
    # Step 3: Handle Missing Values
    df = handle_missing_values(df)
    
    # Step 4: Drop Irrelevant Columns
    df = drop_irrelevant_columns(df)
    
    # Step 5: Encode Categorical Features
    df = encode_categorical(df)
    
    # Step 6: Handle Outliers
    df = handle_outliers(df)
    
    # Step 7: Normalize Features
    df = normalize_features(df)
    
    # Step 8: Save Preprocessed Data
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print("\n" + "=" * 60)
    print("PREPROCESSING SELESAI")
    print("=" * 60)
    print(f"[INFO] Data preprocessed disimpan ke: {output_path}")
    print(f"[INFO] Shape akhir: {df.shape}")
    print(f"[INFO] Kolom: {list(df.columns)}")
    print(f"[INFO] Missing values: {df.isnull().sum().sum()}")
    
    return df


# ============================================================
# MAIN EXECUTION
# ============================================================
if __name__ == "__main__":
    # Path relatif dari lokasi script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    
    input_path = os.path.join(project_dir, "titanic_raw", "titanic.csv")
    output_path = os.path.join(script_dir, "titanic_preprocessing", "titanic_preprocessed.csv")
    
    # Jalankan pipeline preprocessing
    df_preprocessed = preprocess(input_path, output_path)
    
    # Tampilkan preview hasil
    print("\n--- Preview Data Preprocessed (5 baris pertama) ---")
    print(df_preprocessed.head())
