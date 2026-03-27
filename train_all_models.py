import os
import pickle
import pandas as pd
import nltk

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

# ==============================
# NLTK Setup
# ==============================
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    tokens = nltk.word_tokenize(text)
    # Remove punctuation, stopwords, and noise words
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word.isalpha() and word not in stop_words and word not in ["please", "kindly", "asap"]
    ]
    return " ".join(tokens)

# ==============================
# Load dataset
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "complaints.csv")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

if 'message' not in df.columns or 'label' not in df.columns:
    raise ValueError("Dataset must contain 'message' and 'label' columns")

# Map numeric labels to text
df['label'] = df['label'].map({0: "Low", 1: "Medium", 2: "High"})

print("Label distribution:\n", df['label'].value_counts())

print("Cleaning text...")
df['cleaned'] = df['message'].apply(clean_text)

# ==============================
# Split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

# ==============================
# Vectorization
# ==============================
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),  # unigrams + bigrams
    min_df=2
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ==============================
# Models
# ==============================
models = {
    "Logistic Regression": LogisticRegression(max_iter=300, class_weight='balanced'),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight='balanced'),
    "SVM": SVC(probability=True, class_weight='balanced'),
    "XGBoost": XGBClassifier(eval_metric='mlogloss')
}

results = []

# ==============================
# Train + Evaluate
# ==============================
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    results.append((name, acc))

# ==============================
# Comparison Table
# ==============================
print("\n=== Model Comparison ===")
results_df = pd.DataFrame(results, columns=["Model", "Accuracy"])
print(results_df.sort_values(by="Accuracy", ascending=False))

# ==============================
# Save best model
# ==============================
best_model_name = max(results, key=lambda x: x[1])[0]
best_model = models[best_model_name]

MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

with open(os.path.join(MODEL_DIR, "best_model.pkl"), "wb") as f:
    pickle.dump(best_model, f)

with open(os.path.join(MODEL_DIR, "vectorizer.pkl"), "wb") as f:
    pickle.dump(vectorizer, f)

print(f"\n✅ Best model saved: {best_model_name}")