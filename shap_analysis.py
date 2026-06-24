import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

# ==========================================
# COLUMN NAMES
# ==========================================

columns = [
    'duration','protocol_type','service','flag','src_bytes',
    'dst_bytes','land','wrong_fragment','urgent','hot',
    'num_failed_logins','logged_in','num_compromised','root_shell',
    'su_attempted','num_root','num_file_creations','num_shells',
    'num_access_files','num_outbound_cmds','is_host_login',
    'is_guest_login','count','srv_count','serror_rate',
    'srv_serror_rate','rerror_rate','srv_rerror_rate',
    'same_srv_rate','diff_srv_rate','srv_diff_host_rate',
    'dst_host_count','dst_host_srv_count',
    'dst_host_same_srv_rate','dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate','dst_host_srv_serror_rate',
    'dst_host_rerror_rate','dst_host_srv_rerror_rate',
    'label','difficulty'
]

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv(
    "dataset/KDDTest+.txt",
    names=columns
)

# ==========================================
# CONVERT LABELS
# ==========================================

df['label'] = df['label'].apply(
    lambda x: 0 if x == 'normal' else 1
)

# ==========================================
# DROP DIFFICULTY
# ==========================================

df.drop(
    'difficulty',
    axis=1,
    inplace=True
)

# ==========================================
# ENCODE CATEGORICAL FEATURES
# ==========================================

categorical_columns = [
    'protocol_type',
    'service',
    'flag'
]

for col in categorical_columns:
    encoder = LabelEncoder()
    df[col] = encoder.fit_transform(df[col])

# ==========================================
# FEATURES
# ==========================================

X = df.drop(
    'label',
    axis=1
)

# ==========================================
# LOAD MODEL
# ==========================================

with open(
    "model/random_forest_model.pkl",
    "rb"
) as file:
    model = pickle.load(file)

print("Model Loaded Successfully!")

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

importance = model.feature_importances_

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importance
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

print("\nTop 10 Features:\n")
print(feature_importance.head(10))

# ==========================================
# TOP 10 BAR CHART
# ==========================================

top10 = feature_importance.head(10)

plt.figure(figsize=(12, 6))

plt.barh(
    top10['Feature'],
    top10['Importance']
)

plt.gca().invert_yaxis()

plt.title(
    'Top 10 Important Features for Intrusion Detection'
)

plt.xlabel(
    'Importance Score'
)

plt.ylabel(
    'Feature'
)

plt.tight_layout()

plt.savefig(
    'feature_importance.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("\nGraph Saved Successfully!")
print("File: feature_importance.png")