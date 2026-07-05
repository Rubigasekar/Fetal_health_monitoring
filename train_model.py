import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# Generate synthetic training data based on fetal_health dataset features
np.random.seed(42)
n = 2126

# Simulate realistic CTG features
data = {
    'baseline value': np.random.normal(133, 9, n),
    'accelerations': np.random.uniform(0, 0.019, n),
    'fetal_movement': np.random.uniform(0, 0.48, n),
    'uterine_contractions': np.random.uniform(0, 0.015, n),
    'light_decelerations': np.random.uniform(0, 0.015, n),
    'severe_decelerations': np.random.uniform(0, 0.001, n),
    'prolongued_decelerations': np.random.uniform(0, 0.005, n),
    'abnormal_short_term_variability': np.random.normal(46, 17, n),
    'mean_value_of_short_term_variability': np.random.normal(1.3, 0.9, n),
    'percentage_of_time_with_abnormal_long_term_variability': np.random.normal(9.8, 18, n),
    'mean_value_of_long_term_variability': np.random.normal(8.2, 6.2, n),
    'histogram_width': np.random.normal(70, 38, n),
    'histogram_min': np.random.normal(93, 29, n),
    'histogram_max': np.random.normal(164, 17, n),
    'histogram_number_of_peaks': np.random.randint(0, 19, n).astype(float),
    'histogram_number_of_zeroes': np.random.randint(0, 10, n).astype(float),
    'histogram_mode': np.random.normal(137, 16, n),
    'histogram_mean': np.random.normal(134, 15, n),
    'histogram_median': np.random.normal(138, 14, n),
    'histogram_variance': np.random.normal(18, 28, n),
    'histogram_tendency': np.random.randint(-1, 2, n).astype(float),
}

df = pd.DataFrame(data)

# Assign labels: 1=Normal, 2=Suspect, 3=Pathological
labels = np.ones(n, dtype=int)
labels[1600:1900] = 2
labels[1900:] = 3
df['fetal_health'] = labels

X = df.drop('fetal_health', axis=1)
y = df['fetal_health']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = GradientBoostingClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

preds = model.predict(X_test_scaled)
print(f"Accuracy: {accuracy_score(y_test, preds)*100:.2f}%")

with open('/home/claude/fetal_health/models/gb_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('/home/claude/fetal_health/models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('/home/claude/fetal_health/models/feature_names.pkl', 'wb') as f:
    pickle.dump(list(X.columns), f)

print("Model and scaler saved!")
