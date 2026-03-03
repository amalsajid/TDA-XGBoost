import pandas as pd
df = pd.read_csv('/content/NFLX.csv') #Load data
#df.head()


df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int) #UP/DOWN check
df.dropna(inplace=True)


df['Return'] = df['Close'].pct_change() #feature engineering
df['MA5'] = df['Close'].rolling(5).mean()
df['MA10'] = df['Close'].rolling(10).mean()
df['Volatility'] = df['Return'].rolling(5).std()
df.dropna(inplace=True)

X = df[['Open', 'High', 'Low', 'Close', 'Volume', 'MA5', 'MA10', 'Volatility']]
y = df['Target']


#---------Scale and fit data -------------
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#---------XGB model defining------
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

xgb_model = XGBClassifier(
    n_estimators=200, #number of trees in ensemble
    learning_rate=0.05,
    max_depth=5, #of each decisiontree
    subsample=0.8, #uses 80% data randomly pertree
    colsample_bytree=0.8, #uses 80% features pertree
    random_state=42
)
xgb_model.fit(X_train_scaled, y_train)

y_pred = xgb_model.predict(X_test_scaled)

print("Base XGBoost Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_pred))



import gudhi as gd
import numpy as np

def tda_features(prices, window_size=20):
    tda_feats = []
    for i in range(window_size, len(prices)):
        window = prices[i-window_size:i]
        rips = gd.RipsComplex(points=np.array([[j, p] for j, p in enumerate(window)]), max_edge_length=2.0)
        simplex_tree = rips.create_simplex_tree(max_dimension=2)
        diag = simplex_tree.persistence()
        ph0 = [b[1][1] - b[1][0] if b[1][1] != float('inf') else 0 for b in diag if b[0] == 0]
        ph1 = [b[1][1] - b[1][0] if b[1][1] != float('inf') else 0 for b in diag if b[0] == 1]
        tda_feats.append([
            np.mean(ph0) if len(ph0) else 0,
            np.mean(ph1) if len(ph1) else 0,
            len(ph0), len(ph1)
        ])
    return np.array(tda_feats)

tda_feat = tda_features(df['Close'].values)
tda_df = pd.DataFrame(tda_feat, columns=['PH0_mean', 'PH1_mean', 'PH0_count', 'PH1_count'])
tda_df.index = df.index[-len(tda_df):]

df_tda = pd.concat([df.iloc[-len(tda_df):].reset_index(drop=True), tda_df.reset_index(drop=True)], axis=1)



from sklearn.model_selection import GridSearchCV

X_tda = df_tda[['Open', 'High', 'Low', 'Close', 'Volume', 'MA5', 'MA10', 'Volatility',
                'PH0_mean', 'PH1_mean', 'PH0_count', 'PH1_count']]
y_tda = df_tda['Target']

X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(X_tda, y_tda, test_size=0.2, shuffle=False)
X_train_t = scaler.fit_transform(X_train_t)
X_test_t = scaler.transform(X_test_t)

param_grid = {
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'n_estimators': [100, 200, 300],
}

grid = GridSearchCV(XGBClassifier(random_state=42), param_grid, scoring='accuracy', cv=3, verbose=1)
grid.fit(X_train_t, y_train_t)

best_model = grid.best_estimator_
y_pred_t = best_model.predict(X_test_t)

print("XGBoost + TDA Accuracy:", accuracy_score(y_test_t, y_pred_t))
print(classification_report(y_test_t, y_pred_t))
print("ROC-AUC:", roc_auc_score(y_test_t, y_pred_t))


import pandas as pd

comparison = pd.DataFrame({
    'Model': ['XGBoost', 'XGBoost + TDA'],
    'Accuracy': [accuracy_score(y_test, y_pred), accuracy_score(y_test_t, y_pred_t)],
    'ROC-AUC': [roc_auc_score(y_test, y_pred), roc_auc_score(y_test_t, y_pred_t)]
})
print(comparison)


#--------prediction-------
import numpy as np

def label_text(label_int):
    return "Up 🔼" if int(label_int) == 1 else "Down 🔽"

baseline_next_feat = X_test_scaled[-1:].copy()
baseline_pred = xgb_model.predict(baseline_next_feat)[0]
baseline_prob_up = xgb_model.predict_proba(baseline_next_feat)[0, 1]

last_date_baseline = df['Date'].iloc[-1] if 'Date' in df.columns else df.index[-1]
print(f"[Baseline XGBoost] Next move after {last_date_baseline}: {label_text(baseline_pred)} "
      f"(P[Up]={baseline_prob_up:.3f})")


tda_next_feat = X_test_t[-1:].copy()
tda_pred = best_model.predict(tda_next_feat)[0]
tda_prob_up = best_model.predict_proba(tda_next_feat)[0, 1]

last_date_tda = df_tda['Date'].iloc[-1] if 'Date' in df_tda.columns else df_tda.index[-1]
print(f"[XGBoost + TDA]   Next move after {last_date_tda}: {label_text(tda_pred)} "
      f"(P[Up]={tda_prob_up:.3f})")


