import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from preprocessing import load_data, clean_data, scale_features


def train_model():
    # Load and clean data
    df = load_data('data/loan_data.csv')
    df = clean_data(df)

    # Features and target
    X = df[['ApplicantIncome', 'LoanAmount', 'Credit_History']]
    y = df['Loan_Status']

    # Scale features
    X_scaled, scaler = scale_features(X)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # Models
    models = {
        'logistic': LogisticRegression(),
        'rf': RandomForestClassifier(),
        'xgb': XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    }

    # Hyperparameters
    params = {
        'logistic': {'C': [0.1, 1, 10]},
        'rf': {'n_estimators': [50, 100], 'max_depth': [5, 10]},
        'xgb': {'n_estimators': [100], 'max_depth': [3, 5]}
    }

    best_model = None
    best_score = 0

    # Train and tune
    for name in models:
        print(f"Training {name}...")
        grid = GridSearchCV(models[name], params[name], cv=3, scoring='accuracy')
        grid.fit(X_train, y_train)

        print(f"{name} best score:", grid.best_score_)

        if grid.best_score_ > best_score:
            best_score = grid.best_score_
            best_model = grid.best_estimator_

    # Save model
    with open('model.pkl', 'wb') as f:
        pickle.dump((best_model, scaler), f)

    print("\n✅ Best Model Saved!")
    print("Best Score:", best_score)


if __name__ == '__main__':
    train_model()