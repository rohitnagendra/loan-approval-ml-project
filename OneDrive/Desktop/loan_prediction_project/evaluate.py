import pickle
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from preprocessing import load_data, clean_data

def evaluate():
    df = load_data('data/loan_data.csv')
    df = clean_data(df)

    X = df[['ApplicantIncome', 'LoanAmount', 'Credit_History']]
    y = df['Loan_Status']

    with open('model.pkl', 'rb') as f:
        model, scaler = pickle.load(f)

    X_scaled = scaler.transform(X)
    y_pred = model.predict(X_scaled)

    print("Accuracy:", accuracy_score(y, y_pred))
    print("Precision:", precision_score(y, y_pred))
    print("Recall:", recall_score(y, y_pred))
    print("F1 Score:", f1_score(y, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y, y_pred))

if __name__ == '__main__':
    evaluate()