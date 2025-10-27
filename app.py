from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

DATA_FILE = 'train.csv'
IMG_FOLDER = 'static'
DYNAMIC_PLOT = os.path.join(IMG_FOLDER, 'result_plot.png')

def preprocess(df):
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    label_sex = LabelEncoder()
    label_embark = LabelEncoder()
    df['Sex'] = label_sex.fit_transform(df['Sex'])
    df['Embarked'] = label_embark.fit_transform(df['Embarked'])
    return df, label_sex, label_embark

def train_model():
    df = pd.read_csv(DATA_FILE)
    df, label_sex, label_embark = preprocess(df)
    X = df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']]
    y = df['Survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)
    return model, label_sex, label_embark

model, label_sex, label_embark = train_model()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    Pclass = int(request.form['Pclass'])
    Sex = request.form['Sex'].lower()
    Age = float(request.form['Age'])
    SibSp = int(request.form['SibSp'])
    Parch = int(request.form['Parch'])
    Fare = float(request.form['Fare'])
    Embarked = request.form['Embarked'].upper()

    # Use label encoders from training for consistency
    sex_encoded = 1 if Sex == 'male' else 0  # Or use label_sex.transform([Sex])[0]
    embarked_map = {'S':0, 'C':1, 'Q':2}
    embark_encoded = embarked_map.get(Embarked, 0)

    features = [[Pclass, sex_encoded, Age, SibSp, Parch, Fare, embark_encoded]]

    prediction = model.predict(features)[0]
    result = "Survived" if prediction == 1 else "Did not survive"

    # create dynamic plot showing prediction (bar for survived/not)
    plt.figure(figsize=(4,4))
    labels = ['Did not survive', 'Survived']
    values = [0,0]
    values[prediction] = 1
    bars = plt.bar(labels, values, color=['#ef5350', '#66bb6a'])
    plt.ylim(0,1.2)
    plt.title('Your Prediction')
    plt.xlabel('Outcome')
    plt.ylabel('Result')
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.05, int(yval), ha='center', va='bottom')

    plt.savefig(DYNAMIC_PLOT)
    plt.close()

    return render_template('result.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)