import streamlit as st
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score




st.set_page_config(
    page_title="IPL Winning Team Predictor",
    page_icon="🏏",
    layout="wide"
)


st.title("🏏 IPL Winning Team Prediction System")

st.write("Predict IPL winning team using Machine Learning")




data = pd.read_csv("matches.csv")

data = data.dropna()




X = data.drop("winner", axis=1)

y = data["winner"]




encoders = {}

for col in X.columns:

    encoder = LabelEncoder()

    X[col] = encoder.fit_transform(
        X[col]
    )

    encoders[col] = encoder


target_encoder = LabelEncoder()

y = target_encoder.fit_transform(
    y
)




X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.20,
    random_state=42

)




model = RandomForestClassifier(

    n_estimators=200,
    random_state=42

)




model.fit(

    X_train,
    y_train

)




pred = model.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    pred
)


st.sidebar.header(
    "Model Accuracy"
)

st.sidebar.success(
    f"{round(accuracy*100,2)} %"
)




st.subheader(
    "Enter Match Details"
)


team1 = st.selectbox(
    "Select Team 1",
    encoders['team1'].classes_
)


team2 = st.selectbox(
    "Select Team 2",
    encoders['team2'].classes_
)


toss_winner = st.selectbox(
    "Toss Winner",
    encoders['toss_winner'].classes_
)


toss_decision = st.selectbox(
    "Toss Decision",
    encoders['toss_decision'].classes_
)


venue = st.selectbox(
    "Venue",
    encoders['venue'].classes_
)




if st.button("Predict Winner"):


    input_data = [[

        encoders['team1'].transform(
            [team1]
        )[0],


        encoders['team2'].transform(
            [team2]
        )[0],


        encoders['toss_winner'].transform(
            [toss_winner]
        )[0],


        encoders['toss_decision'].transform(
            [toss_decision]
        )[0],


        encoders['venue'].transform(
            [venue]
        )[0]

    ]]


    prediction = model.predict(
        input_data
    )


    winner = target_encoder.inverse_transform(
        prediction
    )


    probabilities = model.predict_proba(
        input_data
    )


    st.success(
        f"🏆 Predicted Winner: {winner[0]}"
    )


    st.subheader(
        "Winning Probability"
    )


    for team, probability in zip(

        target_encoder.classes_,
        probabilities[0]

    ):

        st.write(

            f"{team} : {round(probability*100,2)} %"

        )
