import streamlit as st
from sleep_quality_predict import predict_sleep_quality, generate_tips

st.set_page_config(page_title="Sleep Quality Predictor")
st.title("😴 Sleep Quality Predictor")
st.write("Enter your daily habits and predict your sleep quality.")

sleep_duration = st.number_input("Sleep Duration (hours)", 0.0, 12.0, 7.0, 0.5)
exercise_minutes = st.number_input("Exercise Duration (minutes)", 0, 300, 20)
screen_time = st.number_input("Screen Time Before Bed (minutes)", 0, 600, 60)
caffeine = st.selectbox("Caffeine Intake", ["None", "Low", "Moderate", "High"])
stress = st.slider("Stress Level", 0, 10, 5)
interruptions = st.radio("Sleep Interruptions?", ["No", "Yes"])

if st.button("Predict Sleep Quality"):
    st.info("Predicting...")
    user_data = {
        "sleep_duration": sleep_duration,
        "exercise_minutes": exercise_minutes,
        "screen_time": screen_time,
        "caffeine_intake": caffeine,
        "stress_level": stress,
        "interruptions": interruptions,
    }
    try:
        result = predict_sleep_quality(user_data)
        tips = generate_tips(user_data)
        st.success(f"🛌 Predicted Sleep Quality: {result}")
        st.subheader("💡 Suggestions")
        for tip in tips:
            st.write("-", tip)
    except Exception as e:
        st.error(f"Prediction error: {e}")
