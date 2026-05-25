import pandas as pd
import joblib

# Load model and preprocessor
model = joblib.load('model.pkl')
preprocessor = joblib.load('preprocessor.pkl')

print("=" * 50)
print("TESTING PREDICTIONS WITH DIFFERENT INPUTS")
print("=" * 50)

# Test Case 1: High Risk Scenario
test_case_1 = pd.DataFrame({
    'Agent_Age': [60],
    'Agent_Rating': [2.0],
    'Weather': ['Rainy'],
    'Traffic': ['Jam'],
    'Vehicle': ['scooter'],
    'Area': ['Rural'],
    'Distance': [5.0]
})

input1_processed = preprocessor.transform(test_case_1)
pred1 = model.predict(input1_processed)[0]
proba1 = model.predict_proba(input1_processed)[0]

print("\n✅ TEST 1: High Risk Scenario")
print(f"   Input: Age=60, Rating=2.0, Weather=Rainy, Traffic=Jam, Vehicle=scooter, Area=Rural, Distance=5.0")
print(f"   Prediction: {'🔴 DELAYED' if pred1 == 1 else '🟢 ON-TIME'}")
print(f"   Confidence: {max(proba1)*100:.2f}%\n")

# Test Case 2: Low Risk Scenario
test_case_2 = pd.DataFrame({
    'Agent_Age': [30],
    'Agent_Rating': [4.8],
    'Weather': ['Sunny'],
    'Traffic': ['Low'],
    'Vehicle': ['car'],
    'Area': ['Urban'],
    'Distance': [1.5]
})

input2_processed = preprocessor.transform(test_case_2)
pred2 = model.predict(input2_processed)[0]
proba2 = model.predict_proba(input2_processed)[0]

print("✅ TEST 2: Low Risk Scenario")
print(f"   Input: Age=30, Rating=4.8, Weather=Sunny, Traffic=Low, Vehicle=car, Area=Urban, Distance=1.5")
print(f"   Prediction: {'🔴 DELAYED' if pred2 == 1 else '🟢 ON-TIME'}")
print(f"   Confidence: {max(proba2)*100:.2f}%\n")

# Test Case 3: Medium Risk Scenario
test_case_3 = pd.DataFrame({
    'Agent_Age': [45],
    'Agent_Rating': [3.5],
    'Weather': ['Cloudy'],
    'Traffic': ['Medium'],
    'Vehicle': ['motorcycle'],
    'Area': ['Metropolitian'],
    'Distance': [3.2]
})

input3_processed = preprocessor.transform(test_case_3)
pred3 = model.predict(input3_processed)[0]
proba3 = model.predict_proba(input3_processed)[0]

print("✅ TEST 3: Medium Risk Scenario")
print(f"   Input: Age=45, Rating=3.5, Weather=Cloudy, Traffic=Medium, Vehicle=motorcycle, Area=Metropolitian, Distance=3.2")
print(f"   Prediction: {'🔴 DELAYED' if pred3 == 1 else '🟢 ON-TIME'}")
print(f"   Confidence: {max(proba3)*100:.2f}%\n")

# Test Case 4: Very Young Agent with Good Rating
test_case_4 = pd.DataFrame({
    'Agent_Age': [22],
    'Agent_Rating': [4.9],
    'Weather': ['Sunny'],
    'Traffic': ['Low'],
    'Vehicle': ['bike'],
    'Area': ['Urban'],
    'Distance': [1.0]
})

input4_processed = preprocessor.transform(test_case_4)
pred4 = model.predict(input4_processed)[0]
proba4 = model.predict_proba(input4_processed)[0]

print("✅ TEST 4: Young Agent with Excellent Rating")
print(f"   Input: Age=22, Rating=4.9, Weather=Sunny, Traffic=Low, Vehicle=bike, Area=Urban, Distance=1.0")
print(f"   Prediction: {'🔴 DELAYED' if pred4 == 1 else '🟢 ON-TIME'}")
print(f"   Confidence: {max(proba4)*100:.2f}%\n")

# Test Case 5: Older Agent with Poor Rating and Bad Conditions
test_case_5 = pd.DataFrame({
    'Agent_Age': [65],
    'Agent_Rating': [1.5],
    'Weather': ['Rainy'],
    'Traffic': ['Jam'],
    'Vehicle': ['scooter'],
    'Area': ['Rural'],
    'Distance': [6.0]
})

input5_processed = preprocessor.transform(test_case_5)
pred5 = model.predict(input5_processed)[0]
proba5 = model.predict_proba(input5_processed)[0]

print("✅ TEST 5: Worst Case Scenario")
print(f"   Input: Age=65, Rating=1.5, Weather=Rainy, Traffic=Jam, Vehicle=scooter, Area=Rural, Distance=6.0")
print(f"   Prediction: {'🔴 DELAYED' if pred5 == 1 else '🟢 ON-TIME'}")
print(f"   Confidence: {max(proba5)*100:.2f}%\n")

print("=" * 50)
print("ALL TESTS COMPLETED SUCCESSFULLY!")
print("=" * 50)
