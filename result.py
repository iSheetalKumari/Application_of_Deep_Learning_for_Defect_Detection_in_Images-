import pandas as pd
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score

# Load CSV file
df = pd.read_csv("test_predictions.csv")

# Extract labels
y_true = df["y_true"]
y_pred = df["y_pred"]

# Show results only for one class (example: Class 1)
class_label = 1  # change to 0 or 1 depending on which you want to check

precision = precision_score(y_true, y_pred, pos_label=class_label)
recall = recall_score(y_true, y_pred, pos_label=class_label)
f1 = f1_score(y_true, y_pred, pos_label=class_label)

print(f"Results for Class {class_label}:")
print(f"Precision: {precision:.2f}")
print(f"Recall:    {recall:.2f}")
print(f"F1 Score:  {f1:.2f}")



# ouput of evaluate fele
#     python evaluate.py
# >> C:\Users\win11\Desktop\Tata_Steel\idc_detection>
# Using device: cuda
# Overall Accuracy: 100.00%

# Classification Report:
#               precision    recall  f1-score   support

#      Class 0       1.00      1.00      1.00     40662
#      Class 1       1.00      1.00      1.00     28607

#     accuracy                           1.00     69269
#    macro avg       1.00      1.00      1.00     69269
# weighted avg       1.00      1.00      1.00     69269
