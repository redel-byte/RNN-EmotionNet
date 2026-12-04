from sklearn.metrics import ConfusionMatrixDisplay
from rnn_emotionnet.config import ARTIFACT_FIG_PATH,EMOTION
from rnn_emotionnet.helper import save_plot
from sklearn.metrics import f1_score, classification_report

def evaluate(y_val,y_val_pred):
    print(classification_report(
        y_val,
        y_val_pred,
        labels=list(EMOTION.keys()),
        target_names=list(EMOTION.values()),
        zero_division=0,
        digits=3,
    ))
    print(f"Validation macro F1: {f1_score(y_val, y_val_pred, average='macro')}\n")

def test(*,model,y_test,x_test):
    test_probabilities = model.predict(x_test, verbose=0)
    y_test_pred = test_probabilities.argmax(axis=1)

    print(classification_report(
        y_test,
        y_test_pred,
        labels=list(EMOTION.keys()),
        target_names=list(EMOTION.values()),
        zero_division=0,
        digits=3,
    ))

def confusionMatrix(*,y_val,y_val_pred,labels_keys,labels_values,file_name):
    ConfusionMatrixDisplay.from_predictions(
        y_val,
        y_val_pred,
        labels=labels_keys,
        display_labels=labels_values,
        cmap="Blues",
        xticks_rotation=45,
    )
    save_plot(ARTIFACT_FIG_PATH / file_name)