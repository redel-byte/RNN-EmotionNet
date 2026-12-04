from sklearn.metrics import ConfusionMatrixDisplay
from rnn_emotionnet.config import ARTIFACT_FIG_PATH
from rnn_emotionnet.helper import save_plot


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