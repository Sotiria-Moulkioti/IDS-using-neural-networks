# Δήλωση των απαραίτητων βιβλιοθηκών
import kagglehub
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Dense,
    InputLayer,
    BatchNormalization,
    Conv1D,
    MaxPooling1D,
    Flatten,
    Dropout
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
import tensorflow as tf
import random
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, 
    f1_score, 
    precision_score, 
    recall_score,
    accuracy_score
)

# Σταθεροποιούμε seed για αναπαραγωγιμότητα
SEED = 42
# Ορισμός seed για διάφορες βιβλιοθήκες
np.random.seed(SEED)
# Ορισμός seed για TensorFlow
tf.random.set_seed(SEED)
# Ορισμός seed για random
random.seed(SEED)

# Ορίζουμε το μήκος της ακολουθίας (πόσα προηγούμενα βήματα θα βλέπει το μοντέλο)
SEQUENCE_LEN = 10 
# Παράμετροι εκπαίδευσης
EPOCHS = 20        # Πόσες φορές θα περάσει ολόκληρο το σετ δεδομένων από το μοντέλο
BATCH_SIZE = 40    # Πόσα δείγματα θα επεξεργάζεται το μοντέλο πριν ενημερώσει τα βάρη του
ATTACK = 1         # Ετικέτα (label) για την περίπτωση επίθεσης
NO_ATTACK = 0      # Ετικέτα (label) για την κανονική λειτουργία

filename = "final_dataset.csv"

def create_sequences(X, y, seq_len):
    # Μετατρέπει τα δεδομένα εισόδου σε ακολουθίες
    X_seq, y_seq = [], []

    # Δημιουργία ακολουθιών
    for i in range(len(X) - seq_len):
        # Παίρνουμε μια ομάδα από seq_len συνεχόμενες εγγραφές για το X
        X_seq.append(X[i:i + seq_len])
        # Η αντίστοιχη ετικέτα για το y είναι η επόμενη εγγραφή μετά την ακολουθία
        y_seq.append(y.iloc[i + seq_len])
    # Επιστροφή των ακολουθιών ως numpy arrays
    return np.array(X_seq), np.array(y_seq)

# Δημιουργία νευρωικου δικτύου
def MLP_model(num_features):
    # Αρχιτεκτονική του μοντέλου
    model = Sequential([
        # Input layer, δέχεται τον αριθμό των χαρακτηριστικών
        InputLayer(shape=(num_features,)),
        # Κρυφά επίπεδα με συνάρτηση ενεργοποίησης ReLU
        Dense(128, activation="relu"),
        Dense(64, activation="relu"),
        # https://www.tensorflow.org/api_docs/python/tf/keras/layers/BatchNormalization
        # Επιτάχυνση της εκπαίδευσης και σταθεροποίησης του δικτύου
        BatchNormalization(),
        # Περισσότερα κρυφά επίπεδα για σταδιακή μείωση των διαστάσεων
        # και εξαγωγή σημαντικών χαρακτηριστικών
        Dense(32, activation="relu"),
        Dense(16, activation="relu"),
        Dense(8, activation="relu"),
        Dense(4, activation="relu"),
        Dense(2, activation="relu"),
        # Output layer με συνάρτηση ενεργοποίησης sigmoid για δυαδική ταξινόμηση
        Dense(1, activation="sigmoid")
    ])
    # stochastic gradient descent (default optimiser):
    # https://www.tensorflow.org/tutorials/quickstart/beginner
    # https://www.tensorflow.org/api_docs/python/tf/keras/optimizers/Adam
    # Μεταγλώττιση του μοντέλου με Adam optimizer και binary crossentropy loss
    model.compile(optimizer="adam",
                # binary classification (0/1)
                # https://www.tensorflow.org/api_docs/python/tf/keras/losses/BinaryCrossentropy  
                  loss="binary_crossentropy", 
                  metrics=["accuracy"])
    return model
    
# Δημιουργία νευρωικου δικτύου
def CNN_model(num_features):
    # Αρχιτεκτονική του μοντέλου
    model = Sequential([
        # Input layer, δέχεται τον αριθμό των χαρακτηριστικών σε ένα κανάλι
        InputLayer(shape=(num_features, 1)),
        # Conv1D layer για εξαγωγή χαρακτηριστικών από την ακολουθία, βρίσκοντας τοπικά μοτίβα
        Conv1D(32, kernel_size=2, activation='relu'),
        # Μειώνει τη διάσταση κρατώντας τις πιο σημαντικές πληροφορίες
        MaxPooling1D(pool_size=2),
        # Μετατροπή των δεδομένων από 2D σε 1D για να μπουν στα Dense επίπεδα
        Flatten(),
        Dense(64, activation='relu'),
        # Απενεργοποιεί τυχαία το 50% των νευρώνων
        Dropout(0.5),
        # Output layer με συνάρτηση ενεργοποίησης sigmoid για δυαδική ταξινόμηση
        Dense(1, activation='sigmoid')
    ])
    # Μεταγλώττιση του μοντέλου με Adam optimizer και binary crossentropy loss
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model

def LSTM_model(num_features):
    model = tf.keras.Sequential([
        # Input layer, δέχεται το μήκος της ακολουθίας και τον αριθμό των χαρακτηριστικών
        tf.keras.layers.Input(shape=(SEQUENCE_LEN, num_features)),
        # Επεξεργάζεται τη χρονική εξάρτηση των δεδομένων
        tf.keras.layers.LSTM(64),
        # Κρυφό επίπεδο με συνάρτηση ενεργοποίησης ReLU
        tf.keras.layers.Dense(32, activation="relu"),
        # Απενεργοποιεί τυχαία το 50% των νευρώνων
        tf.keras.layers.Dropout(0.5),
        # Output layer με συνάρτηση ενεργοποίησης sigmoid για δυαδική ταξινόμηση
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])
    # Μεταγλώττιση του μοντέλου με Adam optimizer και binary crossentropy loss
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model
    
def EDA_data(choice):
    # Φόρτωση του αρχικού CSV αρχείου από το Kaggle
    if choice == 1:
        # Λήψη του πρώτου dataset
        path_test1 = Path(kagglehub.dataset_download("advaitnmenon/network-traffic-data-malicious-activity-detection"))
        filename_test1 = path_test1 / "NandakumarMenonAdvait_MT_S2.csv"
    else:
        # Λήψη του δεύτερου dataset
        path_test1 = Path(kagglehub.dataset_download("dnkumars/cybersecurity-intrusion-detection-dataset"))
        filename_test1 = path_test1 / "cybersecurity_intrusion_data.csv"
    # Έλεγχος ποιο dataset φορτώθηκε
    if "NandakumarMenonAdvait_MT_S2.csv" in str(filename_test1):
        df_test1 = pd.read_csv(filename_test1)
        # Προβολή βασικών πληροφοριών (στήλες, τύποι δεδομένων, στατιστικά
        print("Dataset 1 loaded successfully.")
        columns = df_test1.columns.tolist()
        print("Οι κατηγορίες που υπάρχουν στο πρώτο dataset είναι:", columns)
        
        print("Οι πρώτες 5 γραμμές είναι:")
        print(df_test1.head())

        print("Στατιστικά στοιχεία για το πρώτο dataset:")
        print(df_test1.describe())
        
        print("Βασικές πληροφορορίες για το πρώτο dataset:")
        df_test1.info()

        print("Στατιστικά στοιχεία για το πρώτο dataset:")
        print(df_test1.describe())

        # Δημιουργία πλέγματος 2x2 για γραφήματα
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        # Plot 1: Κατανομή της στήλης "bad_packet"
        percentages = (df_test1["bad_packet"].value_counts(normalize=True).mul(100))
        percentages.plot(kind="bar", ax=axes[0, 0])

        for i, v in enumerate(percentages):
            axes[0, 0].text(i, v + 0.01, f"{v:.3f}%", ha="center")
        axes[0, 0].set_title("Κατανομή Bad Packet")
        axes[0, 0].set_xlabel("Bad Packet (0 = No Attack, 1 = Attack)")
        axes[0, 0].set_ylabel("Percentage (%)")

        # Plot 2: Boxplot της στήλης "Time" ανά "bad_packet"
        df_test1.boxplot(column="Time", by="bad_packet", ax=axes[0,1])
        axes[0,1].set_title("Time Distribution ανά Bad Packet")
        axes[0,1].set_xlabel("Bad Packet")
        axes[0,1].set_ylabel("Time")
        plt.suptitle("")  # αφαιρεί το extra title που βάζει το pandas

        # Plot 3: Κατανομή της στήλης "Protocol" (log scale)
        if "Protocol" in df_test1.columns:
            protocol_pct = (df_test1["Protocol"].value_counts(normalize=True).mul(100))

            protocol_pct.plot(kind="bar", ax=axes[1, 0])
            axes[1, 0].set_yscale("log")
            axes[1, 0].set_title("Κατανομή Protocol (%) – log scale")
            axes[1, 0].set_xlabel("Ποσοστό (%) (log)")

            for i, v in enumerate(protocol_pct):
                axes[1, 0].text(i, v, f"{v:.3f}%", ha="center", va="bottom", fontsize=8)
        

        # Έλεγχος για κενές τιμές
        missing_values = df_test1.isnull().sum()
        print("Κενές τιμές ανά στήλη στο πρώτο dataset:")
        print(missing_values)

        if missing_values.sum() == 0:
            print("Δεν υπάρχουν κενές τιμές στο πρώτο dataset.")
        else:
            # Οι στήλες που θα κωδικοποιηθούν
            categorical_cols = ['Source', 'Destination', 'Protocol']

            # Εφαρμογή Label Encoding
            label_encoders = {}
            for col in categorical_cols:
                le = LabelEncoder()
                df_test1[col] = le.fit_transform(df_test1[col])
                label_encoders[col] = le  # save encoders for later use
                df_test1["Source Port"] = df_test1["Source Port"].fillna(-1)
                df_test1["Destination Port"] = df_test1["Destination Port"].fillna(-1)
                df_test1["Source Port"] = df_test1["Source Port"].astype(int)
                df_test1["Destination Port"] = df_test1["Destination Port"].astype(int)
   
         # Plot 4: Heatmap συσχέτισης αριθμητικών χαρακτηριστικών
        numeric_cols = df_test1.select_dtypes(include="number")
        corr = numeric_cols.corr()

        im = axes[1, 1].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        axes[1, 1].set_title("Feature Correlation Heatmap")
        axes[1, 1].set_xticks(range(len(corr.columns)))
        axes[1, 1].set_yticks(range(len(corr.columns)))
        axes[1, 1].set_xticklabels(corr.columns, rotation=90)
        axes[1, 1].set_yticklabels(corr.columns)
        # Προσθήκη τιμών πάνω στο heatmap
        for i in range(len(corr.columns)):
            for j in range(len(corr.columns)):
                axes[1, 1].text( j, i, f"{corr.iloc[i, j]:.2f}",ha="center", va="center", fontsize=8)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show() # Εμφάνιση του διαγράμματος
        
    else:  
        df_test1 = pd.read_csv(filename_test1)
        # Προβολή βασικών πληροφοριών (στήλες, τύποι δεδομένων, στατιστικά)
        print("Dataset 2 loaded successfully.")
        columns = df_test1.columns.tolist()
        print("Οι κατηγορίες που υπάρχουν στο δεύτερο dataset είναι:", columns)
        
        print("Οι πρώτες 5 γραμμές είναι:")
        print(df_test1.head())

        print("Στατιστικά στοιχεία για το δεύτερο dataset:")
        print(df_test1.describe())

        print("Βασικές πληροφορορίες για το δεύτερο dataset:")
        df_test1.info()
        print("Στατιστικά στοιχεία για το δεύτερο dataset:")
        print(df_test1.describe())

        # Δημιουργία πλέγματος 2x2 για γραφήματα
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        # Plot 1: Κατανομή της στήλης "attack_detected"
        percentages = (df_test1["attack_detected"].value_counts(normalize=True).mul(100))
        percentages.plot(kind="bar", ax=axes[0, 0])

        for i, v in enumerate(percentages):
            axes[0, 0].text(i, v + 0.01, f"{v:.3f}%", ha="center")
        axes[0, 0].set_title("Κατανομή attack_detected")
        axes[0, 0].set_xlabel("attack_detected (0 = No Attack, 1 = Attack)")
        axes[0, 0].set_ylabel("Percentage (%)")

        # Βεβαιώνεται ότι το None φαίνεται ως κατηγορία
        df_test1["encryption_used"] = df_test1["encryption_used"].fillna("None")

        # Υπολογισμός ποσοστών
        percent_df = (df_test1.groupby(["encryption_used", "attack_detected"]).size().reset_index(name="count"))

        # Ποσοστό ανά encryption_used   
        percent_df["percentage"] = (percent_df.groupby("encryption_used")["count"].transform(lambda x: 100 * x / x.sum()))

        # Plot 2: Κατανομή "encryption_used" ανά "attack_detected"
        sns.barplot(data=percent_df,x="encryption_used",y="percentage",hue="attack_detected",ax=axes[0,1])

        axes[0,1].set_title("Κατανομή Encryption Used ανά Attack Detected (%)")
        axes[0,1].set_xlabel("Encryption Used")
        axes[0,1].set_ylabel("Ποσοστό (%)")
        axes[0,1].set_ylim(0, 100)

        # Εμφάνιση ποσοστών πάνω στις μπάρες
        for p in axes[0,1].patches:
            height = p.get_height()
            if height > 0:
                axes[0,1].annotate(f'{height:.1f}%',(p.get_x() + p.get_width() / 2., height),ha='center',va='bottom',fontsize=9)

        # Plot 3: Κατανομή "browser_type" σε log scale
        if "browser_type" in df_test1.columns:
            browser_typ = (df_test1["browser_type"].value_counts(normalize=True).mul(100))

            browser_typ.plot(kind="bar", ax=axes[1, 0])
            axes[1, 0].set_yscale("log")
            axes[1, 0].set_title("Κατανομή Browser Type (%) – log scale")
            axes[1, 0].set_xlabel("Ποσοστό (%) (log)")

            for i, v in enumerate(browser_typ):
                axes[1, 0].text(i, v, f"{v:.3f}%", ha="center", va="bottom", fontsize=8)
        

        # Έλεγχος για κενές τιμές
        missing_values = df_test1.isnull().sum()
        print("Κενές τιμές ανά στήλη στο δεύτερο dataset:")
        print(missing_values)

        if missing_values.sum() == 0:
            # Στήλες που θα κωδικοποιηθούν
            categorical_cols = ['protocol_type', 'encryption_used', 'browser_type']

            # Εφαρμογή Label Encoding
            label_encoders = {}
            for col in categorical_cols:
                le = LabelEncoder()
                df_test1[col] = le.fit_transform(df_test1[col].astype(str))  # μετατροπή σε string για ασφάλεια
                label_encoders[col] = le  # αποθήκευση encoder
        else:
            print("Yπάρχουν κενές τιμές στο δεύτερο dataset.")
            # Στήλες που θα κωδικοποιηθούν
            categorical_cols = ['protocol_type', 'encryption_used', 'browser_type']

            # Βεβαιώσου ότι το None φαίνεται ως κατηγορία
            df_test1["encryption_used"] = df_test1["encryption_used"].fillna("None")

            # Εφαρμογή Label Encoding
            label_encoders = {}
            for col in categorical_cols:
                le = LabelEncoder()
                df_test1[col] = le.fit_transform(df_test1[col].astype(str))  # μετατροπή σε string για ασφάλεια
                label_encoders[col] = le  # αποθήκευση encoder

        # Plot 4: Heatmap συσχέτισης αριθμητικών χαρακτηριστικών
        numeric_cols = df_test1.select_dtypes(include="number")
        corr = numeric_cols.corr()

        im = axes[1, 1].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        axes[1, 1].set_title("Feature Correlation Heatmap")
        axes[1, 1].set_xticks(range(len(corr.columns)))
        axes[1, 1].set_yticks(range(len(corr.columns)))
        axes[1, 1].set_xticklabels(corr.columns, rotation=90)
        axes[1, 1].set_yticklabels(corr.columns)

        for i in range(len(corr.columns)):
            for j in range(len(corr.columns)):
                axes[1, 1].text( j, i, f"{corr.iloc[i, j]:.2f}",ha="center", va="center", fontsize=8)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show() # Εμφάνιση του διαγράμματος
        # Αποθήκευση νέου CSV με αριθμητικά values
    print("EDA analysis completed.")
    df_test1.to_csv("final_dataset.csv", index=False)
    print("Νέο CSV με αριθμητικά values δημιουργήθηκε!") 


def Processing_data(neural_network):
    # Φόρτωση του dataset από το CSV αρχείο
    df = pd.read_csv(filename)
    columns = df.columns.tolist()

    # Έλεγχος αν το dataset έχει τη στήλη "session_id"
    if "session_id" in columns:
        # Αφαιρεί τη στήλη session_id, καθώς δεν είναι χρήσιμη για την εκπαίδευση
        df.pop("session_id")
        # Μετατροπή σε κατηγορίες NO_ATTACK/ATTACK αντί για 0/1
        y = df["attack_detected"]
        y = y.apply(lambda x: NO_ATTACK if x == 0 else ATTACK)
         # Τα υπόλοιπα χαρακτηριστικά (features) στο x
        x = df.drop("attack_detected", axis=1)

        # Κανονικοποίηση των χαρακτηριστικών (StandardScaler)
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x)

        # Αν το μοντέλο είναι LSTM, δημιουργούμε sequences
        if neural_network == "LSTM":
            # Δημιουργία ακολουθιών δεδομένων για LSTM
            X_seq, y_seq = create_sequences(x_scaled, y, SEQUENCE_LEN)
            # Διαχωρισμός σε validation set (10%) και υπόλοιπο για train/test
            x_non_validate, x_validate, y_non_validate, y_validate = train_test_split(X_seq, y_seq,random_state=SEED,stratify=y_seq,test_size=0.1)
        
            x_train, x_test, y_train, y_test = train_test_split(x_non_validate, y_non_validate,random_state=SEED,stratify=y_non_validate,test_size=1./8)

            # Αριθμός χαρακτηριστικών
            num_features = X_seq.shape[2]

            return x_train, x_test, y_train, y_test, x_validate, y_validate, num_features
        else:
            # Για MLP ή CNN: διαχωρισμός train,test και validation
            x_non_validate, x_validate, y_non_validate, y_validate = train_test_split(x_scaled, y, random_state=SEED, stratify=y, test_size=0.1)
            x_train, x_test, y_train, y_test = train_test_split(x_non_validate, y_non_validate,random_state=SEED, stratify=y_non_validate, test_size=1./8)

            # Μετατροπή σε TensorFlow tensors
            x_train = tf.convert_to_tensor(x_train, dtype=tf.float32)
            y_train = tf.convert_to_tensor(y_train.values, dtype=tf.float32)
            x_test = tf.convert_to_tensor(x_test, dtype=tf.float32)
            y_test = tf.convert_to_tensor(y_test.values, dtype=tf.float32)
    
            x_val = tf.convert_to_tensor(x_validate, dtype=tf.float32)
            y_val = tf.convert_to_tensor(y_validate.values, dtype=tf.float32)

            # Αριθμός χαρακτηριστικών
            num_features = x.shape[1]
        
            return x_train, x_test, y_train, y_test, x_val, y_val, num_features
    else:    
        y = df["bad_packet"]
        y = y.apply(lambda x: NO_ATTACK if x == 0 else ATTACK)

        x = df.drop("bad_packet", axis=1)
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x)

        if neural_network == "LSTM":
            X_seq, y_seq = create_sequences(x_scaled, y, SEQUENCE_LEN)
            x_non_validate, x_validate, y_non_validate, y_validate = train_test_split(X_seq, y_seq,random_state=SEED,stratify=y_seq,test_size=0.1)
        
            x_train, x_test, y_train, y_test = train_test_split(x_non_validate, y_non_validate,random_state=SEED,stratify=y_non_validate,test_size=1./8)
            num_features=num_features = X_seq.shape[2]
            return x_train, x_test, y_train, y_test, x_validate, y_validate, num_features
        else:   
            x_non_validate, x_validate, y_non_validate, y_validate = train_test_split(x_scaled, y, random_state=SEED, stratify=y, test_size=0.1)
            x_train, x_test, y_train, y_test = train_test_split(x_non_validate, y_non_validate,random_state=SEED, stratify=y_non_validate, test_size=1./8)
    
            x_train = tf.convert_to_tensor(x_train, dtype=tf.float32)
            y_train = tf.convert_to_tensor(y_train.values, dtype=tf.float32)
            x_test = tf.convert_to_tensor(x_test, dtype=tf.float32)
            y_test = tf.convert_to_tensor(y_test.values, dtype=tf.float32)
    
            x_val = tf.convert_to_tensor(x_validate, dtype=tf.float32)
            y_val = tf.convert_to_tensor(y_validate.values, dtype=tf.float32)

            num_features = x.shape[1]
            return x_train, x_test, y_train, y_test, x_val, y_val, num_features

    

def run_model(neural_network):
    # Προετοιμασία των δεδομένων και διαχωρισμός σε train, test, validation
    x_train, x_test, y_train, y_test, x_val, y_val, num_features = Processing_data(neural_network)

    if neural_network == "CNN":
        # Δημιουργία μοντέλου CNN
        print("Τρέχει το CNN")
        model = CNN_model(num_features)
        history = model.fit(x_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_data=(x_val,y_val))
    elif neural_network == "MLP":
        # Δημιουργία μοντέλου MLP
        print("Τρέχει το MLP")
        model = MLP_model(num_features)
        history = model.fit(x_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_data=(x_val,y_val))
    elif neural_network == "LSTM":
        # Δημιουργία μοντέλου LSTM
        print("Τρέχει το LSTM")
        model = LSTM_model(num_features)
        history = model.fit(x_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_data=(x_val, y_val))
    # Άλλο όνομα νευρωνικού δικτύου-> σφάλμα
    else:
        raise ValueError("Μη έγκυρο όνομα νευρωνικού δικτύου. Επιλέξτε 'MLP', 'CNN' ή 'LSTM'.")

    # Αξιολόγηση του μοντέλου στο test set
    y_pred = model.predict(x_test)
    # Μετατροπή των προβλέψεων σε κατηγορίες (0 ή 1) βάση του κατωφλίου 0.5
    y_pred_classes = (y_pred > 0.5).astype(int)
    # Υπολογισμός του πίνακα σύγχυσης
    cf = confusion_matrix(y_test, y_pred_classes)

    # Υπολογισμός μετρικών απόδοσης
    # Υπολογισμός F1 score
    f1 = f1_score(y_test, y_pred_classes)
    # Υπολογισμός precision
    precision = precision_score(y_test, y_pred_classes)
    # Υπολογισμός recall
    recall = recall_score(y_test, y_pred_classes)
    # Υπολογισμός accuracy
    accuracy = accuracy_score(y_test, y_pred_classes)

    # Εμφανιση της δομης του μοντέλου
    print("Model training completed.")
    # Εκτύπωση αντικειμένου μοντέλου
    print(model)
    # Αναλυτική σύνοψη στρωμάτων & παραμέτρων
    print(model.summary())

    return history, cf, f1, precision, recall, accuracy
    
def main():
    for i in range(1, 3):
        # Εκτελείται η Εξερευνητική Ανάλυση Δεδομένων (EDA) για την τρέχουσα επανάληψη
        EDA_data(i)
        
        # Εκπαίδευση του μοντέλου (MLP) και λήψη ιστορικού & μετρικών
        history, cf, f1, precision, recall, accuracy = run_model("MLP")

        # Εκτύπωση των μετρικών με 4 δεκαδικά ψηφία
        print(f"Precision: {precision:.4}, Recall: {recall:.4},")
        print(f"F1 score: {f1:.4}, Accuracy: {accuracy:.4}")

        # Λήψη του loss και της ακρίβειας από το ιστορικό εκπαίδευσης
        loss = history.history['loss']
        accuracy = history.history['accuracy']

        # Λήψη του validation loss και της validation ακρίβειας
        val_loss = history.history['val_loss']
        val_accuracy = history.history['val_accuracy']

        # Ορισμός του εύρους των εποχών για το διάγραμμα
        epochs = range(1, len(loss) + 1)

        # Δημιουργία διαγράμματος για το Loss & Accuracy
        plt.figure(figsize=(12, 5))
        plt.plot(epochs, loss, label='Training Loss')          # Training Loss
        plt.plot(epochs, accuracy, label='Training Accuracy') # Training Accuracy
        plt.plot(epochs, val_loss, label='Validation Loss')   # Validation Loss
        plt.plot(epochs, val_accuracy, label='Validation Accuracy') # Validation Accuracy
        plt.xlabel('Epochs')       # Άξονας X: Εποχές
        plt.ylabel('Value')        # Άξονας Y: Τιμές μετρικών
        plt.legend()               # Εμφάνιση υπομνήματος
        plt.title('Loss & Accuracy') # Τίτλος διαγράμματος
        plt.show() # Εμφάνιση του διαγράμματος
 
        # Δημιουργία heatmap για τον πίνακα σύγχυσης
        plt.figure(figsize=(2, 2))
        sns.heatmap(cf, annot=True, fmt='d', cmap='Blues') # Δείχνει τους αριθμούς πάνω στο heatmap
        plt.xlabel('Προβλεπόμενη Ετικέτα') # Άξονας X: Προβλεπόμενη Ετικέτα
        plt.ylabel('Πραγματική Ετικέτα')    # Άξονας Y: Πραγματική Ετικέτα
        plt.title('Πίνακας Σύγχυσης')      # Τίτλος διαγράμματος
        plt.show() # Εμφάνιση του διαγράμματος

if __name__ == "__main__":
    main()

