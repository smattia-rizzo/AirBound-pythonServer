# Import
import os
import mediapipe as mp
import json


azioni = {
    "mano_aperta": 0,
    "pollice_su": 1

}


# Salvataggio in JSOn
FILENAME = 'dataset.json'

def saveToJson(rilevazioni, valore:int):
    # Carica i dati esistenti o crea una lista vuota
    if os.path.exists(FILENAME):
        with open(FILENAME, 'r') as file:
            data = json.load(file)
    else:
        data = []
    
    rilevazione = {
        "valore": valore,
        "data": rilevazioni
    }

    data.append(rilevazione)
    
    # Salva il file aggiornato
    with open(FILENAME, 'w') as file:
        json.dump(data, file, indent=4)

# Configurazione
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Creo le opzioni di rilevazioni
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='./hand_landmarker.task'),
    running_mode=VisionRunningMode.IMAGE,
    num_hands = 2)

# STEP 3: Load the input image.

# Load the input image from an image file.

with HandLandmarker.create_from_options(options) as landmarker:
    # Il modello è pronto per effettuare le rilevazioni

    for directory, valore in azioni.items():

        files = os.listdir("./" + directory)

        for file in files:
            # Istanzio la immagine
            mp_image = mp.Image.create_from_file("./" + directory + "/" + file)
            risultato = landmarker.detect(mp_image)

            #print(risultato)
            try:
                # Supporto per l'individuazione di due immagini nell'addestramento
                for rilevazione in risultato.hand_landmarks:

                    # 1. Creiamo una lista piatta usando una "list comprehension"
                    # Questo trasforma i 21 oggetti in una lista di 63 numeri: [x0, y0, z0, x1, y1, z1...]
                    punti = []
                    for lm in rilevazione:
                        punti.extend([lm.x, lm.y, lm.z])

                    # Salva su JSON
                    saveToJson(punti, valore=valore)
            except:
                print("Errore generico")


