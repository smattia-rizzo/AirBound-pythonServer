import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
import socket
import json

# Configurazione Rete UDP (Modifica IP e Porta se necessario)
UDP_IP = "127.0.0.1"
UDP_PORT = 5005
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)




# 1. Modello per la rilevazione
MODEL_PATH = "hand_landmarker.task"


# 2. Configura le opzioni usando la nuova architettura Tasks
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,  # Elaborazione sincrona frame-by-frame
    num_hands=1                                  # Numero massimo di mani da tracciare
)

# 3. Inizializza il rilevatore Tasks
detector = vision.HandLandmarker.create_from_options(options)

# Configura la cattura video da webcam
cap = cv2.VideoCapture(0)
print("Rilevamento avviato. Premi 'q' per uscire.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Impossibile leggere dalla webcam.")
        break

    # Specchia l'immagine per un feedback naturale (effetto specchio)
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Converte il frame in RGB (richiesto da MediaPipe Tasks)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Crea l'oggetto proprietario MediaPipe Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Esegui l'inferenza tramite la nuova API
    detection_result = detector.detect(mp_image)

    # Se il modello ha rilevato dei punti di riferimento (landmarks)
    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            
            # Disegna i 21 punti della mano senza usare il vecchio mp_drawing
            for landmark in hand_landmarks:
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (cx, cy), 4, (255, 0, 0), cv2.FILLED)

            # Indici dei punti: 4 = Punta del pollice, 8 = Punta dell'indice
            dito_pollice = hand_landmarks[4]
            dito_indice = hand_landmarks[8]

            # Calcolo geometrico della distanza euclidea tra le dita
            distance = math.sqrt((dito_pollice.x - dito_indice.x)**2 + (dito_pollice.y - dito_indice.y)**2)

            # Soglia per definire il pizzico (regolabile)
            TOLLERANZA_PIZZICO = 0.06
            pizzico = 0

            if distance < TOLLERANZA_PIZZICO:
                
                # Trova il punto medio reale (in pixel) tra le due dita per il feedback visivo
                mid_x = int((dito_pollice.x + dito_indice.x) * w / 2)
                mid_y = int((dito_pollice.y + dito_indice.y) * h / 2)

                # Disegna l'effetto grafico del pizzico avvenuto
                cv2.circle(frame, (mid_x, mid_y), 15, (0, 255, 0), cv2.FILLED)
                cv2.putText(
                    frame, "Pizzico Rilevato", (mid_x + 20, mid_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA
                )
                pizzico = 1

            # Creazione del pacchetto dati
            dati = {
                "x": round(float(dito_indice.x), 3),
                "y": round(float(dito_indice.y), 3),
                "pizzico": int(pizzico) # 1 se pizzica, 0 se aperto
            }

            # Conversione in stringa JSON e invio via UDP
            messaggio = json.dumps(dati).encode('utf-8')
            sock.sendto(messaggio, (UDP_IP, UDP_PORT))
            
            print(f"Inviato: {dati}") # Debug a schermo

                



    # Mostra il flusso video aggiornato
    cv2.imshow('MediaPipe Tasks - Rilevamento Pizzico', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Rilascia le risorse hardware e chiudi il dizionario dei Tasks
cap.release()
cv2.destroyAllWindows()
detector.close()