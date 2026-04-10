import cv2
import mediapipe as mp
import numpy as np

def main():
    # Inicializar MediaPipe Face Mesh y utilidades de dibujo
    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    
    # Configuración de Face Mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(0)

    # --- VARIABLES DE ESTADO Y CONTADOR ---
    distractions_count = 0
    was_distracted = False
    # --------------------------------------

    if not cap.isOpened():
        print("Error: No se pudo abrir la cámara.")
        return

    print("¡Sistema Activo con Malla Facial! Presiona 'q' para salir.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        is_distracted = False
        status_text = "ENFOCADO"
        color = (0, 255, 0) # Verde

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # 1. DIBUJAR LA MALLA FACIAL (Siempre visible)
                # Dibujar la teselación (puntos finos)
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )
                # Dibujar los contornos (ojos, labios, silueta)
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style()
                )

                # 2. LÓGICA DE DETECCIÓN (Ratios)
                nose = face_landmarks.landmark[1]
                left_eye = face_landmarks.landmark[33]
                right_eye = face_landmarks.landmark[263]
                forehead = face_landmarks.landmark[10]
                chin = face_landmarks.landmark[152]

                ratio_x = (nose.x - left_eye.x) / (right_eye.x - left_eye.x)
                ratio_y = (nose.y - forehead.y) / (chin.y - forehead.y)

                if ratio_x < 0.35 or ratio_x > 0.65 or ratio_y < 0.35 or ratio_y > 0.75:
                    is_distracted = True
                    status_text = "DISTRAIDO"
                    color = (0, 0, 255) # Rojo

        # --- LÓGICA DEL CONTADOR ---
        if was_distracted and not is_distracted:
            distractions_count += 1
        was_distracted = is_distracted
        # ---------------------------

        # --- INTERFAZ EN PANTALLA (HUD) ---
        cv2.rectangle(frame, (400, 10), (630, 60), (0, 0, 0), -1)
        cv2.putText(frame, f"DISTRACCIONES: {distractions_count}", (410, 45), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"ESTADO: {status_text}", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        # ----------------------------------

        cv2.imshow('No te desconcentres', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    face_mesh.close()
    cv2.destroyAllWindows()
    print(f"Sesión terminada. Total de distracciones: {distractions_count}")

if __name__ == "__main__":
    main()
