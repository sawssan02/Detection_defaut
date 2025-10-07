from flask import Flask, render_template, Response, request, jsonify, redirect, url_for
import cv2
import os
import time
import json
from datetime import datetime
import numpy as np

from werkzeug.utils import secure_filename

# Extensions de fichiers autorisées
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'gif'}

def allowed_file(filename):
    """Vérifie si l'extension du fichier est autorisée"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
# Import des modules des autres tâches
try:
    from camera_setup import CameraManager
    from image_preprocessing import ImagePreprocessor
    from detect_defaut import ReferenceComparator
except ImportError:
    print("Erreur: Modules nécessaires non trouvés.")
    print("Assurez-vous que les modules sont présents dans le dossier 'modules'.")

# Initialisation de l'application Flask
app = Flask(__name__)

# Configuration
app.config['UPLOAD_FOLDER'] = 'data/reference_images'
app.config['DEFECT_FOLDER'] = 'data/defects'
app.config['CALIBRATION_FOLDER'] = 'data/calibration'

# Créer les dossiers s'ils n'existent pas
for folder in [app.config['UPLOAD_FOLDER'], app.config['DEFECT_FOLDER'], app.config['CALIBRATION_FOLDER']]:
    os.makedirs(folder, exist_ok=True)

# Variables globales
camera_manager = None
image_processor = None
defect_detector = None
is_camera_active = False
is_detection_active = False
reference_image = None
current_settings = {
    'threshold': 30,
    'min_defect_area': 100,
    'max_defect_area': 10000,
    'camera_id': 0,
    'resolution': (640, 480)
}

# Charger les paramètres depuis un fichier s'il existe
def load_settings():
    global current_settings
    try:
        if os.path.exists('data/settings.json'):
            with open('data/settings.json', 'r') as f:
                current_settings = json.load(f)
            print("Paramètres chargés")
    except Exception as e:
        print(f"Erreur lors du chargement des paramètres: {str(e)}")

# Sauvegarder les paramètres
def save_settings():
    try:
        with open('data/settings.json', 'w') as f:
            json.dump(current_settings, f)
        print("Paramètres sauvegardés")
    except Exception as e:
        print(f"Erreur lors de la sauvegarde des paramètres: {str(e)}")

# Initialiser les composants
def initialize_components():
    global camera_manager, image_processor, defect_detector
    
    try:
        # Initialiser le gestionnaire de caméra
        camera_manager = CameraManager(
            camera_id=current_settings['camera_id'], 
            resolution=current_settings['resolution']
        )
        
        # Initialiser le préprocesseur d'images
        image_processor = ImagePreprocessor()
        
        # Initialiser le détecteur de défauts
        defect_detector = ReferenceComparator()
        defect_detector.subtraction_threshold = current_settings['threshold']
        defect_detector.min_defect_area = current_settings['min_defect_area']
        defect_detector.max_defect_area = current_settings['max_defect_area']
        
        print("Composants initialisés avec succès")
        return True
    except Exception as e:
        print(f"Erreur lors de l'initialisation des composants: {str(e)}")
        return False

# Charger une image de référence
def load_reference_image(filename):
    global reference_image, defect_detector
    
    try:
        # Chemin complet de l'image
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        # Vérifier si le fichier existe
        if not os.path.exists(image_path):
            return False
        
        # Charger l'image
        reference_image = cv2.imread(image_path)
        
        # La passer au détecteur de défauts
        if defect_detector:
            success = defect_detector.load_reference_image(image_path)
            return success
        
        return False
    except Exception as e:
        print(f"Erreur lors du chargement de l'image de référence: {str(e)}")
        return False

# Fonction pour générer le flux vidéo
def generate_frames():
    global is_camera_active, camera_manager, defect_detector, is_detection_active
    
    if not camera_manager or not camera_manager.initialize_camera():
        print("Erreur: Impossible d'initialiser la caméra")
        return
    
    is_camera_active = True
    
    while is_camera_active:
        # Capturer une image
        frame = camera_manager.capture_single_frame()
        
        if frame is None:
            print("Erreur: Impossible de capturer une image")
            break
        
        # Si la détection est active et qu'une référence est disponible
        if is_detection_active and defect_detector.reference_image is not None:
            # Détecter les défauts
            detection_results = defect_detector.compare_with_reference(frame)
            
            # Évaluer la qualité
            quality_results = defect_detector.evaluate_quality(detection_results)
            
            # Utiliser l'image avec les défauts visualisés
            frame = detection_results['defect_image']
            
            # Ajouter des informations sur l'image
            h, w = frame.shape[:2]
            info_height = 40
            info_panel = np.zeros((info_height, w, 3), dtype=np.uint8)
            frame = np.vstack([frame, info_panel])
            
            # Afficher le résultat de la détection
            decision_color = (0, 255, 0) if quality_results['decision'] == "PASS" else (0, 0, 255)
            cv2.putText(
                frame, 
                f"Décision: {quality_results['decision']} | Score: {quality_results['quality_score']:.2f}", 
                (10, h + 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, 
                decision_color, 
                2
            )
            
            # Sauvegarder automatiquement les images avec défauts
            if quality_results['decision'] == "FAIL":
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                defect_path = os.path.join(app.config['DEFECT_FOLDER'], f"defect_{timestamp}.jpg")
                viz_path = os.path.join(app.config['DEFECT_FOLDER'], f"defect_{timestamp}_viz.jpg")
                cv2.imwrite(defect_path, frame)
                cv2.imwrite(viz_path, detection_results.get('defect_image', frame))
        
        # Convertir pour le streaming
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
            
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        
        time.sleep(0.01)
    
    camera_manager.release()
    print("Flux vidéo arrêté")

@app.route('/')
def index():
    now = datetime.now()
    return render_template('index.html', 
                         now=now,
                         defect_detector=defect_detector)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_camera', methods=['POST'])
def start_camera():
    global is_camera_active
    
    if not is_camera_active:
        # Initialiser les composants si ce n'est pas déjà fait
        if not camera_manager:
            initialize_components()
        
        # Démarrer le flux dans un thread séparé
        from threading import Thread
        Thread(target=generate_frames).start()
        is_camera_active = True
        
    return jsonify({'status': 'success', 'message': 'Caméra démarrée'})

@app.route('/upload_reference', methods=['POST'])
def upload_reference():
    if 'file' not in request.files:
        return jsonify({'status': 'error', 'message': 'Aucun fichier sélectionné'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'status': 'error', 'message': 'Aucun fichier sélectionné'})
    
    if file and allowed_file(file.filename):
        # Sécurisez le nom du fichier
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        # Créez le dossier s'il n'existe pas
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        file.save(filepath)
        
        # Charger l'image comme référence
        success = defect_detector.load_reference_image(filepath)
        
        if success:
            return jsonify({
                'status': 'success', 
                'message': 'Image de référence chargée',
                'filename': filename
            })
        else:
            return jsonify({'status': 'error', 'message': 'Échec du chargement de la référence'})
    
    return jsonify({'status': 'error', 'message': 'Type de fichier non autorisé'})

@app.route('/stop_camera', methods=['POST'])
def stop_camera():
    global is_camera_active
    is_camera_active = False
    return jsonify({'status': 'success', 'message': 'Caméra arrêtée'})

@app.route('/capture_reference', methods=['POST'])
def capture_reference():
    try:
        if not camera_manager:
            return jsonify({'status': 'error', 'message': 'Camera non initialisée'}), 500

        # Capture de l'image
        frame = camera_manager.capture_single_frame()
        if frame is None:
            return jsonify({'status': 'error', 'message': 'Échec de la capture'}), 500

        # Sauvegarde de l'image
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        ref_path = os.path.join(app.config['UPLOAD_FOLDER'], f"reference_{timestamp}.jpg")
        cv2.imwrite(ref_path, frame)
        print(f"Image sauvegardée à: {ref_path}")  # Log de débogage

        # Mise à jour de la référence
        defect_detector.reference_image = frame
        defect_detector.reference_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        defect_detector.reference_gray = cv2.GaussianBlur(defect_detector.reference_gray, (5, 5), 0)

        return jsonify({
            'status': 'success',
            'message': 'Référence capturée avec succès',
            'filename': f"reference_{timestamp}.jpg"
        })

    except Exception as e:
        print(f"Erreur dans capture_reference: {str(e)}")  # Log d'erreur détaillé
        return jsonify({'status': 'error', 'message': str(e)}), 500
    
@app.route('/start_detection', methods=['POST'])
def start_detection():
    global is_detection_active
    
    if defect_detector.reference_image is None:
        return jsonify({'status': 'error', 'message': 'Aucune image de référence disponible'})
    
    is_detection_active = True
    return jsonify({'status': 'success', 'message': 'Détection démarrée'})

@app.route('/stop_detection', methods=['POST'])
def stop_detection():
    global is_detection_active
    is_detection_active = False
    return jsonify({'status': 'success', 'message': 'Détection arrêtée'})

@app.route('/get_detection_status', methods=['GET'])
def get_detection_status():
    return jsonify({
        'is_active': is_detection_active,
        'has_reference': defect_detector.reference_image is not None
    })

@app.route('/settings', methods=['GET', 'POST'])
def settings():
    global current_settings
    now = datetime.now()  # Ajouter la date actuelle
    
    if request.method == 'POST':
        # Mettre à jour les paramètres
        try:
            current_settings['threshold'] = int(request.form.get('threshold', 30))
            current_settings['min_defect_area'] = int(request.form.get('min_defect_area', 100))
            current_settings['max_defect_area'] = int(request.form.get('max_defect_area', 10000))
            current_settings['camera_id'] = int(request.form.get('camera_id', 0))
            
            width = int(request.form.get('resolution_width', 640))
            height = int(request.form.get('resolution_height', 480))
            current_settings['resolution'] = (width, height)
            
            # Sauvegarder les paramètres
            save_settings()
            
            # Réinitialiser les composants avec les nouveaux paramètres
            if defect_detector:
                defect_detector.subtraction_threshold = current_settings['threshold']
                defect_detector.min_defect_area = current_settings['min_defect_area']
                defect_detector.max_defect_area = current_settings['max_defect_area']
            
            # Redirection vers la page des paramètres
            return redirect(url_for('settings'))
            
        except Exception as e:
            error_message = f"Erreur lors de la mise à jour des paramètres: {str(e)}"
            return render_template('settings.html', settings=current_settings, error=error_message, now=now)
    
    # Afficher la page des paramètres
    return render_template('settings.html', settings=current_settings, now=now)
@app.route('/update_settings', methods=['POST'])
def update_settings():
    try:
        data = request.get_json()
        
        # Mettre à jour les paramètres du détecteur
        defect_detector.subtraction_threshold = int(data.get('threshold', 30))
        defect_detector.min_defect_area = int(data.get('min_defect_area', 100))
        defect_detector.max_defect_area = int(data.get('max_defect_area', 10000))
        
        # Sauvegarder dans les paramètres globaux
        current_settings['threshold'] = defect_detector.subtraction_threshold
        current_settings['min_defect_area'] = defect_detector.min_defect_area
        current_settings['max_defect_area'] = defect_detector.max_defect_area
        
        save_settings()
        
        return jsonify({'status': 'success', 'message': 'Paramètres mis à jour'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})
@app.route('/history')
def history():
    now = datetime.now()  # Ajouter la date actuelle
    
    # Récupérer la liste des images de défauts
    defect_images = []
    if os.path.exists(app.config['DEFECT_FOLDER']):
        for filename in os.listdir(app.config['DEFECT_FOLDER']):
            if filename.endswith('.jpg') and not filename.endswith('_viz.jpg'):
                # Extraire la date et l'heure du nom de fichier
                try:
                    timestamp_str = filename.split('_')[1].split('.')[0]
                    date_obj = datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                    formatted_date = date_obj.strftime("%d/%m/%Y %H:%M:%S")
                except:
                    formatted_date = "Date inconnue"
                
                defect_images.append({
                    'filename': filename,
                    'path': url_for('static', filename=f'defects/{filename}'),
                    'date': formatted_date
                })
    
    # Trier par date décroissante
    defect_images.sort(key=lambda x: x['filename'], reverse=True)
    
    return render_template('history.html', defect_images=defect_images, now=now)

@app.route('/calibration')
def calibration():
    now = datetime.now()  # Ajouter la date actuelle
    return render_template('calibration.html', now=now)

# Démarrage de l'application
if __name__ == '__main__':
    # Charger les paramètres
    load_settings()
    
    # Initialiser les composants
    initialize_components()
    
    # Démarrer l'application Flask
    app.run(host='0.0.0.0', debug=True)