/**
 * Script principal pour l'interface du Système de Détection de Défauts de Bouteilles
 * Personne 4 - Interface Utilisateur
 */

// Attendre que le DOM soit complètement chargé
document.addEventListener('DOMContentLoaded', function() {
    // Initialiser les composants d'interface qui sont présents sur toutes les pages
    initializeCommonComponents();
    
    // Initialiser les composants spécifiques à chaque page
    const currentPath = window.location.pathname;
    
    if (currentPath === '/' || currentPath.includes('index')) {
        initializeDashboard();
    } else if (currentPath.includes('settings')) {
        initializeSettings();
    } else if (currentPath.includes('history')) {
        initializeHistory();
    } else if (currentPath.includes('calibration')) {
        initializeCalibration();
    }
    
    // Journaliser le chargement de la page
    console.log('Interface initialisée - Page: ' + currentPath);
});
// Gestion des boutons de détection
document.getElementById('capture-reference').addEventListener('click', function() {
    fetch('/capture_reference', { method: 'POST' })
        .then(response => response.json())
        .then(data => {
            if (data.status === 'success') {
                updateReferenceStatus(true);
                showAlert('success', data.message);
            } else {
                showAlert('error', data.message);
            }
        });
});

document.getElementById('upload-reference').addEventListener('click', function() {
    // Implémentez l'upload de fichier ici
});

document.getElementById('start-detection').addEventListener('click', function() {
    fetch('/start_detection', { method: 'POST' })
        .then(response => response.json())
        .then(data => {
            showAlert(data.status, data.message);
        });
});

document.getElementById('stop-detection').addEventListener('click', function() {
    fetch('/stop_detection', { method: 'POST' })
        .then(response => response.json())
        .then(data => {
            showAlert(data.status, data.message);
        });
});

// Mettre à jour l'état de la référence
function updateReferenceStatus(hasReference) {
    const statusElement = document.getElementById('reference-status');
    const startButton = document.getElementById('start-detection');
    
    if (hasReference) {
        statusElement.innerHTML = '<span class="status-active">Référence chargée</span>';
        startButton.disabled = false;
    } else {
        statusElement.innerHTML = '<span class="status-inactive">Aucune référence</span>';
        startButton.disabled = true;
    }
}

// Vérifier périodiquement l'état de la détection
function checkDetectionStatus() {
    fetch('/get_detection_status')
        .then(response => response.json())
        .then(data => {
            updateReferenceStatus(data.has_reference);
        });
}

setInterval(checkDetectionStatus, 5000);
/**
 * Initialise les composants communs à toutes les pages
 */
function initializeCommonComponents() {
    // Ajouter la date actuelle dans le pied de page
    const footer = document.querySelector('.main-footer');
    if (footer) {
        const currentYear = new Date().getFullYear();
        footer.innerHTML = footer.innerHTML.replace('{{ now.year }}', currentYear);
    }
    
    // Gérer les messages d'alerte
    const alerts = document.querySelectorAll('.alert');
    alerts.forEach(alert => {
        // Ajouter un bouton de fermeture
        const closeButton = document.createElement('button');
        closeButton.className = 'alert-close';
        closeButton.innerHTML = '&times;';
        closeButton.setAttribute('aria-label', 'Fermer');
        
        closeButton.addEventListener('click', function() {
            alert.style.display = 'none';
        });
        
        alert.appendChild(closeButton);
        
        // Faire disparaître les alertes automatiquement après 5 secondes
        // sauf pour les alertes d'erreur
        if (!alert.classList.contains('alert-danger')) {
            setTimeout(() => {
                alert.style.opacity = '0';
                setTimeout(() => {
                    alert.style.display = 'none';
                }, 500);
            }, 5000);
        }
    });
}

/**
 * Initialise les fonctionnalités spécifiques au tableau de bord
 */
function initializeDashboard() {
    // Éléments de l'interface
    const startCameraBtn = document.getElementById('startCameraBtn');
    const stopCameraBtn = document.getElementById('stopCameraBtn');
    const captureReferenceBtn = document.getElementById('captureReferenceBtn');
    const startDetectionBtn = document.getElementById('startDetectionBtn');
    const stopDetectionBtn = document.getElementById('stopDetectionBtn');
    const videoFeed = document.getElementById('videoFeed');
    const cameraStatus = document.getElementById('cameraStatus');
    const detectionStatus = document.getElementById('detectionStatus');
    const referenceImage = document.getElementById('referenceImage');
    const bottleCount = document.getElementById('bottleCount');
    const defectCount = document.getElementById('defectCount');
    const defectRate = document.getElementById('defectRate');
    const lastDetectionResult = document.getElementById('lastDetectionResult');
    
    // Variables d'état
    let isCameraActive = false;
    let isDetectionActive = false;
    let totalBottles = 0;
    let totalDefects = 0;
    let statsInterval = null;
    
    // Si aucun de ces éléments n'existe, c'est que nous ne sommes pas sur la page du dashboard
    if (!startCameraBtn || !stopCameraBtn) return;
    
    // Fonction pour démarrer la caméra
    startCameraBtn.addEventListener('click', function() {
        fetch('/start_camera', {
            method: 'POST'
        })
        .then(response => response.json())
        .then(data => {
            if (data.status === 'success') {
                videoFeed.src = '/video_feed';
                cameraStatus.textContent = 'Caméra active';
                cameraStatus.className = 'camera-status active';
                startCameraBtn.disabled = true;
                stopCameraBtn.disabled = false;
                captureReferenceBtn.disabled = false;
                isCameraActive = true;
            } else {
                showNotification('Erreur', data.message, 'error');
            }
        })
        .catch(error => {
            console.error('Erreur:', error);
            showNotification('Erreur', 'Erreur de communication avec le serveur', 'error');
        });
    });
    
    // Fonction pour arrêter la caméra
    stopCameraBtn.addEventListener('click', function() {
        fetch('/stop_camera', {
            method: 'POST'
        })
        .then(response => response.json())
        .then(data => {
            if (data.status === 'success') {
                // Réinitialiser l'affichage vidéo
                const defaultImagePath = videoFeed.getAttribute('data-default') || '/static/img/camera-placeholder.jpg';
                videoFeed.src = defaultImagePath;
                
                // Mettre à jour l'interface
                cameraStatus.textContent = 'Caméra inactive';
                cameraStatus.className = 'camera-status';
                startCameraBtn.disabled = false;
                stopCameraBtn.disabled = true;
                captureReferenceBtn.disabled = true;
                
                // Si la détection est active, l'arrêter aussi
                if (isDetectionActive) {
                    stopDetection();
                }
                
                isCameraActive = false;
            } else {
                showNotification('Erreur', data.message, 'error');
            }
        })
        .catch(error => {
            console.error('Erreur:', error);
            showNotification('Erreur', 'Erreur de communication avec le serveur', 'error');
        });
    });
    
    // Fonction pour capturer une image de référence
    captureReferenceBtn.addEventListener('click', function() {
        if (!isCameraActive) {
            showNotification('Attention', 'La caméra doit être active pour capturer une image de référence', 'warning');
            return;
        }
        
        fetch('/capture_reference', {
            method: 'POST'
        })
        .then(response => response.json())
        .then(data => {
            if (data.status === 'success') {
                // Utiliser un timestamp pour éviter le cache du navigateur
                const timestamp = new Date().getTime();
                const imagePath = `/static/reference_images/${data.filename}?t=${timestamp}`;
                
                // Mettre à jour l'interface
                referenceImage.src = imagePath;
                document.querySelector('.reference-status').textContent = 'Référence définie';
                startDetectionBtn.disabled = false;
                
                showNotification('Succès', 'Image de référence capturée avec succès', 'success');
            } else {
                showNotification('Erreur', data.message, 'error');
            }
        })
        .catch(error => {
            console.error('Erreur:', error);
            showNotification('Erreur', 'Erreur de communication avec le serveur', 'error');
        });
    });
    
    // Fonction pour démarrer la détection
    startDetectionBtn.addEventListener('click', function() {
        if (!isCameraActive) {
            showNotification('Attention', 'La caméra doit être active pour démarrer la détection', 'warning');
            return;
        }
        
        fetch('/start_detection', {
            method: 'POST'
        })
        .then(response => response.json())
        .then(data => {
            if (data.status === 'success') {
                // Mettre à jour l'interface
                detectionStatus.textContent = 'Détection active';
                detectionStatus.className = 'status-badge active';
                startDetectionBtn.disabled = true;
                stopDetectionBtn.disabled = false;
                isDetectionActive = true;
                
                // Démarrer la mise à jour périodique des statistiques
                startStatsUpdate();
                
                showNotification('Succès', 'Détection démarrée', 'success');
            } else {
                showNotification('Erreur', data.message, 'error');
            }
        })
        .catch(error => {
            console.error('Erreur:', error);
            showNotification('Erreur', 'Erreur de communication avec le serveur', 'error');
        });
    });
    
    // Fonction pour arrêter la détection
    stopDetectionBtn.addEventListener('click', function() {
        stopDetection();
    });
    
    // Fonction pour arrêter la détection (interne)
    function stopDetection() {
        fetch('/stop_detection', {
            method: 'POST'
        })
        .then(response => response.json())
        .then(data => {
            if (data.status === 'success') {
                // Mettre à jour l'interface
                detectionStatus.textContent = 'Détection inactive';
                detectionStatus.className = 'status-badge inactive';
                startDetectionBtn.disabled = false;
                stopDetectionBtn.disabled = true;
                isDetectionActive = false;
                
                // Arrêter la mise à jour périodique des statistiques
                stopStatsUpdate();
                
                showNotification('Info', 'Détection arrêtée', 'info');
            } else {
                showNotification('Erreur', data.message, 'error');
            }
        })
        .catch(error => {
            console.error('Erreur:', error);
            showNotification('Erreur', 'Erreur de communication avec le serveur', 'error');
        });
    }
    
    // Fonctions pour la mise à jour des statistiques
    function startStatsUpdate() {
        // Réinitialiser les compteurs pour une nouvelle session
        totalBottles = 0;
        totalDefects = 0;
        updateStats();
        
        // Mise à jour toutes les 2 secondes
        statsInterval = setInterval(updateStats, 2000);
    }
    
    function stopStatsUpdate() {
        clearInterval(statsInterval);
    }
    
    function updateStats() {
        // Incrémenter le nombre de bouteilles
        totalBottles++;
        
        // Simuler la détection de défauts (environ 10% de défauts)
        const hasDefect = Math.random() < 0.1;
        if (hasDefect) {
            totalDefects++;
            
            // Mettre à jour la dernière détection
            const defectTypes = ['SCRATCH', 'CRACK', 'BUBBLE', 'DEFORMATION', 'CONTAMINATION', 'COLOR_DEFECT'];
            const defectType = defectTypes[Math.floor(Math.random() * defectTypes.length)];
            const confidenceScore = (Math.random() * 0.5 + 0.5).toFixed(2); // Entre 0.5 et 1.0
            
            lastDetectionResult.innerHTML = `
                <div class="detection-alert">
                    <div class="alert-icon fail"><i class="fas fa-times-circle"></i></div>
                    <div class="alert-content">
                        <div class="alert-title">ÉCHEC</div>
                        <div class="alert-details">
                            <div>Type: ${defectType}</div>
                            <div>Confiance: ${confidenceScore}</div>
                            <div>Horodatage: ${new Date().toLocaleTimeString()}</div>
                        </div>
                    </div>
                </div>
            `;
        } else {
            // Mettre à jour la dernière détection comme réussie
            lastDetectionResult.innerHTML = `
                <div class="detection-alert">
                    <div class="alert-icon pass"><i class="fas fa-check-circle"></i></div>
                    <div class="alert-content">
                        <div class="alert-title">RÉUSSITE</div>
                        <div class="alert-details">
                            <div>Qualité: ${(Math.random() * 0.2 + 0.8).toFixed(2)}</div>
                            <div>Horodatage: ${new Date().toLocaleTimeString()}</div>
                        </div>
                    </div>
                </div>
            `;
        }
        
        // Mettre à jour les compteurs
        bottleCount.textContent = totalBottles;
        defectCount.textContent = totalDefects;
        const rate = totalBottles > 0 ? ((totalDefects / totalBottles) * 100).toFixed(1) : '0.0';
        defectRate.textContent = `${rate}%`;
    }
}

/**
 * Initialise les fonctionnalités spécifiques à la page des paramètres
 */
function initializeSettings() {
    // Récupérer tous les sliders avec leurs valeurs
    const sliders = document.querySelectorAll('.range-slider');
    
    sliders.forEach(slider => {
        const valueDisplay = document.getElementById(slider.id + '_value');
        
        if (valueDisplay) {
            // Initialiser l'affichage
            valueDisplay.textContent = slider.value;
            
            // Mettre à jour lors du changement
            slider.addEventListener('input', function() {
                valueDisplay.textContent = this.value;
            });
        }
    });
    
    // Gérer les boutons de résolution prédéfinie
    const resolutionButtons = document.querySelectorAll('.preset-buttons .btn');
    const widthInput = document.getElementById('resolution_width');
    const heightInput = document.getElementById('resolution_height');
    
    if (resolutionButtons.length && widthInput && heightInput) {
        resolutionButtons.forEach(button => {
            button.addEventListener('click', function() {
                const width = this.getAttribute('data-width');
                const height = this.getAttribute('data-height');
                
                widthInput.value = width;
                heightInput.value = height;
            });
        });
    }
    
    // Confirmer avant de réinitialiser les paramètres
    const resetButton = document.querySelector('button[type="reset"]');
    
    if (resetButton) {
        resetButton.addEventListener('click', function(e) {
            if (!confirm('Êtes-vous sûr de vouloir réinitialiser tous les paramètres aux valeurs par défaut?')) {
                e.preventDefault();
            }
        });
    }
}

/**
 * Initialise les fonctionnalités spécifiques à la page d'historique
 */
function initializeHistory() {
    // Recherche et filtrage
    const searchInput = document.getElementById('searchInput');
    const filterType = document.getElementById('filterType');
    const defectCards = document.querySelectorAll('.defect-card');
    
    if (!searchInput || !filterType || !defectCards.length) return;
    
    function filterDefects() {
        const searchTerm = searchInput.value.toLowerCase();
        const filterValue = filterType.value;
        
        defectCards.forEach(card => {
            const date = card.querySelector('.defect-date').textContent.toLowerCase();
            const type = card.querySelector('.defect-type').textContent.toLowerCase();
            
            const matchesSearch = date.includes(searchTerm);
            const matchesFilter = filterValue === 'all' || type.includes(filterValue.toLowerCase());
            
            if (matchesSearch && matchesFilter) {
                card.style.display = 'block';
            } else {
                card.style.display = 'none';
            }
        });
    }
    
    searchInput.addEventListener('input', filterDefects);
    filterType.addEventListener('change', filterDefects);
    
    // Modal pour les détails
    const modal = document.getElementById('defectModal');
    const detailsButtons = document.querySelectorAll('.view-details-btn');
    const closeModal = document.querySelector('.close-modal');
    
    if (modal && detailsButtons.length && closeModal) {
        detailsButtons.forEach(button => {
            button.addEventListener('click', function() {
                const filename = this.getAttribute('data-filename');
                const card = this.closest('.defect-card');
                const date = card.querySelector('.defect-date').textContent;
                
                // Mettre à jour les infos du modal
                document.getElementById('modalImage').src = card.querySelector('img').src;
                document.getElementById('modalDate').textContent = date;
                
                // Afficher le modal
                modal.style.display = 'block';
            });
        });
        
        // Fermer le modal
        closeModal.addEventListener('click', function() {
            modal.style.display = 'none';
        });
        
        window.addEventListener('click', function(event) {
            if (event.target === modal) {
                modal.style.display = 'none';
            }
        });
    }
}

/**
 * Initialise les fonctionnalités spécifiques à la page de calibration
 */
function initializeCalibration() {
    // Éléments de l'interface
    const startCalibrationCameraBtn = document.getElementById('startCalibrationCameraBtn');
    const stopCalibrationCameraBtn = document.getElementById('stopCalibrationCameraBtn');
    const captureCalibrationBtn = document.getElementById('captureCalibrationBtn');
    const startCalibrationBtn = document.getElementById('startCalibrationBtn');
    const testCalibrationBtn = document.getElementById('testCalibrationBtn');
    const calibrationVideo = document.getElementById('calibrationVideo');
    
    if (!startCalibrationCameraBtn || !calibrationVideo) return;
    
    // Démarrer la caméra
    startCalibrationCameraBtn.addEventListener('click', function() {
        // Utiliser la même route que la page principale
        calibrationVideo.src = '/video_feed';
        document.getElementById('calibrationStatus').textContent = 'Caméra active';
        document.getElementById('calibrationStatus').className = 'camera-status active';
        startCalibrationCameraBtn.disabled = true;
        stopCalibrationCameraBtn.disabled = false;
        captureCalibrationBtn.disabled = false;
    });
    
    // Arrêter la caméra
    stopCalibrationCameraBtn.addEventListener('click', function() {
        calibrationVideo.src = calibrationVideo.getAttribute('data-default') || '/static/img/camera-placeholder.jpg';
        document.getElementById('calibrationStatus').textContent = 'Caméra inactive';
        document.getElementById('calibrationStatus').className = 'camera-status';
        startCalibrationCameraBtn.disabled = false;
        stopCalibrationCameraBtn.disabled = true;
        captureCalibrationBtn.disabled = true;
    });
}

/**
 * Affiche une notification à l'utilisateur
 * @param {string} title - Titre de la notification
 * @param {string} message - Message de la notification
 * @param {string} type - Type de notification (success, error, warning, info)
 */
function showNotification(title, message, type = 'info') {
    // Créer l'élément de notification
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    
    // Ajouter le contenu
    notification.innerHTML = `
        <div class="notification-header">
            <h4>${title}</h4>
            <button class="notification-close">&times;</button>
        </div>
        <div class="notification-body">
            <p>${message}</p>
        </div>
    `;
    
    // Ajouter au conteneur de notifications ou au body
    let container = document.querySelector('.notification-container');
    
    if (!container) {
        container = document.createElement('div');
        container.className = 'notification-container';
        document.body.appendChild(container);
    }
    
    container.appendChild(notification);
    
    // Ajouter le gestionnaire pour fermer
    const closeButton = notification.querySelector('.notification-close');
    closeButton.addEventListener('click', function() {
        notification.classList.add('notification-hide');
        setTimeout(() => {
            notification.remove();
        }, 300);
    });
    
    // Faire disparaître automatiquement après 5 secondes
    // sauf pour les erreurs
    if (type !== 'error') {
        setTimeout(() => {
            notification.classList.add('notification-hide');
            setTimeout(() => {
                notification.remove();
            }, 300);
        }, 5000);
    }
}