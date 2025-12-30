"""
Melanoma Tespit Sistemi - Main Flask Application
Cilt kanseri tespiti için AI destekli web uygulaması
"""

import os
import logging
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge
from dotenv import load_dotenv

# Kendi modüllerimiz
import sys
from pathlib import Path

# Proje kök dizinini path'e ekle
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.model_handler import get_model_instance, predict_image, MODEL_INFO
from src.core.preprocessor import (
    format_prediction_result,
    create_medical_prompt,
    parse_llm_response
)
from src.llm.services import generate_explanation_for_prediction
from src.utils.file_utils import (
    save_upload_file,
    delete_file_safe,
    cleanup_old_files,
    get_file_info,
    MAX_FILE_SIZE
)

# Environment variables yükle
load_dotenv()

# Dizinleri oluştur (logging'den önce gerekli!)
project_root = Path(__file__).parent.parent.parent
logs_dir = project_root / 'logs'
uploads_dir = project_root / 'uploads'
os.makedirs(logs_dir, exist_ok=True)
os.makedirs(uploads_dir, exist_ok=True)

# Logging ayarları
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(str(logs_dir / 'app.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Flask app - template ve static klasörlerini belirt
project_root = Path(__file__).parent.parent.parent
template_dir = project_root / 'src' / 'web' / 'templates'
static_dir = project_root / 'src' / 'web' / 'static'
app = Flask(__name__, 
            template_folder=str(template_dir),
            static_folder=str(static_dir))

# Konfigürasyon
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE
app.config['UPLOAD_FOLDER'] = str(uploads_dir)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production')

# Upload klasörünü oluştur (zaten yukarıda oluşturuldu)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(413)
@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(e):
    """Dosya boyutu limiti aşıldığında"""
    max_size_mb = MAX_FILE_SIZE / (1024 * 1024)
    return jsonify({
        'success': False,
        'error': f'Dosya boyutu maksimum {max_size_mb:.0f} MB olmalıdır'
    }), 413


@app.errorhandler(404)
def handle_not_found(e):
    """Sayfa bulunamadı"""
    return render_template('404.html'), 404


@app.errorhandler(500)
def handle_server_error(e):
    """Sunucu hatası"""
    logger.error(f"Server error: {e}")
    return jsonify({
        'success': False,
        'error': 'Sunucu hatası oluştu. Lütfen daha sonra tekrar deneyin.'
    }), 500


# ============================================================================
# MAIN PAGES
# ============================================================================

@app.route('/')
def index():
    """Ana sayfa"""
    return render_template('index.html', model_info=MODEL_INFO)


@app.route('/analyze')
def analyze_page():
    """Analiz sayfası"""
    return render_template('analyze.html', model_info=MODEL_INFO)


@app.route('/about')
def about():
    """Hakkında sayfası"""
    return render_template('about.html', model_info=MODEL_INFO)


# Ek: Demo sayfası (navbar ve index bağlantıları için)
@app.route('/demo')
def demo():
    """Demo sayfası"""
    return render_template('demo.html', model_info=MODEL_INFO)


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """
    Sistem sağlık kontrolü
    
    Returns:
        JSON: Sistem durumu
    """
    try:
        model = get_model_instance()
        model_loaded = model.model is not None
    except:
        model_loaded = False
    
    return jsonify({
        'status': 'healthy' if model_loaded else 'degraded',
        'model_loaded': model_loaded,
        'device': str(get_model_instance().device) if model_loaded else 'unknown',
        'version': MODEL_INFO['version'],
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/model_info', methods=['GET'])
def model_info():
    """
    Model bilgileri
    
    Returns:
        JSON: Model detayları
    """
    return jsonify(MODEL_INFO)


@app.route('/api/upload_image', methods=['POST'])
def upload_image():
    """
    Görüntü yükleme endpoint'i
    
    Request:
        file: Multipart form file
        
    Returns:
        JSON: {success, file_id, message} veya hata
    """
    try:
        # Dosya kontrolü
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'error': 'Dosya seçilmedi'
            }), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'Dosya adı boş'
            }), 400
        
        # Dosyayı kaydet
        success, file_path, error_msg = save_upload_file(
            file,
            app.config['UPLOAD_FOLDER']
        )
        
        if not success:
            return jsonify({
                'success': False,
                'error': error_msg
            }), 400
        
        # Dosya ID'si (basename)
        file_id = os.path.basename(file_path)
        
        # Dosya bilgileri
        file_info = get_file_info(file_path)
        
        logger.info(f"✅ Görüntü yüklendi: {file_id} ({file_info['size_mb']:.2f} MB)")
        
        return jsonify({
            'success': True,
            'file_id': file_id,
            'file_size': file_info['size'],
            'file_size_mb': round(file_info['size_mb'], 2),
            'message': 'Görüntü başarıyla yüklendi'
        }), 200
        
    except Exception as e:
        logger.error(f"❌ Upload hatası: {e}")
        return jsonify({
            'success': False,
            'error': f'Yükleme hatası: {str(e)}'
        }), 500


@app.route('/api/analyze', methods=['POST'])
def analyze():
    """
    Görüntü analizi endpoint'i (Model inference + LLM açıklama)
    
    Request JSON:
        {
            "file_id": "abc123.jpg",
            "provider": "gemini",  # optional: openai, claude, gemini
            "include_llm": true     # optional: LLM açıklaması dahil et mi?
        }
        
    Returns:
        JSON: Analiz sonuçları
    """
    try:
        data = request.get_json()
        
        if not data or 'file_id' not in data:
            return jsonify({
                'success': False,
                'error': 'file_id gerekli'
            }), 400
        
        file_id = data['file_id']
        provider = data.get('provider', 'gemini')
        include_llm = data.get('include_llm', True)
        
        # Dosya yolu
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file_id)
        
        if not os.path.exists(file_path):
            return jsonify({
                'success': False,
                'error': 'Dosya bulunamadı'
            }), 404
        
        logger.info(f"🔍 Analiz başlıyor: {file_id}")
        
        # Model inference
        try:
            prediction = predict_image(file_path)
        except Exception as e:
            logger.error(f"❌ Model inference hatası: {e}")
            return jsonify({
                'success': False,
                'error': f'Model hatası: {str(e)}'
            }), 500
        
        # Formatlanmış sonuç
        formatted_prediction = format_prediction_result(prediction)
        
        # LLM açıklaması
        llm_explanation = None
        if include_llm:
            try:
                logger.info(f"🤖 LLM açıklaması oluşturuluyor ({provider})...")
                llm_explanation = generate_explanation_for_prediction(
                    prediction,
                    provider=provider
                )
                logger.info(f"✅ LLM açıklaması oluşturuldu")
            except Exception as e:
                logger.warning(f"⚠️ LLM hatası (devam ediliyor): {e}")
                llm_explanation = {
                    'error': str(e),
                    'clinical_interpretation': 'LLM açıklaması oluşturulamadı',
                    'recommendations': ['LLM servisine erişilemiyor'],
                    'risk_assessment': 'Manuel değerlendirme gerekli',
                    'next_steps': ['Klinik değerlendirme yapın'],
                    'warnings': ['LLM servisi kullanılamıyor']
                }
        
        # Yanıt
        response = {
            'success': True,
            'file_id': file_id,
            'prediction': formatted_prediction,
            'timestamp': datetime.now().isoformat()
        }
        
        if llm_explanation:
            response['llm_explanation'] = llm_explanation
        
        logger.info(
            f"✅ Analiz tamamlandı: {prediction['prediction']} "
            f"(güven: {prediction['confidence']:.2%})"
        )
        
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"❌ Analiz hatası: {e}")
        return jsonify({
            'success': False,
            'error': f'Analiz hatası: {str(e)}'
        }), 500


@app.route('/api/delete/<file_id>', methods=['DELETE'])
def delete_image(file_id):
    """
    Yüklenen görüntüyü sil
    
    Args:
        file_id: Dosya ID'si
        
    Returns:
        JSON: Başarı durumu
    """
    try:
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file_id)
        
        if delete_file_safe(file_path):
            return jsonify({
                'success': True,
                'message': 'Dosya silindi'
            }), 200
        else:
            return jsonify({
                'success': False,
                'error': 'Dosya bulunamadı veya silinemedi'
            }), 404
            
    except Exception as e:
        logger.error(f"❌ Silme hatası: {e}")
        return jsonify({
            'success': False,
            'error': f'Silme hatası: {str(e)}'
        }), 500


@app.route('/api/cleanup', methods=['POST'])
def cleanup():
    """
    Eski dosyaları temizle (24 saat+)
    
    Returns:
        JSON: Temizlenen dosya sayısı
    """
    try:
        max_age = int(request.args.get('max_age_hours', 24))
        deleted_count = cleanup_old_files(
            app.config['UPLOAD_FOLDER'],
            max_age_hours=max_age
        )
        
        return jsonify({
            'success': True,
            'deleted_count': deleted_count,
            'message': f'{deleted_count} eski dosya temizlendi'
        }), 200
        
    except Exception as e:
        logger.error(f"❌ Cleanup hatası: {e}")
        return jsonify({
            'success': False,
            'error': f'Cleanup hatası: {str(e)}'
        }), 500


# ============================================================================
# STATIC FILES
# ============================================================================

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Yüklenen dosyalara erişim (sadece geliştirme için)"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


# ============================================================================
# STARTUP
# ============================================================================

def initialize_app():
    """Uygulama başlangıç rutinleri"""
    logger.info("=" * 60)
    logger.info("🏥 Cilt Kanseri Tespit Sistemi Başlatılıyor...")
    logger.info("=" * 60)
    
    # Model yükleme
    try:
        model = get_model_instance()
        logger.info(f"✅ Model yüklendi: {model.device}")
    except Exception as e:
        logger.error(f"❌ Model yükleme hatası: {e}")
        logger.warning("⚠️ Uygulama model olmadan başlatılıyor!")
    
    # Eski dosyaları temizle
    try:
        deleted = cleanup_old_files(app.config['UPLOAD_FOLDER'], max_age_hours=24)
        if deleted > 0:
            logger.info(f"🗑️ {deleted} eski dosya temizlendi")
    except Exception as e:
        logger.warning(f"⚠️ Cleanup hatası: {e}")
    
    logger.info("=" * 60)
    logger.info("✅ Sistem hazır!")
    logger.info(f"📊 Model Versiyonu: {MODEL_INFO['version']}")
    logger.info(f"🎯 Accuracy: {MODEL_INFO['metrics']['accuracy']:.2%}")
    logger.info(f"📈 AUC: {MODEL_INFO['metrics']['auc']:.4f}")
    logger.info("=" * 60)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    # Başlangıç
    initialize_app()
    
    # Konfigürasyon
    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', 5005))
    debug = os.getenv('FLASK_DEBUG', '1') == '1'
    
    # Çalıştır
    logger.info(f"🚀 Sunucu başlatılıyor: http://{host}:{port}")
    logger.info(f"🐛 Debug modu: {'AÇIK' if debug else 'KAPALI'}")
    
    app.run(
        host=host,
        port=port,
        debug=debug
    )

