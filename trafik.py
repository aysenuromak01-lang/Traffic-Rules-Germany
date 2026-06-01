import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os

st.set_page_config(page_title="Alman Trafik İşareti Tanıma", layout="centered")
st.title("🚗 German Traffic Sign Recognition")

# Sadece sayısal/düz sıralı etiket haritası (CSV eğitiminizle %100 uyumlu)
label_cods = {
    0:'Hız Sınırı (20km/s)', 1:'Hız Sınırı (30km/s)', 2:'Hız Sınırı (50km/s)', 3:'Hız Sınırı (60km/s)',
    4:'Hız Sınırı (70km/s)', 5:'Hız Sınırı (80km/s)', 6:'Hız Sınırının Sonu (80km/s)', 7:'Hız Sınırı (100km/s)',
    8:'Hız Sınırı (120km/s)', 9:'Geçme Yasağı', 10:'Ağır Vasıta Geçme Yasağı', 11:'Kavşak Önceliği',
    12:'Ana Yol', 13:'Yol Ver', 14:'Dur', 15:'Giriş Yasak', 16:'Kamyon Yasak', 17:'Girilmez',
    18:'Tehlike', 19:'Sola Tehlikeli Viraj', 20:'Sağa Tehlikeli Viraj', 21:'Sola Viraj', 22:'Engebeli Yol',
    23:'Kaygan Yol', 24:'Yol Daralıyor', 25:'Yol Çalışması', 26:'Trafik Işıkları', 27:'Yaya Geçidi',
    28:'Okul Geçidi', 29:'Bisiklet Geçebilir', 30:'Buzlanma Tehlikesi', 31:'Vahşi Hayvan Çıkabilir',
    32:'Kısıtlamaların Sonu', 33:'Sağa Mecburi Yön', 34:'Sola Mecburi Yön', 35:'Düz Mecburi Yön',
    36:'Düz veya Sağa Mecburi', 37:'Düz veya Sola Mecburi', 38:'Sağdan Gidiniz', 39:'Soldan Gidiniz',
    40:'Ada Etrafında Dönünüz', 41:'Geçme Yasağı Sonu', 42:'Ağır Vasıta Geçme Yasağı Sonu'
}

@st.cache_resource
def load_model():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, 'gtsrb_model.h5')
    return tf.keras.models.load_model(model_path)

model = None
try:
    model = load_model()
except Exception as e:
    st.error("Model dosyası ('gtsrb_model.h5') kodun bulunduğu klasörde bulunamadı!")

tab1, tab2 = st.tabs(["📸 Canlı Telefon Kamerası", "📁 Fotoğraf Yükle"])

def predict_sign(image):
    if model is None:
        st.warning("Model yüklenemediği için tahmin yapılamıyor.")
        return

    # HATANIN ÇÖZÜMÜ: Görsel ne olursa olsun zorunlu olarak 3 kanallı RGB formatına çevriliyor
    if image.mode != 'RGB':
        image = image.convert('RGB')
        
    # Görseli model boyutuna getirme (30x30)
    img = image.resize((30, 30))
    img_array = tf.keras.utils.img_to_array(img)
    
    # Yeni modelinizin ilk katmanında Rescaling(1./255) olduğu için buraya bölme işlemi EKLEMEDİK.
    img_array = np.expand_dims(img_array, axis=0) # Boyut (1, 30, 30, 3) olur
    
    # Model Tahmini
    preds = model.predict(img_array)
    class_id = np.argmax(preds)
    confidence = np.max(preds) * 100
    
    # Doğrudan düz sayısal sıra üzerinden sonuç gösterme
    st.success(f"**Tespit Edilen Tabela:** {label_cods[class_id]}")
    st.info(f"**Güven Oranı:** %{confidence:.2f}")

with tab1:
    st.write("Telefon kamerasını tabelaya doğrultup fotoğraf çekin:")
    cam_image = st.camera_input("Kamerayı Başlat")
    if cam_image is not None:
        img = Image.open(cam_image)
        predict_sign(img)

with tab2:
    uploaded_file = st.file_uploader("Bir trafik işareti resmi yükleyin...", type=["jpg", "png", "jpeg"])
    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img, caption="Yüklenen Görsel", width=250)
        predict_sign(img)
