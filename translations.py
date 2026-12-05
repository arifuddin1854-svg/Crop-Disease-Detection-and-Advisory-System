"""
Multi-language UI and localized farmer advisory helper (i18n) for CropGuard AI.

Supports English (en), Hindi (hi), Telugu (te), and Spanish (es) across
UI labels, crop names, severity badges, PDF reports, and action summaries.
"""

from copy import deepcopy
from typing import Any, Dict

SUPPORTED_LANGUAGES = [
    {"code": "en", "name": "English"},
    {"code": "hi", "name": "हिन्दी"},
    {"code": "te", "name": "తెలుగు"},
    {"code": "es", "name": "Español"},
]

TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "en": {
        "nav_home": "Home",
        "nav_detect": "Detect Disease",
        "nav_history": "Scan History",
        "nav_guide": "Disease Guide",
        "hero_badge": "AI-Powered Plant Leaf Diagnostics",
        "hero_title": "Crop Disease Detection and Advisory System",
        "hero_desc": (
            "Protect your harvest early. Upload or capture a clear photograph of a crop leaf "
            "to identify plant diseases with our Convolutional Neural Network (CNN) and receive "
            "clear symptoms, Grad-CAM visual heatmaps, leaf infection severity %, weather spray alerts, "
            "safe treatments, and downloadable PDF advisories."
        ),
        "btn_detect": "Detect Disease",
        "btn_guide": "Browse Disease Guide",
        "detect_title": "Upload or Capture Crop Leaf Image",
        "detect_sub": "Upload a leaf photo (JPG, JPEG, PNG) or use your phone camera to detect disease and view remedies.",
        "btn_camera": "Take Photo with Camera",
        "btn_analyze": "Analyze Leaf & Detect Disease",
        "drop_title": "Drag & Drop Leaf Image Here",
        "drop_sub": "or click to browse from your device",
        "samples_title": "Try Sample Test Images",
        "result_heading": "Diagnosis & Advisory Report",
        "btn_another": "Analyze Another Leaf",
        "btn_pdf": "Download PDF Report",
        "btn_print": "Print Advisory",
        "uploaded_img": "Uploaded Leaf Image",
        "gradcam_img": "AI Focus Heatmap (Grad-CAM)",
        "confidence_label": "Prediction Confidence",
        "severity_area_label": "Estimated Symptomatic Leaf Area",
        "top_preds": "Top Model Predictions",
        "sec_weather": "Weather & Spray Timing Advisory",
        "sec_disease_info": "Disease Information",
        "sec_symptoms": "Visible Symptoms",
        "sec_causes": "Causes & Spread",
        "sec_effect": "Effect on the Crop",
        "sec_advisory": "Advisory & Recommended Solutions",
        "sec_treatments": "Treatment Methods",
        "sec_pesticides": "Recommended Pesticides / Fungicides",
        "sec_natural": "Natural & Organic Remedies",
        "sec_preventive": "Preventive Measures",
        "sec_watering": "Watering & Crop Care",
        "sec_feedback": "Help Improve CropGuard AI",
        "history_title": "Field Scan History",
        "history_sub": "Review past leaf diagnoses, track crop health trends, and download PDF advisories.",
        "guide_title": "Crop Disease Guide",
        "guide_sub": "Reference symptoms, causes, and field remedies for supported crops and leaf conditions.",
    },
    "hi": {
        "nav_home": "होम",
        "nav_detect": "रोग पहचानें",
        "nav_history": "स्कैन इतिहास",
        "nav_guide": "रोग मार्गदर्शिका",
        "hero_badge": "एआई आधारित फसल पत्ती रोग जांच",
        "hero_title": "फसल रोग पहचान और सलाह प्रणाली",
        "hero_desc": (
            "अपनी फसल को समय रहते बचाएं। हमारे CNN मॉडल से पौधों के रोग पहचानने के लिए "
            "पत्ती की स्पष्ट फोटो अपलोड करें या कैमरे से लें, और लक्षण, Grad-CAM हीटमैप, "
            "संक्रमण प्रतिशत, मौसम छिड़काव सलाह तथा PDF रिपोर्ट पाएं।"
        ),
        "btn_detect": "रोग पहचानें",
        "btn_guide": "रोग मार्गदर्शिका देखें",
        "detect_title": "फसल की पत्ती की फोटो अपलोड या कैप्चर करें",
        "detect_sub": "रोग जांच और उपचार सलाह पाने के लिए पत्ती की स्पष्ट फोटो (JPG, JPEG, PNG) अपलोड करें।",
        "btn_camera": "कैमरे से फोटो लें",
        "btn_analyze": "पत्ती की जांच करें",
        "drop_title": "पत्ती की फोटो यहाँ खींचें और छोड़ें",
        "drop_sub": "या अपने फोन/कंप्यूटर से चुनने के लिए क्लिक करें",
        "samples_title": "नमूना पत्तियों पर आज़माएं",
        "result_heading": "रोग जांच और कृषि सलाह रिपोर्ट",
        "btn_another": "दूसरी पत्ती जांचें",
        "btn_pdf": "PDF रिपोर्ट डाउनलोड करें",
        "btn_print": "सलाह प्रिंट करें",
        "uploaded_img": "अपलोड की गई पत्ती की फोटो",
        "gradcam_img": "एआई फोकस हीटमैप (Grad-CAM)",
        "confidence_label": "मॉडल का विश्वास स्तर",
        "severity_area_label": "अनुमानित संक्रमित पत्ती क्षेत्र",
        "top_preds": "शीर्ष संभावित परिणाम",
        "sec_weather": "मौसम और छिड़काव समय सलाह",
        "sec_disease_info": "रोग की जानकारी",
        "sec_symptoms": "प्रमुख लक्षण",
        "sec_causes": "कारण और फैलाव",
        "sec_effect": "फसल पर प्रभाव",
        "sec_advisory": "उपचार और रोकथाम सलाह",
        "sec_treatments": "उपचार के तरीके",
        "sec_pesticides": "अनुशंसित कीटनाशक / फफूंदनाशक",
        "sec_natural": "प्राकृतिक एवं जैविक उपाय",
        "sec_preventive": "रोकथाम के उपाय",
        "sec_watering": "सिंचाई और फसल देखभाल",
        "sec_feedback": "मॉडल सुधार में मदद करें",
        "history_title": "खेत स्कैन इतिहास",
        "history_sub": "पिछली जांच रिपोर्ट देखें और PDF सलाह डाउनलोड करें।",
        "guide_title": "फसल रोग मार्गदर्शिका",
        "guide_sub": "सभी समर्थित फसलों के रोग लक्षण और बचाव के उपाय।",
    },
    "te": {
        "nav_home": "హోమ్",
        "nav_detect": "వ్యాధి గుర్తింపు",
        "nav_history": "స్కాన్ చరిత్ర",
        "nav_guide": "వ్యాధుల గైడ్",
        "hero_badge": "AI ఆధారిత పంట ఆకు వ్యాధి నిర్ధారణ",
        "hero_title": "పంట వ్యాధి గుర్తింపు మరియు సలహా వ్యవస్థ",
        "hero_desc": (
            "మీ పంటను ముందుగానే రక్షించుకోండి. CNN మోడల్ ద్వారా వ్యాధులను గుర్తించడానికి "
            "పంట ఆకు ఫోటోను అప్‌లోడ్ చేయండి లేదా కెమెరాతో తీయండి. లక్షణాలు, Grad-CAM హీట్‌మ్యాప్, "
            "వ్యాధి తీవ్రత శాతము, వాతావరణ స్ప్రే సూచనలు మరియు PDF నివేదిక పొందండి."
        ),
        "btn_detect": "వ్యాధిని గుర్తించండి",
        "btn_guide": "వ్యాధుల గైడ్ చూడండి",
        "detect_title": "పంట ఆకు ఫోటోను అప్‌లోడ్ చేయండి లేదా తీయండి",
        "detect_sub": "వ్యాధి నిర్ధారణ మరియు చికిత్స కోసం స్పష్టమైన ఆకు ఫోటో (JPG, JPEG, PNG) అప్‌లోడ్ చేయండి.",
        "btn_camera": "కెమెరాతో ఫోటో తీయండి",
        "btn_analyze": "ఆకును విశ్లేషించండి",
        "drop_title": "ఆకు ఫోటోను ఇక్కడ డ్రాగ్ & డ్రాప్ చేయండి",
        "drop_sub": "లేదా మీ పరికరం నుండి ఎంచుకోవడానికి క్లిక్ చేయండి",
        "samples_title": "నమూనా ఆకులతో పరీక్షించండి",
        "result_heading": "వ్యాధి నిర్ధారణ మరియు సలహా నివేదిక",
        "btn_another": "మరో ఆకును పరీక్షించండి",
        "btn_pdf": "PDF నివేదిక డౌన్‌లోడ్",
        "btn_print": "సలహాను ప్రింట్ చేయండి",
        "uploaded_img": "అప్‌లోడ్ చేసిన ఆకు ఫోటో",
        "gradcam_img": "AI ఫోకస్ హీట్‌మ్యాప్ (Grad-CAM)",
        "confidence_label": "నిర్ధారణ విశ్వాసం",
        "severity_area_label": "అంచనా వ్యాధి ఆకు విస్తీర్ణం",
        "top_preds": "ప్రధాన అంచనాలు",
        "sec_weather": "వాతావరణం మరియు స్ప్రే సూచనలు",
        "sec_disease_info": "వ్యాధి సమాచారం",
        "sec_symptoms": "కనిపించే లక్షణాలు",
        "sec_causes": "కారణాలు మరియు వ్యాప్తి",
        "sec_effect": "పంటపై ప్రభావం",
        "sec_advisory": "చికిత్స మరియు నివారణ సలహాలు",
        "sec_treatments": "చికిత్స పద్ధతులు",
        "sec_pesticides": "సిఫార్సు చేసిన పురుగుమందులు / శిలీంధ్రనాశకాలు",
        "sec_natural": "సహజ మరియు సేంద్రీయ నివారణలు",
        "sec_preventive": "ముందస్తు నివారణ చర్యలు",
        "sec_watering": "నీటిపారుదల మరియు పంట సంరక్షణ",
        "sec_feedback": "CropGuard AI మెరుగుపరచడానికి సహాయం చేయండి",
        "history_title": "పంట స్కాన్ చరిత్ర",
        "history_sub": "గత వ్యాధి నిర్ధారణలను చూడండి మరియు PDF నివేదికలను డౌన్‌లోడ్ చేయండి.",
        "guide_title": "పంట వ్యాధుల గైడ్",
        "guide_sub": "మద్దతు ఉన్న పంటల వ్యాధి లక్షణాలు మరియు నివారణ పద్ధతులు.",
    },
    "es": {
        "nav_home": "Inicio",
        "nav_detect": "Detectar Enfermedad",
        "nav_history": "Historial",
        "nav_guide": "Guía de Enfermedades",
        "hero_badge": "Diagnóstico Foliar con Inteligencia Artificial",
        "hero_title": "Sistema de Detección y Asesoría de Enfermedades en Cultivos",
        "hero_desc": (
            "Proteja su cosecha a tiempo. Suba o tome una foto clara de una hoja para identificar "
            "enfermedades con nuestra Red Neuronal Convolucional (CNN) y obtener síntomas, mapas de calor "
            "Grad-CAM, porcentaje de área afectada, alertas meteorológicas e informes PDF."
        ),
        "btn_detect": "Detectar Enfermedad",
        "btn_guide": "Ver Guía de Enfermedades",
        "detect_title": "Subir o Capturar Imagen de Hoja",
        "detect_sub": "Suba una foto clara (JPG, JPEG, PNG) o use la cámara para detectar enfermedades.",
        "btn_camera": "Tomar Foto con Cámara",
        "btn_analyze": "Analizar Hoja y Detectar",
        "drop_title": "Arrastre y Suelte la Imagen Aquí",
        "drop_sub": "o haga clic para buscar en su dispositivo",
        "samples_title": "Probar Imágenes de Muestra",
        "result_heading": "Informe de Diagnóstico y Asesoría",
        "btn_another": "Analizar Otra Hoja",
        "btn_pdf": "Descargar PDF",
        "btn_print": "Imprimir",
        "uploaded_img": "Imagen de Hoja Subida",
        "gradcam_img": "Mapa de Calor IA (Grad-CAM)",
        "confidence_label": "Confianza de Predicción",
        "severity_area_label": "Área Foliar Sintomática Estimada",
        "top_preds": "Principales Predicciones",
        "sec_weather": "Clima y Momento de Fumigación",
        "sec_disease_info": "Información de la Enfermedad",
        "sec_symptoms": "Síntomas Visibles",
        "sec_causes": "Causas y Propagación",
        "sec_effect": "Efecto en el Cultivo",
        "sec_advisory": "Asesoría y Soluciones Recomendadas",
        "sec_treatments": "Métodos de Tratamiento",
        "sec_pesticides": "Pesticidas o Fungicidas Recomendados",
        "sec_natural": "Remedios Naturales y Orgánicos",
        "sec_preventive": "Medidas Preventivas",
        "sec_watering": "Riego y Cuidado del Cultivo",
        "sec_feedback": "Ayude a Mejorar CropGuard AI",
        "history_title": "Historial de Escaneos",
        "history_sub": "Revise diagnósticos anteriores y descargue informes PDF.",
        "guide_title": "Guía de Enfermedades",
        "guide_sub": "Consulte síntomas, causas y prevención para cultivos compatibles.",
    },
}

CROP_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "hi": {
        "Apple": "सेब",
        "Blueberry": "ब्लूबेरी",
        "Cherry": "चेरी",
        "Corn (Maize)": "मक्का",
        "Grape": "अंगूर",
        "Orange (Citrus)": "संतरा (नींबू वर्गीय)",
        "Peach": "आड़ू",
        "Bell Pepper": "शिमला मिर्च",
        "Potato": "आलू",
        "Raspberry": "रास्पबेरी",
        "Soybean": "सोयाबीन",
        "Squash": "कद्दू / स्क्वैश",
        "Strawberry": "स्ट्रॉबेरी",
        "Tomato": "टमाटर",
    },
    "te": {
        "Apple": "యాపిల్",
        "Blueberry": "బ్లూబెర్రీ",
        "Cherry": "చెర్రీ",
        "Corn (Maize)": "మొక్కజొన్న",
        "Grape": "ద్రాక్ష",
        "Orange (Citrus)": "నారింజ",
        "Peach": "పీచ్",
        "Bell Pepper": "బెల్ పెప్పర్ (క్యాప్సికం)",
        "Potato": "బంగాళదుంప",
        "Raspberry": "రాస్ప్బెర్రీ",
        "Soybean": "సోయాబీన్",
        "Squash": "గుమ్మడి / స్క్వాష్",
        "Strawberry": "స్ట్రాబెర్రీ",
        "Tomato": "టమోటా",
    },
    "es": {
        "Apple": "Manzana",
        "Blueberry": "Arándano",
        "Cherry": "Cereza",
        "Corn (Maize)": "Maíz",
        "Grape": "Uva",
        "Orange (Citrus)": "Naranja (Cítrico)",
        "Peach": "Durazno",
        "Bell Pepper": "Pimiento",
        "Potato": "Papa",
        "Raspberry": "Frambuesa",
        "Soybean": "Soja",
        "Squash": "Calabaza",
        "Strawberry": "Fresa",
        "Tomato": "Tomate",
    },
}

SEVERITY_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "hi": {
        "None (Healthy)": "स्वस्थ (कोई रोग नहीं)",
        "Moderate": "मध्यम",
        "High": "उच्च",
        "Critical": "गंभीर (तुरंत कार्रवाई करें)",
    },
    "te": {
        "None (Healthy)": "ఆరోగ్యంగా ఉంది",
        "Moderate": "మధ్యస్థం",
        "High": "ఎక్కువ",
        "Critical": "తీవ్రమైనది (వెంటనే చర్య తీసుకోండి)",
    },
    "es": {
        "None (Healthy)": "Saludable",
        "Moderate": "Moderada",
        "High": "Alta",
        "Critical": "Crítica",
    },
}

GUIDANCE_TEMPLATES: Dict[str, Dict[str, str]] = {
    "hi": {
        "healthy": (
            "{crop} की पत्ती स्वस्थ दिखती है। किसी रासायनिक छिड़काव की आवश्यकता नहीं है—केवल जड़ों के पास सुबह सिंचाई करें और साप्ताहिक निगरानी जारी रखें।"
        ),
        "diseased": (
            "{crop} में {disease} ({severity}) के संकेत मिले हैं। अधिक संक्रमित निचली पत्तियों को हटाएं, पत्तियों को गीला करने वाली सिंचाई बंद करें, और नीचे दिए गए उपचार व फफूंदनाशक/जैविक उपाय अपनाएं।"
        ),
    },
    "te": {
        "healthy": (
            "{crop} ఆకు ఆరోగ్యంగా ఉంది. రసాయన మందులు అవసరం లేదు—ఉదయం వేళల్లో వేరు దగ్గర నీరు పోసి వారానికి ఒకసారి పంటను పరిశీలించండి."
        ),
        "diseased": (
            "{crop} పంటలో {disease} ({severity}) లక్షణాలు గుర్తించబడ్డాయి. తీవ్రంగా దెబ్బతిన్న కింది ఆకులను తొలగించి, ఆకులపై నీరు చల్లకుండా ఉదయం వేరు వద్ద నీరు పోయండి మరియు క్రింది చికిత్సలు పాటించండి."
        ),
    },
    "es": {
        "healthy": (
            "La hoja de {crop} se ve saludable. No se requieren pesticidas; mantenga el riego en la base por la mañana y realice revisiones semanales."
        ),
        "diseased": (
            "Se detectaron signos de {disease} en {crop} (severidad: {severity}). Retire las hojas inferiores muy afectadas, evite mojar el follaje y aplique los tratamientos indicados."
        ),
    },
}


def get_translations(lang_code: str) -> Dict[str, str]:
    """Return UI translation dictionary for lang_code, falling back cleanly to English."""
    if lang_code in TRANSLATIONS:
        return TRANSLATIONS[lang_code]
    return TRANSLATIONS["en"]


def localize_advisory(advisory: Dict[str, Any], lang_code: str) -> Dict[str, Any]:
    """Return a copy of advisory enriched with localized crop, severity, and farmer action summary."""
    localized = deepcopy(advisory)
    crop_en = advisory.get("crop", "Crop")
    sev_en = advisory.get("severity", "Moderate")

    localized["localized_crop"] = CROP_TRANSLATIONS.get(lang_code, {}).get(crop_en, crop_en)
    localized["localized_severity"] = SEVERITY_TRANSLATIONS.get(lang_code, {}).get(sev_en, sev_en)

    if lang_code in GUIDANCE_TEMPLATES:
        tpl_key = "healthy" if advisory.get("is_healthy") else "diseased"
        localized["localized_action_note"] = GUIDANCE_TEMPLATES[lang_code][tpl_key].format(
            crop=localized["localized_crop"],
            disease=advisory.get("disease_name", ""),
            severity=localized["localized_severity"],
        )
    else:
        localized["localized_action_note"] = ""

    return localized
