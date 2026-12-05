"""
Comprehensive crop disease knowledge base and farmer advisory mapping.

Covers all 38 PlantVillage classes with beginner-friendly, practical guidance:
- Disease name, crop, pathogen, severity
- Symptoms, causes, and effect on the crop
- Treatment methods, recommended pesticides/fungicides, natural remedies
- Preventive measures and watering/crop-care suggestions
"""

from typing import Dict, Any


def _healthy_template(crop: str, watering_tips: list) -> Dict[str, Any]:
    """Build a standardized advisory record for a healthy leaf."""
    return {
        "crop": crop,
        "disease_name": f"Healthy {crop} Leaf",
        "is_healthy": True,
        "severity": "None (Healthy)",
        "pathogen": "None detected",
        "summary": (
            f"Your {crop.lower()} plant appears healthy with no visible signs of "
            "fungal, bacterial, or viral leaf disease."
        ),
        "symptoms": [
            "Uniform green leaf color with no dark lesions, spots, or powdery patches.",
            "Firm leaf structure without curling, wilting, or yellowing margins.",
        ],
        "causes": [
            "Balanced nutrition, proper watering, and good field sanitation are keeping the crop healthy.",
        ],
        "effect_on_crop": (
            "Normal photosynthesis and vigorous growth support optimal fruit or grain yield."
        ),
        "treatments": [
            "No chemical treatment or pesticide application is required.",
            "Continue routine weekly scouting of upper and lower leaf surfaces.",
        ],
        "pesticides": [
            "None required. Avoid unnecessary preventive spraying to protect beneficial insects.",
        ],
        "natural_remedies": [
            "Apply compost or vermicompost around the root zone to maintain soil microbial health.",
            "Use organic mulch to conserve soil moisture and prevent soil splash onto lower leaves.",
        ],
        "preventive_measures": [
            "Maintain proper plant spacing for steady airflow and quick leaf drying.",
            "Sanitize pruning tools before moving between plants.",
            "Practice 2-3 year crop rotation with non-host crops.",
        ],
        "watering_and_care": watering_tips,
    }


DISEASE_ADVISORY: Dict[str, Dict[str, Any]] = {
    "Apple___Apple_scab": {
        "crop": "Apple",
        "disease_name": "Apple Scab",
        "is_healthy": False,
        "severity": "High",
        "pathogen": "Fungus (Venturia inaequalis)",
        "summary": "A common fungal infection causing olive-green to dark scabby spots on apple leaves and fruit.",
        "symptoms": [
            "Velvety, olive-green to dark brown spots on upper and lower leaf surfaces.",
            "Infected leaves may curl, yellow, and drop prematurely.",
            "Dark, corky, cracked lesions appear on developing apples.",
        ],
        "causes": [
            "Cool, wet spring weather (15-24 C) with prolonged leaf wetness.",
            "Fungal spores overwintering on fallen infected leaves on the orchard floor.",
        ],
        "effect_on_crop": "Early leaf drop weakens the tree, reduces fruit size, and causes blemished, unmarketable apples.",
        "treatments": [
            "Remove and destroy fallen leaves and severely infected twigs from the orchard floor.",
            "Prune dense canopy branches to improve sunlight penetration and air circulation.",
            "Begin protective fungicide sprays at green-tip stage if spring weather is rainy.",
        ],
        "pesticides": [
            "Captan 50% WP or Mancozeb 75% WP as protective foliar sprays (follow label intervals).",
            "Myclobutanil or Difenoconazole for curative control during high-risk infection periods.",
        ],
        "natural_remedies": [
            "Apply wettable sulfur or lime-sulfur spray during early bud break (avoid sulfur in temperatures above 30 C).",
            "Spray neem oil solution (3-5 ml per liter of water) every 7-10 days as a mild organic protectant.",
        ],
        "preventive_measures": [
            "Plant scab-resistant apple varieties where possible.",
            "Rake and compost or shred fallen leaves after harvest to break the spore cycle.",
            "Apply urea spray to fallen leaves in autumn to speed up decomposition.",
        ],
        "watering_and_care": [
            "Use drip irrigation instead of overhead sprinklers to keep foliage dry.",
            "Water early in the morning so any surface moisture evaporates quickly.",
            "Maintain balanced potassium and calcium nutrition for stronger leaf cuticles.",
        ],
    },
    "Apple___Black_rot": {
        "crop": "Apple",
        "disease_name": "Apple Black Rot",
        "is_healthy": False,
        "severity": "High",
        "pathogen": "Fungus (Botryosphaeria obtusa)",
        "summary": "A fungal disease causing 'frogeye' leaf spots, twig cankers, and firm black fruit rot.",
        "symptoms": [
            "Circular leaf spots with purple borders and tan/brown centers ('frogeye leaf spot').",
            "Sunken, reddish-brown bark cankers on branches and twigs.",
            "Firm brown-to-black concentric rings rotting the fruit, often turning into shriveled mummies.",
        ],
        "causes": [
            "Warm, humid summer conditions following spring rains.",
            "Spores surviving in dead bark, pruning stubs, and mummified fruits left on trees.",
        ],
        "effect_on_crop": "Severe defoliation reduces tree vigor, while fruit rot causes heavy pre-harvest and storage losses.",
        "treatments": [
            "Prune out dead wood, cankered limbs, and infected twigs at least 15 cm below visible damage.",
            "Remove all mummified fruits from trees and the orchard ground.",
            "Apply registered fungicides from petal fall through mid-summer.",
        ],
        "pesticides": [
            "Captan 50% WP or Thiophanate-methyl according to orchard spray guidelines.",
            "Strobilurin fungicides (such as Pyraclostrobin) during warm wet periods.",
        ],
        "natural_remedies": [
            "Copper oxychloride or Bordeaux mixture (organic-approved formulations) applied during dormancy.",
            "Disinfect pruning shears with 70% alcohol or diluted bleach between every cut.",
        ],
        "preventive_measures": [
            "Keep trees healthy and avoid mechanical bark injuries during mowing or harvesting.",
            "Burn or bury pruned cankered branches away from the orchard.",
            "Avoid leaving dead brush piles near apple trees.",
        ],
        "watering_and_care": [
            "Avoid waterlogging around the trunk; ensure well-drained orchard soil.",
            "Irrigate deeply at the root zone during dry spells to minimize drought stress.",
            "Mulch under the canopy while keeping mulch 10-15 cm away from the trunk.",
        ],
    },
    "Apple___Cedar_apple_rust": {
        "crop": "Apple",
        "disease_name": "Cedar Apple Rust",
        "is_healthy": False,
        "severity": "Moderate",
        "pathogen": "Fungus (Gymnosporangium juniperi-virginianae)",
        "summary": "A rust fungus requiring both apple trees and nearby cedar/juniper trees to complete its life cycle.",
        "symptoms": [
            "Bright yellow-orange spots on the upper surface of apple leaves.",
            "Tiny black dots inside the spots and raised tube-like structures on the leaf underside.",
            "Severe infection causes early yellowing and leaf drop.",
        ],
        "causes": [
            "Spring rains carrying wind-blown spores from galls on nearby eastern red cedar or juniper trees.",
            "Warm spring temperatures (13-24 C) paired with rain.",
        ],
        "effect_on_crop": "Weakens trees through defoliation and causes deformed, spotted fruit.",
        "treatments": [
            "Remove orange gelatinous galls from nearby cedar or juniper trees in late winter if feasible.",
            "Apply protective fungicides from pink-bud stage until 2-3 weeks after petal fall.",
        ],
        "pesticides": [
            "Myclobutanil or Mancozeb 75% WP applied at 7-10 day intervals during spring spore release.",
            "Propiconazole where locally registered for orchard rust control.",
        ],
        "natural_remedies": [
            "Wettable sulfur sprays started at bud break and repeated after heavy rain.",
            "Neem oil or potassium bicarbonate foliar spray as a mild organic suppressant.",
        ],
        "preventive_measures": [
            "Plant rust-resistant apple cultivars.",
            "Maintain distance between apple orchards and ornamental juniper/cedar windbreaks.",
        ],
        "watering_and_care": [
            "Irrigate at soil level only; avoid wetting foliage during spring mornings.",
            "Provide balanced NPK fertilization to support new healthy shoot growth.",
        ],
    },
    "Apple___healthy": _healthy_template(
        "Apple",
        [
            "Water deeply once every 7-10 days during dry weather, targeting the drip line.",
            "Avoid overhead watering to reduce leaf wetness and fungal risk.",
            "Apply organic mulch around the root zone while keeping the trunk base clear.",
        ],
    ),
    "Blueberry___healthy": _healthy_template(
        "Blueberry",
        [
            "Keep soil consistently moist but well-drained (acidic soil pH 4.5-5.5 is ideal).",
            "Use drip irrigation and pine-bark mulch to protect shallow blueberry roots.",
        ],
    ),
    "Cherry_(including_sour)___Powdery_mildew": {
        "crop": "Cherry",
        "disease_name": "Cherry Powdery Mildew",
        "is_healthy": False,
        "severity": "Moderate",
        "pathogen": "Fungus (Podosphaera clandestina)",
        "summary": "A white, powdery fungal coating on young cherry leaves, shoots, and fruits.",
        "symptoms": [
            "White powdery patches on the underside and upper surface of young leaves.",
            "Leaves curl upward, pucker, and appear stunted at shoot tips.",
            "White dusty growth may appear on ripening cherries.",
        ],
        "causes": [
            "Warm days, cool nights, and high humidity without necessarily requiring rain.",
            "Dense canopy shading and excessive nitrogen fertilization producing soft new shoots.",
        ],
        "effect_on_crop": "Reduces shoot growth, lowers fruit sugar quality, and causes cracked or unsellable cherries.",
        "treatments": [
            "Prune out heavily mildewed shoot tips and open the canopy for sunlight.",
            "Apply mildew-specific fungicides at first sign of white patches.",
        ],
        "pesticides": [
            "Wettable Sulfur or Myclobutanil rotated with Trifloxystrobin to prevent resistance.",
        ],
        "natural_remedies": [
            "Horticultural mineral oil or neem oil spray (apply in early morning or late evening).",
            "Potassium bicarbonate solution (3-5 g per liter of water) to alter leaf surface pH.",
        ],
        "preventive_measures": [
            "Avoid excess nitrogen fertilizer that stimulates overly lush, susceptible shoots.",
            "Prune trees annually to maximize airflow through the center.",
        ],
        "watering_and_care": [
            "Use under-canopy micro-sprinklers or drip irrigation rather than overhead watering.",
            "Keep weeds trimmed beneath trees to lower humidity around lower branches.",
        ],
    },
    "Cherry_(including_sour)___healthy": _healthy_template(
        "Cherry",
        [
            "Water evenly at the root zone during fruit development, avoiding sudden heavy soaking near harvest.",
            "Ensure well-drained soil to prevent root stress.",
        ],
    ),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "crop": "Corn (Maize)",
        "disease_name": "Corn Gray Leaf Spot",
        "is_healthy": False,
        "severity": "High",
        "pathogen": "Fungus (Cercospora zeae-maydis)",
        "summary": "Rectangular tan-to-gray lesions restricted by leaf veins on corn foliage.",
        "symptoms": [
            "Small tan spots that elongate into narrow, rectangular gray-brown lesions bounded by leaf veins.",
            "Lesions merge to blight entire lower leaves and progress upward.",
            "Under humid conditions, lesions develop a velvety gray spore layer.",
        ],
        "causes": [
            "Continuous corn cropping leaving infected crop residue on the soil surface.",
            "Prolonged warm (25-30 C), cloudy, humid weather with heavy dew or fog.",
        ],
        "effect_on_crop": "Severe loss of green leaf area during grain fill leads to poor cob development and stalk lodging.",
        "treatments": [
            "Scout fields around tasseling (VT/R1); apply fungicide if lesions reach the third leaf below the ear.",
            "Remove severely infected lower leaves in small garden plots.",
        ],
        "pesticides": [
            "Azoxystrobin + Propiconazole or Pyraclostrobin foliar fungicide at tasseling/silking stage.",
        ],
        "natural_remedies": [
            "Incorporate Trichoderma-enriched compost into soil to outcompete residue-borne fungi.",
            "Spray dilute garlic-neem extract in small plots at early lesion onset.",
        ],
        "preventive_measures": [
            "Rotate corn with soybeans, pulses, or other non-host crops for 1-2 years.",
            "Choose locally adapted gray leaf spot-resistant corn hybrids.",
            "Incorporate or shred infected stalks after harvest in high-pressure fields.",
        ],
        "watering_and_care": [
            "Irrigate in the morning so leaves dry before nightfall.",
            "Maintain adequate potassium levels to improve stalk strength and disease tolerance.",
        ],
    },
    "Corn_(maize)___Common_rust_": {
        "crop": "Corn (Maize)",
        "disease_name": "Corn Common Rust",
        "is_healthy": False,
        "severity": "Moderate",
        "pathogen": "Fungus (Puccinia sorghi)",
        "summary": "Cinnamon-brown pustules scattered across both upper and lower corn leaf surfaces.",
        "symptoms": [
            "Small, oval-to-elongated cinnamon-brown raised pustules on both sides of leaves.",
            "Pustules rupture to release powdery rust-colored spores that rub off on fingers.",
            "As leaves mature, pustules darken to black.",
        ],
        "causes": [
            "Wind-blown rust spores carried from neighboring or southern regions.",
            "Cool-to-moderate temperatures (16-23 C) with heavy dew, fog, or frequent rain.",
        ],
        "effect_on_crop": "Heavy infection before silking reduces photosynthesis, stunts ear growth, and lowers grain weight.",
        "treatments": [
            "Monitor sweet corn and seed corn closely; treat if pustules spread rapidly onto upper leaves.",
            "Apply a protective/systemic fungicide when more than 5-10% of upper leaf area is affected.",
        ],
        "pesticides": [
            "Mancozeb 75% WP (protective) or Azoxystrobin / Tebuconazole (systemic) per label directions.",
        ],
        "natural_remedies": [
            "Sulfur-based wettable powder spray in early stages on small plots.",
            "Neem oil emulsion (5 ml/L) applied at dusk to slow spore germination.",
        ],
        "preventive_measures": [
            "Plant rust-resistant corn hybrids.",
            "Plant early in the season so the crop matures before peak rust spore arrival.",
        ],
        "watering_and_care": [
            "Avoid overhead sprinkler irrigation during cool, humid evenings.",
            "Provide balanced nitrogen and phosphorus for steady early vigor.",
        ],
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "crop": "Corn (Maize)",
        "disease_name": "Corn Northern Leaf Blight",
        "is_healthy": False,
        "severity": "High",
        "pathogen": "Fungus (Exserohilum turcicum)",
        "summary": "Long, cigar-shaped gray-green to tan lesions that rapidly blight corn leaves.",
        "symptoms": [
            "Distinctive cigar-shaped (elliptical) gray-green lesions 2.5 to 15 cm long.",
            "Lesions turn tan-brown and show dark dusty spore areas during wet weather.",
            "Starts on lower leaves and moves upward toward the ear leaf.",
        ],
        "causes": [
            "Moderate temperatures (18-27 C) with extended dew periods or frequent rainfall.",
            "Fungus surviving over winter on leftover corn stalks and leaves.",
        ],
        "effect_on_crop": "If the ear leaf and upper leaves are blighted during grain filling, yield losses can exceed 30%.",
        "treatments": [
            "Apply foliar fungicide at early tasseling if lesions appear on lower leaves of susceptible hybrids.",
            "Remove infected crop debris after harvest.",
        ],
        "pesticides": [
            "Propiconazole, Azoxystrobin, or Mancozeb foliar spray as recommended by local extension services.",
        ],
        "natural_remedies": [
            "Apply Bacillus subtilis bio-fungicide sprays preventively during humid weather.",
            "Use compost tea or Trichoderma viride soil treatment to reduce residue inoculum.",
        ],
        "preventive_measures": [
            "Grow hybrids carrying Ht resistance genes.",
            "Rotate away from corn for at least 1-2 seasons and bury or compost infected residue.",
        ],
        "watering_and_care": [
            "Use furrow or drip irrigation rather than overhead sprinklers when possible.",
            "Control grassy weeds that harbor moisture around lower corn stalks.",
        ],
    },
    "Corn_(maize)___healthy": _healthy_template(
        "Corn (Maize)",
        [
            "Ensure steady soil moisture especially from tasseling through grain filling.",
            "Irrigate early in the day and avoid waterlogged low spots in the field.",
        ],
    ),
    "Grape___Black_rot": {
        "crop": "Grape",
        "disease_name": "Grape Black Rot",
        "is_healthy": False,
        "severity": "High",
        "pathogen": "Fungus (Guignardia bidwellii)",
        "summary": "A destructive fungal disease causing brown leaf spots with black pimples and shriveled black grape mummies.",
        "symptoms": [
            "Reddish-brown circular leaf spots with dark margins and tiny black dots arranged in a ring.",
            "Sunken dark lesions on young shoots and tendrils.",
            "Grapes turn light brown, soften, and shrivel into hard black 'mummies'.",
        ],
        "causes": [
            "Warm, humid spring and summer weather (20-28 C) with rain.",
            "Spores overwintering in mummified berries on the vine or vineyard floor.",
        ],
        "effect_on_crop": "Can destroy an entire grape cluster harvest if left unmanaged during flowering and early fruit set.",
        "treatments": [
            "Remove and destroy all shriveled black grape mummies and infected leaves immediately.",
            "Prune vines to open the fruiting zone to sunlight and wind.",
            "Protect new shoots and clusters from pre-bloom through 4 weeks post-bloom.",
        ],
        "pesticides": [
            "Mancozeb 75% WP, Captan, or Myclobutanil applied during critical bloom-to-veraison stages.",
        ],
        "natural_remedies": [
            "Copper-based organic sprays or sulfur (for non-sulfur-sensitive varieties) early in the season.",
            "Bacillus amyloliquefaciens bio-fungicide for organic vineyards.",
        ],
        "preventive_measures": [
            "Prune and sanitize vines thoroughly every winter.",
            "Use a trellis system that keeps clusters off the ground and well-ventilated.",
        ],
        "watering_and_care": [
            "Irrigate at the vine base with drip lines; never wet fruit clusters.",
            "Manage weeds under the trellis to lower humidity.",
        ],
    },
    "Grape___Esca_(Black_Measles)": {
        "crop": "Grape",
        "disease_name": "Grape Esca (Black Measles)",
        "is_healthy": False,
        "severity": "High",
        "pathogen": "Fungal trunk complex (Phaeomoniella & Phaeoacremonium spp.)",
        "summary": "A vascular trunk disease causing 'tiger-stripe' leaf scorching and dark speckles on berries.",
        "symptoms": [
            "Yellow or reddish-brown interveinal striping on leaves ('tiger-stripe' pattern).",
            "Tiny dark purple-brown spots scattered on ripening grape skins ('black measles').",
            "Sudden wilting or dieback of shoots during hot summer weather.",
        ],
        "causes": [
            "Fungi entering through large unprotected pruning wounds on older woody trunks.",
            "Heat and drought stress triggering sudden symptom expression.",
        ],
        "effect_on_crop": "Reduces fruit quality, causes berry shriveling, and can gradually kill entire vines.",
        "treatments": [
            "Prune out dead or symptomatic cordons well below discolored wood.",
            "Seal large pruning wounds immediately with wound protectant paste.",
        ],
        "pesticides": [
            "Foliar sprays are ineffective against internal wood fungi; apply registered wound sealants (e.g., thiophanate-methyl paste) after pruning.",
        ],
        "natural_remedies": [
            "Apply Trichoderma-based biological wound protectant onto fresh pruning cuts.",
            "Remove severely infected vines from the vineyard to protect neighboring plants.",
        ],
        "preventive_measures": [
            "Prune during dry weather rather than wet days.",
            "Make clean cuts and disinfect pruning tools regularly.",
        ],
        "watering_and_care": [
            "Avoid severe drought stress during mid-summer heat waves with steady drip irrigation.",
            "Avoid over-cropping stressed vines.",
        ],
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "crop": "Grape",
        "disease_name": "Grape Leaf Blight (Isariopsis Leaf Spot)",
        "is_healthy": False,
        "severity": "Moderate",
        "pathogen": "Fungus (Pseudocercospora vitis)",
        "summary": "Irregular dark brown leaf spots with yellow halos that cause premature grapevine defoliation.",
        "symptoms": [
            "Irregular dull-red to dark-brown spots on leaves, often near margins.",
            "Yellowing around lesions as spots expand and merge.",
            "Premature leaf drying and drop in late summer.",
        ],
        "causes": [
            "Warm, humid late-season weather and overcrowded vine canopies.",
            "Overwintered fungal spores on fallen grape leaves.",
        ],
        "effect_on_crop": "Early leaf loss slows sugar accumulation in ripening grapes and weakens winter hardiness.",
        "treatments": [
            "Remove lower infected leaves and improve canopy airflow through shoot positioning.",
            "Apply protective fungicides when spots first appear.",
        ],
        "pesticides": [
            "Mancozeb 75% WP, Copper oxychloride, or Ziram as per vineyard spray schedule.",
        ],
        "natural_remedies": [
            "Neem oil spray (3-5 ml/L) or baking soda + mild soap solution on small home trellises.",
            "Compost fallen leaves away from the vineyard.",
        ],
        "preventive_measures": [
            "Maintain open canopy trellising and prune excess suckers.",
            "Clean up fallen foliage after autumn leaf drop.",
        ],
        "watering_and_care": [
            "Water at soil level only and avoid excessive nitrogen fertilizer.",
        ],
    },
    "Grape___healthy": _healthy_template(
        "Grape",
        [
            "Use deep, infrequent drip irrigation; avoid wetting leaves and clusters.",
            "Keep canopy well-pruned so sunlight reaches the fruiting zone.",
        ],
    ),
    "Orange___Haunglongbing_(Citrus_greening)": {
        "crop": "Orange (Citrus)",
        "disease_name": "Citrus Greening (Huanglongbing)",
        "is_healthy": False,
        "severity": "Critical",
        "pathogen": "Bacterium (Candidatus Liberibacter asiaticus)",
        "summary": "A serious bacterial disease spread by citrus psyllids causing blotchy yellow mottling and bitter, misshapen fruit.",
        "symptoms": [
            "Asymmetrical 'blotchy mottle' yellowing on leaves (unlike symmetric nutrient deficiency).",
            "Yellowed individual shoots ('yellow dragon') contrasting with green canopy.",
            "Small, lopsided, bitter fruit that stays green at the bottom end.",
        ],
        "causes": [
            "Transmitted by the Asian citrus psyllid insect feeding on young flush shoots.",
            "Propagation from infected budwood.",
        ],
        "effect_on_crop": "Blocks nutrient flow in the tree, causing twig dieback, bitter unmarketable fruit, and eventual tree death.",
        "treatments": [
            "There is no chemical cure for HLB once a tree is systemically infected; consult local agricultural extension immediately.",
            "Control Asian citrus psyllid vectors aggressively to stop spread to healthy trees.",
            "Remove and destroy confirmed heavily declining trees in high-risk orchards.",
        ],
        "pesticides": [
            "Targeted psyllid insecticides (Imidacloprid, Spinetoram, or Pyrethroids) timed around new leaf flush.",
        ],
        "natural_remedies": [
            "Horticultural oil sprays and kaolin clay barriers to deter psyllids.",
            "Release natural predators such as Tamarixia radiata wasps and ladybugs.",
            "Foliar micronutrient sprays (zinc, manganese, boron) help temporarily maintain tree vigor.",
        ],
        "preventive_measures": [
            "Always buy certified disease-free nursery saplings.",
            "Monitor yellow sticky traps weekly for citrus psyllids.",
        ],
        "watering_and_care": [
            "Provide frequent, small drip irrigations and balanced slow-release nutrition to reduce root stress.",
        ],
    },
    "Peach___Bacterial_spot": {
        "crop": "Peach",
        "disease_name": "Peach Bacterial Spot",
        "is_healthy": False,
        "severity": "High",
        "pathogen": "Bacterium (Xanthomonas arboricola pv. pruni)",
        "summary": "Angular purple-brown leaf spots that drop out to leave 'shot-holes', plus pitted fruit lesions.",
        "symptoms": [
            "Small, water-soaked angular spots bounded by leaf veins that turn purple-brown.",
            "Dead centers drop out, creating ragged 'shot-hole' perforations and yellowing leaves.",
            "Cracked, sunken dark spots on developing peaches.",
        ],
        "causes": [
            "Warm, rainy, windy weather driving bacteria into leaf stomata and fruit lenticels.",
            "Sandy soils where wind-blown sand abrades foliage.",
        ],
        "effect_on_crop": "Severe defoliation weakens the tree and scarred peaches lose market value.",
        "treatments": [
            "Apply copper sprays during dormancy and early bud swell.",
            "Prune dead twigs and improve orchard air movement.",
        ],
        "pesticides": [
            "Low-rate Copper hydroxide or Oxytetracycline sprays during shuck-split to cover-spray window (avoid copper burn on sensitive foliage).",
        ],
        "natural_remedies": [
            "Bacillus amyloliquefaciens bio-bactericide applied prior to rain events.",
            "Seaweed extract foliar feed to help strengthen leaf tissue.",
        ],
        "preventive_measures": [
            "Plant bacterial-spot-tolerant peach varieties.",
            "Plant windbreaks on sandy sites to reduce wind-driven rain injury.",
        ],
        "watering_and_care": [
            "Irrigate strictly at the root zone; avoid high-pressure overhead sprinklers.",
            "Avoid excessive nitrogen that produces tender, vulnerable shoots.",
        ],
    },
    "Peach___healthy": _healthy_template(
        "Peach",
        [
            "Water deeply every 7-10 days during fruit sizing, reducing slightly just before harvest for better flavor.",
            "Keep the base weed-free and well-mulched.",
        ],
    ),
    "Pepper,_bell___Bacterial_spot": {
        "crop": "Bell Pepper",
        "disease_name": "Bell Pepper Bacterial Spot",
        "is_healthy": False,
        "severity": "High",
        "pathogen": "Bacterium (Xanthomonas campestris pv. vesicatoria)",
        "summary": "Water-soaked dark spots on pepper leaves and raised scabby blemishes on pods.",
        "symptoms": [
            "Small, water-soaked spots on lower leaves that enlarge and turn dark brown to black.",
            "Leaves develop yellow halos, turn yellow overall, and drop off prematurely.",
            "Raised, rough, wart-like corky scabs appear on bell pepper fruits.",
        ],
        "causes": [
            "Warm (24-30 C), humid weather with rain splash or overhead watering.",
            "Contaminated seeds, infected transplants, or leftover crop debris.",
        ],
        "effect_on_crop": "Leaf drop exposes fruits to sunscald and causes sharp reductions in yield and pod quality.",
        "treatments": [
            "Remove and discard heavily spotted lower leaves early (do not work among wet plants).",
            "Apply copper-based bactericide combined with a protectant fungicide at first symptoms.",
        ],
        "pesticides": [
            "Copper hydroxide (53.8% DF) tank-mixed with Mancozeb (where registered) every 7-10 days during wet weather.",
        ],
        "natural_remedies": [
            "Organic copper soap spray applied in the cool morning hours.",
            "Hot-water seed treatment (50 C for 25 minutes) before planting saved or untreated seeds.",
            "Bacillus subtilis bio-fungicide/bactericide foliar spray.",
        ],
        "preventive_measures": [
            "Use certified disease-free seeds and healthy transplants.",
            "Rotate peppers, tomatoes, and eggplants out of the bed for 2-3 years.",
            "Sanitize stakes, cages, and hands after handling infected plants.",
        ],
        "watering_and_care": [
            "Switch to drip irrigation or base watering; never splash water onto leaves.",
            "Apply straw or plastic mulch to stop soil bacteria from splashing onto lower leaves.",
            "Avoid working in the garden when foliage is wet with dew or rain.",
        ],
    },
    "Pepper,_bell___healthy": _healthy_template(
        "Bell Pepper",
        [
            "Provide consistent, even soil moisture (about 2.5 cm per week) via drip or base watering.",
            "Mulch around plants to prevent blossom-end rot and soil splash.",
        ],
    ),
    "Potato___Early_blight": {
        "crop": "Potato",
        "disease_name": "Potato Early Blight",
        "is_healthy": False,
        "severity": "Moderate",
        "pathogen": "Fungus (Alternaria solani)",
        "summary": "Dark brown leaf spots with concentric 'target-board' rings starting on older lower potato leaves.",
        "symptoms": [
            "Circular to angular dark brown spots with distinctive concentric rings ('bull's-eye' pattern).",
            "Surrounding leaf tissue turns yellow; spots merge and dry out older lower leaves.",
            "Dark, slightly sunken dry rot lesions may develop on tubers.",
        ],
        "causes": [
            "Warm temperatures (24-29 C) alternating with periods of heavy dew or rain.",
            "Nutrient-stressed, nitrogen-deficient, or aging potato plants.",
            "Overwintering spores in potato residue or volunteer weeds like black nightshade.",
        ],
        "effect_on_crop": "Premature loss of foliage halts tuber bulking and reduces potato size and total harvest.",
        "treatments": [
            "Prune away severely blighted lower leaves near the soil.",
            "Apply protective or translaminar fungicides every 7-10 days when spots spread upward.",
        ],
        "pesticides": [
            "Mancozeb 75% WP, Chlorothalonil, or Azoxystrobin / Difenoconazole rotated to avoid resistance.",
        ],
        "natural_remedies": [
            "Neem oil (5 ml/L) or copper octanoate organic spray at early spot appearance.",
            "Baking soda + vegetable oil + mild soap spray as a preventive leaf coating.",
            "Boost soil health with Trichoderma-enriched compost.",
        ],
        "preventive_measures": [
            "Plant certified disease-free seed tubers and practice a 3-year crop rotation.",
            "Destroy volunteer potato plants and solanaceous weeds.",
            "Harvest only after vines have fully died back and tuber skins have cured.",
        ],
        "watering_and_care": [
            "Keep plants well-nourished with balanced nitrogen and potassium to delay susceptibility.",
            "Water at the base in the morning; avoid drought stress followed by heavy soaking.",
            "Hill soil properly around potato stems to protect developing tubers from spores.",
        ],
    },
    "Potato___Late_blight": {
        "crop": "Potato",
        "disease_name": "Potato Late Blight",
        "is_healthy": False,
        "severity": "Critical",
        "pathogen": "Oomycete (Phytophthora infestans)",
        "summary": "A fast-spreading water-mold blight causing dark water-soaked patches with white mold on leaf undersides.",
        "symptoms": [
            "Irregular pale-green to dark water-soaked patches near leaf tips and margins.",
            "White, cottony spore growth visible on the underside of lesions in humid morning air.",
            "Blackened stems and foul-smelling reddish-brown rot beneath tuber skins.",
        ],
        "causes": [
            "Cool, wet, cloudy weather (12-22 C) with high humidity (>90%) or persistent rain.",
            "Wind-borne sporangia from nearby infected potato/tomato fields or infected seed tubers.",
        ],
        "effect_on_crop": "Can kill entire potato fields within 7-10 days and cause severe rotting of stored tubers.",
        "treatments": [
            "Act immediately: remove and bag/burn isolated infected plants before spores spread.",
            "Apply targeted oomycete fungicides immediately if late blight is confirmed in your area.",
            "If vines are heavily blighted near harvest, cut and remove vines 2 weeks before digging tubers.",
        ],
        "pesticides": [
            "Cymoxanil + Mancozeb, Metalaxyl-M + Mancozeb, or Dimethomorph / Fluopicolide per local blight advisories.",
        ],
        "natural_remedies": [
            "Preventive organic copper hydroxide or Bordeaux mixture spray prior to cool wet fronts.",
            "No organic cure exists once late blight is severe; focus on immediate sanitation and roguing.",
        ],
        "preventive_measures": [
            "Never plant saved tubers from a blighted crop or compost blighted foliage.",
            "Choose late-blight-tolerant varieties and space rows along prevailing winds.",
            "Destroy cull piles of discarded potatoes before spring.",
        ],
        "watering_and_care": [
            "Stop overhead irrigation immediately during cool, humid periods.",
            "Hill soil thickly over tubers to block spores washing down from leaves.",
            "Dry harvested tubers thoroughly and inspect carefully before storage.",
        ],
    },
    "Potato___healthy": _healthy_template(
        "Potato",
        [
            "Maintain even moisture during tuber initiation and bulking; avoid waterlogged soil.",
            "Water at the base in the morning and keep tubers covered by hilling soil.",
        ],
    ),
    "Raspberry___healthy": _healthy_template(
        "Raspberry",
        [
            "Provide drip irrigation at the cane base and remove old fruited canes after harvest.",
            "Keep rows narrow for brisk airflow.",
        ],
    ),
    "Soybean___healthy": _healthy_template(
        "Soybean",
        [
            "Ensure adequate moisture during pod set and seed fill without waterlogging.",
            "Rotate annually with corn or small grains.",
        ],
    ),
    "Squash___Powdery_mildew": {
        "crop": "Squash",
        "disease_name": "Squash Powdery Mildew",
        "is_healthy": False,
        "severity": "Moderate",
        "pathogen": "Fungus (Podosphaera xanthii)",
        "summary": "Talcum-like white powdery spots covering upper and lower squash leaves.",
        "symptoms": [
            "Small white powdery circles on older leaves that spread across entire leaf blades and stems.",
            "Affected leaves turn yellow, dry to crisp brown, and collapse.",
        ],
        "causes": [
            "Warm temperatures (20-30 C), high relative humidity, and shaded dense foliage.",
        ],
        "effect_on_crop": "Reduces photosynthesis, exposes fruits to sunscald, and lowers squash sweetness and storage life.",
        "treatments": [
            "Prune away old, heavily coated lower leaves and improve spacing.",
            "Spray both upper and lower leaf surfaces thoroughly.",
        ],
        "pesticides": [
            "Wettable Sulfur, Chlorothalonil, or Myclobutanil rotated every 7-10 days.",
        ],
        "natural_remedies": [
            "Diluted milk spray (1 part milk to 9 parts water) in morning sunlight.",
            "Potassium bicarbonate (4 g/L) or neem oil + mild soap spray.",
        ],
        "preventive_measures": [
            "Plant powdery-mildew-resistant squash varieties.",
            "Avoid overcrowded planting and excess nitrogen fertilizer.",
        ],
        "watering_and_care": [
            "Water deeply at the base; avoid drought stress which worsens powdery mildew impact.",
        ],
    },
    "Strawberry___Leaf_scorch": {
        "crop": "Strawberry",
        "disease_name": "Strawberry Leaf Scorch",
        "is_healthy": False,
        "severity": "Moderate",
        "pathogen": "Fungus (Diplocarpon earliana)",
        "summary": "Irregular purplish spots that merge until strawberry leaves look scorched and dried.",
        "symptoms": [
            "Numerous small, irregular dark-purple spots on upper leaf surfaces.",
            "Spots coalesce into purple-brown blotches; leaf edges curl and appear burned ('scorched').",
        ],
        "causes": [
            "Prolonged wet weather and splashing rain spreading spores from old leaves.",
        ],
        "effect_on_crop": "Weakens strawberry crowns, lowers runner vigor, and reduces berry size and yield.",
        "treatments": [
            "Remove infected outer leaves after harvest and renovate beds.",
            "Apply protective fungicides during spring bloom if wet weather persists.",
        ],
        "pesticides": [
            "Captan 50% WP or Myclobutanil according to berry crop guidelines.",
        ],
        "natural_remedies": [
            "Organic copper spray or neem oil after harvest renovation.",
            "Apply clean straw mulch between rows to prevent soil splash.",
        ],
        "preventive_measures": [
            "Start with certified disease-free strawberry plugs.",
            "Renovate matted beds yearly to prevent overcrowding.",
        ],
        "watering_and_care": [
            "Use drip tape under mulch rather than overhead watering.",
        ],
    },
    "Strawberry___healthy": _healthy_template(
        "Strawberry",
        [
            "Use drip irrigation under clean straw mulch to keep berries clean and dry.",
            "Water consistently during flowering and fruiting.",
        ],
    ),
    "Tomato___Bacterial_spot": {
        "crop": "Tomato",
        "disease_name": "Tomato Bacterial Spot",
        "is_healthy": False,
        "severity": "High",
        "pathogen": "Bacterium (Xanthomonas spp.)",
        "summary": "Greasy dark leaf spots and raised scabby lesions on green and ripe tomatoes.",
        "symptoms": [
            "Small (<3 mm), water-soaked dark brown-to-black spots on leaves that look greasy.",
            "Spots often have thin yellow halos; centers may crack or fall out.",
            "Raised dark scabby spots with white halos appear on green tomato fruits.",
        ],
        "causes": [
            "Warm, rainy weather (24-30 C), wind-driven rain, and overhead watering.",
            "Infected seeds, transplants, or leftover tomato/pepper crop debris.",
        ],
        "effect_on_crop": "Severe leaf drop exposes developing fruits to sunscald and dramatically reduces marketable yield.",
        "treatments": [
            "Remove heavily affected lower leaves and avoid touching wet plants.",
            "Apply copper-based bactericide early before the infection spreads to upper canopy.",
        ],
        "pesticides": [
            "Copper hydroxide or Copper oxychloride (often tank-mixed with Mancozeb where permitted) every 7 days in wet weather.",
        ],
        "natural_remedies": [
            "Organic copper soap spray in early morning or late afternoon.",
            "Bacillus subtilis bio-protectant spray.",
            "Hot-water treat saved seeds (50 C for 25 minutes) prior to sowing.",
        ],
        "preventive_measures": [
            "Use certified disease-free seedlings and rotate away from tomatoes/peppers for 3 years.",
            "Stake and prune tomatoes to keep lower foliage off the ground.",
            "Disinfect garden stakes and cages between seasons.",
        ],
        "watering_and_care": [
            "Water strictly at the base using drip lines or watering cans.",
            "Mulch with dry straw or black plastic to eliminate soil splash.",
        ],
    },
    "Tomato___Early_blight": {
        "crop": "Tomato",
        "disease_name": "Tomato Early Blight",
        "is_healthy": False,
        "severity": "Moderate",
        "pathogen": "Fungus (Alternaria solani)",
        "summary": "Brown target-like concentric-ring lesions starting on the oldest lower tomato leaves.",
        "symptoms": [
            "Dark brown spots up to 1 cm wide with characteristic concentric 'target' rings.",
            "Bright yellow halos surround lesions; lower leaves yellow and drop upward along the stem.",
            "Dark leathery sunken spots near the stem end of tomatoes.",
        ],
        "causes": [
            "Warm, humid conditions, heavy morning dew, and splashing rain.",
            "Fungus surviving in infected soil debris from previous tomato or potato crops.",
        ],
        "effect_on_crop": "Progressive defoliation weakens the plant, lowers fruit count, and leads to sunburned fruit.",
        "treatments": [
            "Prune off yellowing lower leaves up to 25-30 cm above soil level and dispose of them in trash.",
            "Apply protective fungicide sprays at 7-10 day intervals during humid weather.",
        ],
        "pesticides": [
            "Mancozeb 75% WP, Chlorothalonil, or Azoxystrobin per product label.",
        ],
        "natural_remedies": [
            "Neem oil (5 ml/L) or copper fungicide spray every 7 days.",
            "Potassium bicarbonate or compost tea foliar spray to suppress spore germination.",
        ],
        "preventive_measures": [
            "Stake or cage tomatoes and leave generous spacing between plants.",
            "Rotate out of nightshades (tomato, potato, eggplant, pepper) for 2-3 years.",
        ],
        "watering_and_care": [
            "Always water at the soil line in the morning; never wet foliage in the evening.",
            "Lay clean mulch under plants to block spores splashing from soil.",
            "Feed balanced fertilizer so plants stay vigorous during heavy fruiting.",
        ],
    },
    "Tomato___Late_blight": {
        "crop": "Tomato",
        "disease_name": "Tomato Late Blight",
        "is_healthy": False,
        "severity": "Critical",
        "pathogen": "Oomycete (Phytophthora infestans)",
        "summary": "A rapidly spreading blight causing large dark water-soaked leaf blotches, stem rot, and firm brown fruit rot.",
        "symptoms": [
            "Large, irregular, greasy dark green-to-black patches on leaves and stems.",
            "Delicate white downy mold ring around lesion borders on leaf undersides in damp air.",
            "Firm, greasy, copper-brown blotches covering green and ripening tomatoes.",
        ],
        "causes": [
            "Cool, damp, overcast weather (12-22 C) with fog, rain, or >90% humidity.",
            "Airborne spores traveling miles from infected tomatoes or potatoes.",
        ],
        "effect_on_crop": "Can collapse entire tomato plantings in days and ruin every fruit on the vine.",
        "treatments": [
            "Remove and bag infected leaves/plants immediately—never put them in home compost.",
            "Apply a late-blight-targeted fungicide immediately when cool wet weather threatens.",
        ],
        "pesticides": [
            "Cymoxanil + Mancozeb, Chlorothalonil (preventive), or Metalaxyl-M / Mandipropamid.",
        ],
        "natural_remedies": [
            "Organic copper hydroxide spray applied thoroughly before wet weather arrives.",
            "Ensure greenhouse vents/fans run continuously to eliminate leaf condensation.",
        ],
        "preventive_measures": [
            "Grow late-blight-resistant tomato varieties (e.g., Defiant, Mountain Magic, Iron Lady).",
            "Do not plant tomatoes right next to potatoes.",
        ],
        "watering_and_care": [
            "Stop overhead watering immediately; use morning drip irrigation only.",
            "Prune lower suckers to maximize air movement through the canopy.",
        ],
    },
    "Tomato___Leaf_Mold": {
        "crop": "Tomato",
        "disease_name": "Tomato Leaf Mold",
        "is_healthy": False,
        "severity": "Moderate",
        "pathogen": "Fungus (Passalora fulva / Fulvia fulva)",
        "summary": "Pale yellow patches on upper tomato leaves paired with olive-green velvety mold underneath.",
        "symptoms": [
            "Pale greenish-yellow irregular patches on the upper surface of older leaves.",
            "Velvety olive-green to grayish-purple mold on the corresponding leaf underside.",
            "Leaves curl, wither, and drop prematurely from bottom to top.",
        ],
        "causes": [
            "Very high relative humidity (>85%) with poor air circulation, especially in greenhouses or polytunnels.",
        ],
        "effect_on_crop": "Reduces fruit size and yield; flowers may drop during severe outbreaks.",
        "treatments": [
            "Increase greenhouse ventilation immediately and prune excess lower foliage.",
            "Remove and bag moldy lower leaves carefully to avoid shaking spores onto healthy foliage.",
        ],
        "pesticides": [
            "Chlorothalonil, Mancozeb, or Difenoconazole foliar sprays where approved for greenhouse/field tomatoes.",
        ],
        "natural_remedies": [
            "Organic copper spray or potassium bicarbonate spray targeting leaf undersides.",
            "Bacillus subtilis bio-fungicide.",
        ],
        "preventive_measures": [
            "Space plants generously and run circulation fans in greenhouses.",
            "Select leaf-mold-resistant tomato hybrids.",
        ],
        "watering_and_care": [
            "Water early in the morning at the soil line so greenhouse humidity drops before nightfall.",
            "Avoid evening irrigation that causes overnight condensation on leaves.",
        ],
    },
    "Tomato___Septoria_leaf_spot": {
        "crop": "Tomato",
        "disease_name": "Tomato Septoria Leaf Spot",
        "is_healthy": False,
        "severity": "High",
        "pathogen": "Fungus (Septoria lycopersici)",
        "summary": "Many small circular spots with dark borders and light gray centers dotted with black specks.",
        "symptoms": [
            "Numerous small (2-3 mm) circular spots with dark brown rims and pale tan/gray centers.",
            "Tiny black fruiting bodies visible inside spot centers under close inspection.",
            "Starts on lowest leaves after fruit set and rapidly yellows and defoliates plants upward.",
        ],
        "causes": [
            "Warm, wet weather and splashing rain/irrigation water.",
            "Overwintering spores on tomato stakes, weeds (horse nettle), and crop residue.",
        ],
        "effect_on_crop": "Heavy defoliation weakens plants and leaves tomatoes exposed to sunscald.",
        "treatments": [
            "Snip off spotted lower leaves immediately and wash hands/tools afterward.",
            "Apply protective fungicides every 7-10 days during wet weather.",
        ],
        "pesticides": [
            "Chlorothalonil or Mancozeb 75% WP applied thoroughly to upper and lower leaf surfaces.",
        ],
        "natural_remedies": [
            "Copper fungicide (organic approved) or neem oil spray at first spot detection.",
        ],
        "preventive_measures": [
            "Mulch heavily beneath tomatoes and rotate crops every 3 years.",
            "Clean stakes and cages with soapy water or diluted bleach after harvest.",
        ],
        "watering_and_care": [
            "Drip irrigate only; never spray water from overhead.",
        ],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "crop": "Tomato",
        "disease_name": "Tomato Two-Spotted Spider Mite",
        "is_healthy": False,
        "severity": "Moderate",
        "pathogen": "Pest (Tetranychus urticae)",
        "summary": "Tiny sap-sucking mites causing fine yellow stippling, bronzed leaves, and delicate webbing.",
        "symptoms": [
            "Tiny yellow/white pinpoint speckles ('stippling') across upper leaf surfaces.",
            "Fine silken webbing underneath leaves and between stems in heavy infestations.",
            "Leaves bronze, dry out, and drop during hot dry weather.",
        ],
        "causes": [
            "Hot, dry, dusty summer weather and overuse of broad-spectrum insecticides that kill natural predators.",
        ],
        "effect_on_crop": "Severe sap loss stunts plants, drops blossoms, and reduces tomato fruit yield.",
        "treatments": [
            "Spray undersides of leaves with a strong jet of plain water to dislodge mites.",
            "Apply targeted miticide or insecticidal soap directly onto leaf undersides.",
        ],
        "pesticides": [
            "Abamectin or Spiromesifen (miticides—avoid broad-spectrum pyrethroids which worsen mite outbreaks).",
        ],
        "natural_remedies": [
            "Insecticidal potassium salts of fatty acids or cold-pressed neem oil (5 ml/L) every 5-7 days.",
            "Release predatory mites (Phytoseiulus persimilis) in greenhouses.",
        ],
        "preventive_measures": [
            "Keep field edges dust-free and avoid unnecessary broad-spectrum insecticides.",
        ],
        "watering_and_care": [
            "Maintain consistent root moisture—drought-stressed plants attract spider mites rapidly.",
        ],
    },
    "Tomato___Target_Spot": {
        "crop": "Tomato",
        "disease_name": "Tomato Target Spot",
        "is_healthy": False,
        "severity": "Moderate",
        "pathogen": "Fungus (Corynespora cassiicola)",
        "summary": "Dark brown necrotic spots with concentric rings on leaves and pitted sunken spots on fruit.",
        "symptoms": [
            "Pinpoint dark spots enlarging into brown lesions with subtle concentric rings and yellow halos.",
            "Leaves yellow and drop prematurely inside dense canopies.",
            "Small sunken brown craters on green or ripe tomatoes.",
        ],
        "causes": [
            "Warm temperatures (20-28 C) and prolonged leaf wetness in dense tomato canopies.",
        ],
        "effect_on_crop": "Defoliation reduces fruit fill and fruit lesions cause post-harvest rot.",
        "treatments": [
            "Prune lower suckers to improve airflow and remove heavily spotted leaves.",
            "Apply protectant fungicides when lesions progress above lower leaves.",
        ],
        "pesticides": [
            "Chlorothalonil, Mancozeb, or Azoxystrobin rotated according to label instructions.",
        ],
        "natural_remedies": [
            "Copper octanoate or Bacillus subtilis bio-fungicide sprays.",
        ],
        "preventive_measures": [
            "Space plants widely, stake properly, and rotate crops.",
        ],
        "watering_and_care": [
            "Water at the root zone in the morning only.",
        ],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "crop": "Tomato",
        "disease_name": "Tomato Yellow Leaf Curl Virus (TYLCV)",
        "is_healthy": False,
        "severity": "Critical",
        "pathogen": "Virus (Begomovirus, transmitted by Whiteflies)",
        "summary": "A whitefly-transmitted viral disease causing upward leaf cupping, yellowing margins, and severe stunting.",
        "symptoms": [
            "Young upper leaves curl sharply upward and inward like tiny cups.",
            "Leaf margins turn bright yellow while veins stay puckered and small.",
            "Plants become bushy, severely stunted, and drop most flowers.",
        ],
        "causes": [
            "Silverleaf whitefly (Bemisia tabaci) feeding and transmitting the virus from infected weeds or crops.",
        ],
        "effect_on_crop": "Plants infected early produce almost zero marketable tomatoes.",
        "treatments": [
            "No chemical cures a virus once inside the plant: uproot and bag infected plants early to protect neighbors.",
            "Control whiteflies promptly to halt transmission across the field.",
        ],
        "pesticides": [
            "Whitefly control: Imidacloprid, Thiamethoxam, or Pyriproxyfen (rotate modes of action; follow bee-safety labels).",
        ],
        "natural_remedies": [
            "Hang yellow sticky traps around tomato rows to monitor and trap whiteflies.",
            "Spray neem oil or insecticidal soap thoroughly on leaf undersides.",
            "Use fine insect-proof netting over seedling nurseries.",
        ],
        "preventive_measures": [
            "Plant TYLCV-resistant tomato varieties.",
            "Use reflective silver mulch to repel whiteflies.",
            "Remove nightshade weeds around field borders.",
        ],
        "watering_and_care": [
            "Keep remaining healthy plants well-nourished and hydrated; sanitize hands after roguing infected plants.",
        ],
    },
    "Tomato___Tomato_mosaic_virus": {
        "crop": "Tomato",
        "disease_name": "Tomato Mosaic Virus (ToMV)",
        "is_healthy": False,
        "severity": "High",
        "pathogen": "Virus (Tobamovirus)",
        "summary": "A hardy contact-transmitted virus causing light-and-dark green mottling and distorted fern-like leaves.",
        "symptoms": [
            "Light green and dark green mottled ('mosaic') patches on tomato leaves.",
            "Narrow, twisted, or fern-like young leaves.",
            "Uneven ripening or internal browning inside tomato fruits.",
        ],
        "causes": [
            "Easily spread by hands, pruning tools, clothing, and tobacco products; survives on dry seeds and debris.",
        ],
        "effect_on_crop": "Reduces fruit count and causes blotchy, poor-quality tomatoes.",
        "treatments": [
            "Remove and destroy infected plants immediately (do not compost).",
            "Wash hands thoroughly with soap and skim milk or 10% trisodium phosphate before handling healthy plants.",
        ],
        "pesticides": [
            "Chemical fungicides and insecticides do NOT cure viral infections.",
        ],
        "natural_remedies": [
            "Dip pruning shears in skim milk solution or 70% alcohol between plants to inactivate viral particles.",
            "Remove susceptible weeds around beds.",
        ],
        "preventive_measures": [
            "Grow ToMV-resistant tomato cultivars (marked 'TMV' or 'ToMV' on seed packets).",
            "Never handle tomato plants after touching cigarettes or tobacco products without washing hands.",
        ],
        "watering_and_care": [
            "Use drip irrigation and minimize unnecessary brushing against foliage.",
        ],
    },
    "Tomato___healthy": _healthy_template(
        "Tomato",
        [
            "Water deeply and evenly at the soil base 2-3 times per week (about 2.5-4 cm/week).",
            "Apply straw or organic mulch to keep moisture steady and prevent soil splash.",
            "Prune bottom leaves touching the soil as the plant grows.",
        ],
    ),
}


def format_class_label(raw_label: str) -> str:
    """Convert a PlantVillage folder name into a clean human-readable name."""
    if raw_label in DISEASE_ADVISORY:
        return DISEASE_ADVISORY[raw_label]["disease_name"]
    parts = raw_label.split("___")
    if len(parts) == 2:
        crop = parts[0].replace("_", " ").replace(",", "").strip()
        cond = parts[1].replace("_", " ").strip()
        return f"{crop} - {cond.title()}"
    return raw_label.replace("_", " ").strip()


def get_disease_advisory(raw_label: str) -> Dict[str, Any]:
    """Return full advisory dictionary for a predicted class label."""
    if raw_label in DISEASE_ADVISORY:
        return DISEASE_ADVISORY[raw_label]

    # Graceful fallback for any custom dataset class not in the default 38 PlantVillage classes
    parts = raw_label.split("___")
    crop = parts[0].replace("_", " ").strip() if len(parts) >= 1 else "Crop"
    condition = parts[1].replace("_", " ").strip() if len(parts) >= 2 else raw_label.replace("_", " ").strip()
    is_healthy = "healthy" in condition.lower()
    if is_healthy:
        return _healthy_template(
            crop,
            [
                "Water consistently at the root zone early in the day.",
                "Maintain good airflow and routine crop inspection.",
            ],
        )
    return {
        "crop": crop,
        "disease_name": f"{crop} {condition.title()}",
        "is_healthy": False,
        "severity": "Moderate",
        "pathogen": "See local agricultural extension for lab confirmation",
        "summary": f"Detected signs consistent with {condition} on {crop}.",
        "symptoms": [
            f"Visible foliar abnormalities matching {condition} patterns.",
        ],
        "causes": [
            "Fungal, bacterial, or environmental stress factors common to this crop.",
        ],
        "effect_on_crop": "Untreated foliar stress can lower photosynthesis and harvest yield.",
        "treatments": [
            "Remove severely affected leaves and sanitize tools.",
            "Consult a local agronomist before applying targeted crop protection.",
        ],
        "pesticides": [
            "Use only crop-registered fungicides or bactericides recommended by local extension services.",
        ],
        "natural_remedies": [
            "Neem oil foliar spray and organic compost mulching.",
        ],
        "preventive_measures": [
            "Rotate crops and avoid overhead watering.",
        ],
        "watering_and_care": [
            "Irrigate at soil level during morning hours.",
        ],
    }
