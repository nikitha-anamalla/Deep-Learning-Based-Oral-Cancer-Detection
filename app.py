from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import os
from PIL import Image, ImageOps
import numpy as np
from tensorflow.keras.models import load_model
from werkzeug.security import generate_password_hash, check_password_hash
import cv2
import re
import random

app = Flask(__name__)
app.secret_key = os.urandom(24)

# Load model
model = load_model('MobileNetV2_oral_cancer.h5')

class_names = ['benign', 'malignant', 'normal']

users = {}

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024

app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Create upload directory if it doesn't exist
os.makedirs('static/uploads', exist_ok=True)

# Enhanced Chatbot Knowledge Base
COMPREHENSIVE_RESPONSES = {
    # Oral Cancer Basics
    "oral_cancer_definition": [
        "Oral cancer is a type of head and neck cancer that develops in any part of the mouth or throat. It includes cancers of the lips, tongue, cheeks, floor of the mouth, hard and soft palate, sinuses, and pharynx. Most oral cancers are squamous cell carcinomas.",
        "Oral cancer refers to malignant tumors that form in the oral cavity or oropharynx. It's the 6th most common cancer worldwide, with over 350,000 new cases annually. Early detection is crucial as it significantly improves survival rates."
    ],
    
    # Symptoms - Comprehensive
    "symptoms_early": [
        "Early symptoms of oral cancer include: persistent mouth sores that don't heal within 2-3 weeks, small white or red patches (leukoplakia or erythroplakia), unexplained bleeding in the mouth, numbness in tongue or lips, and difficulty moving jaw or tongue.",
        "Watch for these early warning signs: painless ulcers that persist, changes in voice or speech, loose teeth without dental cause, difficulty swallowing, and persistent bad breath despite good oral hygiene."
    ],
    
    "symptoms_advanced": [
        "Advanced oral cancer symptoms include: severe pain in mouth or throat, dramatic weight loss, difficulty opening mouth (trismus), swollen lymph nodes in neck, persistent ear pain, and changes in bite or denture fit.",
        "Late-stage symptoms may include: visible lumps or masses, severe difficulty eating or speaking, chronic sore throat, facial swelling, and pain radiating to the ear."
    ],
    
    # Types and Classifications
    "benign_detailed": [
        "Benign oral lesions are non-cancerous growths that don't spread to other parts of the body. Common types include: fibromas (smooth, painless bumps), lipomas (soft, fatty lumps), mucoceles (fluid-filled cysts), papillomas (wart-like growths), and granulomas (inflammatory tissue).",
        "Benign lesions characteristics: well-defined borders, slow growth, don't invade surrounding tissues, usually painless, and have excellent prognosis with simple treatment. However, some can transform into malignant lesions over time."
    ],
    
    "malignant_detailed": [
        "Malignant oral lesions are cancerous growths that can spread (metastasize) to other parts of the body. Types include: squamous cell carcinoma (90% of oral cancers), adenocarcinoma, mucoepidermoid carcinoma, and lymphomas.",
        "Malignant characteristics: irregular borders, rapid growth, can invade nearby tissues and bones, may cause pain and bleeding, can spread to lymph nodes and distant organs. Requires immediate aggressive treatment."
    ],
    
    "precancer_detailed": [
        "Pre-cancerous lesions are abnormal tissue changes that may develop into cancer. Main types: Leukoplakia (white patches that can't be wiped off), Erythroplakia (red patches - higher cancer risk), Oral lichen planus, and Actinic cheilitis (sun-damaged lips).",
        "Pre-cancerous lesions have varying transformation rates: Erythroplakia has 14-50% cancer risk, Leukoplakia has 5-25% risk. Regular monitoring and early intervention can prevent cancer development."
    ],
    
    # Risk Factors - Detailed
    "tobacco_risk": [
        "Tobacco use is the #1 risk factor for oral cancer, increasing risk by 5-25 times. This includes cigarettes, cigars, pipes, chewing tobacco, snuff, and betel quid. Even smokeless tobacco causes oral cancer, particularly in areas where it's held in the mouth.",
        "Tobacco contains over 70 known carcinogens that directly damage oral tissues. The risk increases with duration and amount of use. Quitting tobacco reduces risk significantly - within 5 years, risk drops to nearly that of non-users."
    ],
    
    "alcohol_risk": [
        "Heavy alcohol consumption increases oral cancer risk by 3-9 times. Alcohol acts as a solvent, allowing carcinogens to penetrate oral tissues more easily. The risk is dose-dependent - more alcohol means higher risk.",
        "Alcohol and tobacco together have a synergistic effect, increasing cancer risk by 15-30 times compared to non-users. Even moderate drinking (2+ drinks daily) increases risk, especially when combined with poor nutrition."
    ],
    
    "hpv_risk": [
        "Human Papillomavirus (HPV), particularly HPV-16 and HPV-18, causes about 25% of oral cancers, especially in the throat and tongue base. HPV-positive oral cancers are increasing, particularly in younger adults.",
        "HPV-related oral cancers have different characteristics: often occur in non-smokers, affect younger people, have better treatment response, and are linked to oral sexual activity. HPV vaccination can prevent these cancers."
    ],
    
    # Prevention - Comprehensive
    "prevention_lifestyle": [
        "Lifestyle prevention strategies: Avoid all tobacco products, limit alcohol consumption (no more than 1-2 drinks daily), eat a diet rich in fruits and vegetables (5+ servings daily), maintain good oral hygiene, and protect lips from sun exposure with SPF 15+ lip balm.",
        "Additional prevention: Get regular dental checkups every 6 months, perform monthly self-examinations, maintain a healthy weight, exercise regularly, and consider HPV vaccination if eligible (ages 9-45)."
    ],
    
    "diet_prevention": [
        "Anti-cancer diet recommendations: Eat plenty of antioxidant-rich foods (berries, leafy greens, tomatoes), consume omega-3 fatty acids (fish, walnuts), include cruciferous vegetables (broccoli, cauliflower), and limit processed meats and sugary foods.",
        "Specific nutrients that may reduce oral cancer risk: Vitamin C, Vitamin E, Beta-carotene, Folate, and Lycopene. Green tea contains polyphenols that may have protective effects against oral cancer."
    ],
    
    # Treatment Options
    "treatment_surgery": [
        "Surgical treatment options depend on cancer stage and location: Wide local excision (removing tumor with healthy margins), Mohs surgery (precise removal), Glossectomy (tongue removal - partial or total), Mandibulectomy (jaw removal), and Neck dissection (lymph node removal).",
        "Reconstructive surgery may be needed after tumor removal: Skin grafts, tissue flaps, dental implants, and prosthetic devices. Modern techniques focus on preserving function and appearance while ensuring complete cancer removal."
    ],
    
    "treatment_radiation": [
        "Radiation therapy uses high-energy beams to kill cancer cells. Types include: External beam radiation (most common), Brachytherapy (internal radiation), and Intensity-modulated radiation therapy (IMRT) for precise targeting.",
        "Radiation side effects: Dry mouth (xerostomia), difficulty swallowing, taste changes, skin irritation, and increased infection risk. Most side effects are temporary, but some may be permanent."
    ],
    
    "treatment_chemotherapy": [
        "Chemotherapy uses drugs to kill cancer cells throughout the body. Common drugs for oral cancer: Cisplatin, Carboplatin, 5-Fluorouracil (5-FU), and Docetaxel. Often combined with radiation (chemoradiation).",
        "Chemotherapy side effects: Nausea, vomiting, hair loss, fatigue, increased infection risk, and mouth sores. Newer targeted therapies like Cetuximab may have fewer side effects."
    ],
    
    # Staging and Prognosis
    "staging_system": [
        "Oral cancer staging uses the TNM system: T (tumor size/extent), N (lymph node involvement), M (metastasis). Stages range from I (early) to IV (advanced). Stage determines treatment approach and prognosis.",
        "Stage-specific 5-year survival rates: Stage I: 80-90%, Stage II: 65-80%, Stage III: 50-65%, Stage IV: 25-50%. Early detection dramatically improves outcomes."
    ],
    
    # Self-Examination
    "self_exam_detailed": [
        "Monthly self-examination steps: 1) Wash hands and use good lighting, 2) Remove dentures if applicable, 3) Look and feel lips inside and out, 4) Examine gums and cheeks, 5) Check tongue (top, bottom, sides), 6) Feel floor of mouth and roof, 7) Check throat and neck for lumps.",
        "What to look for during self-exam: Sores that don't heal, white or red patches, lumps or thickening, bleeding, numbness, difficulty moving tongue or jaw, and changes in voice. Use a mirror and flashlight for better visibility."
    ],
    
    # Specific Conditions
    "leukoplakia": [
        "Leukoplakia appears as white patches that cannot be wiped off. It's the most common pre-cancerous lesion, affecting 1-5% of adults. Causes include tobacco use, alcohol, chronic irritation, and viral infections.",
        "Leukoplakia management: Eliminate irritants (tobacco, alcohol), biopsy for diagnosis, regular monitoring, and possible surgical removal. About 5-25% may transform to cancer, especially if dysplasia is present."
    ],
    
    "erythroplakia": [
        "Erythroplakia appears as red, velvety patches in the mouth. It's less common than leukoplakia but has higher cancer transformation risk (14-50%). Often found on floor of mouth, tongue, and soft palate.",
        "Erythroplakia requires immediate evaluation and biopsy due to high malignant potential. Treatment usually involves surgical removal and close follow-up monitoring."
    ],
    
    # Age and Demographics
    "age_demographics": [
        "Oral cancer traditionally affects people over 40, with average age at diagnosis being 62. However, HPV-related oral cancers are increasing in younger adults (20s-40s). Men are twice as likely to develop oral cancer as women.",
        "Demographic trends: Rates are highest in developing countries due to tobacco and betel nut use. In developed countries, rates are declining in older adults but increasing in younger adults due to HPV."
    ],
    
    # Recovery and Follow-up
    "recovery_process": [
        "Recovery timeline varies by treatment: Surgery recovery: 2-6 weeks, Radiation therapy: 2-6 months for side effects to resolve, Chemotherapy: Several months. Full recovery may take 6-12 months or longer.",
        "Follow-up care includes: Regular oncology visits (every 3-6 months initially), imaging studies, blood tests, speech/swallowing therapy if needed, nutritional support, and psychological counseling."
    ],
    
    # Support and Resources
    "support_resources": [
        "Support resources for oral cancer patients: American Cancer Society, Oral Cancer Foundation, Support groups (online and in-person), Social workers, Nutritionists, Speech therapists, and Mental health counselors.",
        "Practical support: Transportation assistance, Financial aid programs, Wig and prosthetic services, Home healthcare, and Caregiver support programs."
    ]
}

# Question patterns and their corresponding response categories
QUESTION_PATTERNS = {
    # Basic questions
    r'what is oral cancer|define oral cancer|oral cancer definition': 'oral_cancer_definition',
    r'symptoms|signs|warning signs|what to look for': 'symptoms_early',
    r'early symptoms|first signs|initial symptoms': 'symptoms_early',
    r'advanced symptoms|late symptoms|severe symptoms': 'symptoms_advanced',
    
    # Types
    r'benign|non.?cancerous|non.?malignant': 'benign_detailed',
    r'malignant|cancerous|cancer': 'malignant_detailed',
    r'pre.?cancer|precancer|pre.?malignant': 'precancer_detailed',
    
    # Risk factors
    r'tobacco|smoking|cigarette|chewing tobacco': 'tobacco_risk',
    r'alcohol|drinking|beer|wine': 'alcohol_risk',
    r'hpv|human papillomavirus|virus': 'hpv_risk',
    
    # Prevention
    r'prevent|prevention|avoid|reduce risk': 'prevention_lifestyle',
    r'diet|food|nutrition|eat': 'diet_prevention',
    
    # Treatment
    r'surgery|surgical|operation': 'treatment_surgery',
    r'radiation|radiotherapy': 'treatment_radiation',
    r'chemotherapy|chemo|drugs': 'treatment_chemotherapy',
    
    # Staging and prognosis
    r'stage|staging|prognosis|survival|outlook': 'staging_system',
    
    # Self-examination
    r'self.?exam|check myself|examine|inspection': 'self_exam_detailed',
    
    # Specific conditions
    r'leukoplakia|white patch': 'leukoplakia',
    r'erythroplakia|red patch': 'erythroplakia',
    
    # Demographics
    r'age|demographics|who gets|statistics': 'age_demographics',
    
    # Recovery
    r'recovery|healing|after treatment|follow.?up': 'recovery_process',
    
    # Support
    r'support|help|resources|assistance': 'support_resources'
}

# Conversation starters and responses
GREETINGS = [
    "Hello! I'm your oral cancer assistant. I can help you understand oral cancer, symptoms, prevention, treatment options, and answer questions about your results. What would you like to know?",
    "Hi there! I'm here to provide information about oral cancer, help explain different types of lesions, discuss prevention strategies, and answer any questions you might have. How can I assist you today?",
    "Welcome! I'm your AI assistant specializing in oral cancer information. I can explain symptoms, risk factors, prevention methods, treatment options, and help you understand your screening results. What interests you most?"
]

HELP_RESPONSES = [
    """I can help you with comprehensive information about:

🔍 **Oral Cancer Basics**
* What is oral cancer and types of lesions
* Symptoms and warning signs (early and advanced)
* Risk factors and causes

🛡️ **Prevention & Detection**
* Prevention strategies and lifestyle changes
* Self-examination techniques
* When to see a healthcare professional

🏥 **Treatment & Care**
* Treatment options (surgery, radiation, chemotherapy)
* Recovery process and follow-up care
* Support resources and assistance

📊 **Your Results**
* Explanation of AI predictions
* Understanding confidence scores
* Next steps based on results

Just ask me anything! For example: "What are early symptoms?" or "How can I prevent oral cancer?" """,

    """I'm equipped to answer questions about:

**Medical Information:**
* Oral cancer types and classifications
* Symptoms, risk factors, and causes
* Prevention strategies and screening
* Treatment options and recovery

**Your AI Results:**
* Understanding your prediction results
* Confidence scores and what they mean
* When to seek professional medical advice

**Practical Guidance:**
* Self-examination techniques
* Lifestyle modifications for prevention
* Support resources and next steps

Feel free to ask specific questions or request detailed explanations on any topic!"""
]

def get_enhanced_chatbot_response(user_message):
    """Enhanced chatbot with comprehensive responses"""
    user_message = user_message.lower().strip()
    
    # Handle empty messages
    if not user_message:
        return "I didn't receive your message. Please ask me anything about oral cancer!"
    
    # Greetings
    if any(word in user_message for word in ['hello', 'hi', 'hey', 'good morning', 'good afternoon', 'good evening', 'start']):
        return random.choice(GREETINGS)
    
    # Help requests
    if any(word in user_message for word in ['help', 'what can you do', 'assist', 'support', 'guide', 'menu']):
        return random.choice(HELP_RESPONSES)
    
    # Thanks
    if any(word in user_message for word in ['thank', 'thanks', 'appreciate', 'grateful']):
        return random.choice([
            "You're very welcome! I'm here whenever you need information about oral cancer or have questions about your results.",
            "Happy to help! Remember, early detection and prevention are key to oral health. Feel free to ask more questions anytime.",
            "Glad I could assist! Don't hesitate to reach out if you have more questions about oral cancer or need clarification on anything."
        ])
    
    # Goodbye
    if any(word in user_message for word in ['bye', 'goodbye', 'see you', 'exit', 'quit']):
        return random.choice([
            "Take care! Remember to perform regular self-examinations and maintain good oral hygiene. Consult healthcare professionals if you notice any concerning changes.",
            "Goodbye! Stay vigilant about your oral health and don't hesitate to seek professional medical advice when needed.",
            "See you later! Keep up with regular dental checkups and healthy lifestyle choices for optimal oral health."
        ])
    
    # Pattern matching for specific topics
    for pattern, response_key in QUESTION_PATTERNS.items():
        if re.search(pattern, user_message):
            if response_key in COMPREHENSIVE_RESPONSES:
                return random.choice(COMPREHENSIVE_RESPONSES[response_key])
    
    # Prediction/Result specific questions
    if any(word in user_message for word in ['prediction', 'result', 'analysis', 'diagnosis', 'ai said', 'model said']):
        return """I can help explain your AI prediction results! Our system classifies oral images into four categories:

🟢 **Normal**: Healthy oral tissue with typical appearance
* Continue regular oral hygiene and dental checkups
* Perform monthly self-examinations

🔵 **Benign Lesions**: Non-cancerous growths
* Generally not dangerous but should be monitored
* Consider professional evaluation for peace of mind
* Watch for any changes in size, color, or texture

🟡 **Pre-cancerous**: Abnormal tissue that may become cancerous
* Requires prompt medical evaluation
* Early intervention can prevent cancer development
* Don't delay - see an oral surgeon or oncologist

🔴 **Malignant**: Potentially cancerous tissue
* Seek immediate medical attention
* Contact an oncologist, oral surgeon, or your doctor
* Early treatment significantly improves outcomes

 This AI is a screening tool only. Always consult healthcare professionals for proper diagnosis and treatment planning."""
    
    # When to see doctor
    if any(word in user_message for word in ['doctor', 'medical', 'physician', 'dentist', 'when to see', 'should i see']):
        return """You should see a healthcare professional if you experience:

🚨 **Immediate Medical Attention Needed:**
* Mouth sores that don't heal within 2-3 weeks
* Persistent pain or tenderness in mouth/throat
* Difficulty swallowing or chewing
* Unexplained bleeding in the mouth
* Loose teeth without dental cause
* White or red patches that don't disappear
* Lumps or thickening in mouth, throat, or neck
* Changes in voice lasting more than 2 weeks

👨‍⚕️ **Which Healthcare Provider:**
* **Dentist**: First line for oral health concerns
* **Oral Surgeon**: Specializes in mouth and jaw surgery
* **ENT Doctor**: Ear, nose, and throat specialist
* **Oncologist**: Cancer specialist for confirmed cases
* **Primary Care Doctor**: Can provide referrals

⚡ **For AI Predictions:**
* **Malignant or Pre-cancerous**: Seek immediate evaluation
* **Benign**: Schedule routine professional assessment
* **Normal**: Continue regular dental checkups

Remember: Early detection saves lives. When in doubt, get it checked out!"""
    
    # Specific symptom questions
    if any(word in user_message for word in ['pain', 'sore', 'ulcer', 'bump', 'lump', 'patch', 'bleeding']):
        return """Common oral cancer symptoms to watch for:

**Early Warning Signs:**
* Persistent mouth sores (lasting 2+ weeks)
* Small white or red patches
* Unexplained bleeding
* Numbness in tongue or lips
* Difficulty moving jaw or tongue
* Changes in voice or speech
* Loose teeth without dental cause

**Advanced Symptoms:**
* Severe pain in mouth or throat
* Difficulty opening mouth
* Swollen lymph nodes in neck
* Dramatic weight loss
* Persistent ear pain
* Visible lumps or masses

**What Makes Symptoms Concerning:**
* Duration: Lasting more than 2-3 weeks
* Progression: Getting worse over time
* Multiple symptoms: Several symptoms together
* No obvious cause: Not related to injury or dental work

 Not all mouth problems are cancer. Many conditions can cause similar symptoms. However, persistent symptoms warrant professional evaluation for proper diagnosis."""
    
    # Age-related questions
    if any(word in user_message for word in ['age', 'young', 'old', 'children', 'kids', 'elderly']):
        return """Oral Cancer and Age:

**Traditional Pattern:**
* Most common after age 40
* Average diagnosis age: 62 years
* Risk increases with age due to cumulative exposure

**Changing Demographics:**
* HPV-related oral cancers increasing in younger adults (20s-40s)
* These often occur in non-smokers
* Better treatment response than traditional oral cancers

**Gender Differences:**
* Men: 2x more likely than women
* Gap is narrowing due to changing lifestyle patterns
* Women's rates increasing due to increased tobacco/alcohol use

**Age-Specific Recommendations:**
* **Under 40**: Focus on HPV prevention, avoid tobacco/alcohol
* **40-65**: Regular screenings, lifestyle modifications
* **Over 65**: Frequent dental checkups, monitor for changes

**Children and Oral Cancer:**
* Very rare in children
* Usually different types (sarcomas, lymphomas)
* Often related to genetic conditions or previous radiation

Remember: Age is just one risk factor. Anyone can develop oral cancer, so stay vigilant regardless of age!"""
    
    # Lifestyle questions
    if any(word in user_message for word in ['lifestyle', 'habits', 'daily', 'routine', 'healthy']):
        return """Healthy Lifestyle for Oral Cancer Prevention:

**🚭 Tobacco Cessation:**
* Quit all forms of tobacco (smoking, chewing, snuff)
* Risk drops significantly within 5 years of quitting
* Use cessation aids: patches, gum, medications, counseling

**🍷 Alcohol Moderation:**
* Limit to 1 drink/day (women) or 2 drinks/day (men)
* Avoid binge drinking
* Consider alcohol-free days each week

**🥗 Healthy Diet:**
* 5+ servings of fruits and vegetables daily
* Include antioxidant-rich foods (berries, leafy greens)
* Omega-3 fatty acids (fish, walnuts)
* Limit processed meats and sugary foods

**🦷 Oral Hygiene:**
* Brush twice daily with fluoride toothpaste
* Floss daily
* Use antimicrobial mouthwash
* Replace toothbrush every 3-4 months

**☀️ Sun Protection:**
* Use SPF 15+ lip balm
* Wear wide-brimmed hats
* Avoid peak sun hours (10 AM - 4 PM)

**🏥 Regular Care:**
* Dental checkups every 6 months
* Professional cleanings
* Discuss risk factors with your dentist
* Monthly self-examinations

**💪 General Health:**
* Maintain healthy weight
* Exercise regularly
* Manage stress
* Get adequate sleep
* Stay hydrated"""
    
    # Default response with suggestions
    return f"""I understand you're asking about "{user_message}" but I need a bit more context to provide the most helpful information.

Here are some ways you can ask me questions:

**About Symptoms:**
* "What are the early symptoms of oral cancer?"
* "Should I be worried about this sore in my mouth?"

**About Prevention:**
* "How can I prevent oral cancer?"
* "What foods should I eat to reduce my risk?"

**About Treatment:**
* "What are the treatment options for oral cancer?"
* "What happens during oral cancer surgery?"

**About Your Results:**
* "What does my prediction result mean?"
* "Should I see a doctor based on my results?"

**About Risk Factors:**
* "Does smoking cause oral cancer?"
* "Am I at risk for oral cancer?"

Feel free to rephrase your question or ask about any specific aspect of oral cancer that interests you!"""

# Rest of your Flask routes remain the same...
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def import_and_predict(image_path, model):
    image = Image.open(image_path).convert('RGB')
    size = (224, 224)
    image = ImageOps.fit(image, size, Image.LANCZOS)
    img = np.asarray(image)
    img = img / 255.0

    img_reshape = np.expand_dims(img, axis=0)
    predictions = model.predict(img_reshape)

    predicted_class_idx = np.argmax(predictions)
    predicted_class = class_names[predicted_class_idx]
    confidence = float(predictions[0][predicted_class_idx])

    return predicted_class, confidence

# Routes
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        if username in users:
            flash('Username already exists', 'error')
            return redirect(url_for('signup'))
        
        hashed_password = generate_password_hash(password)
        users[username] = hashed_password
        flash('Signup successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        if username in users and check_password_hash(users[username], password):
            session['username'] = username
            flash(f'Welcome back, {username}!', 'success')
            return redirect(url_for('predict'))
        else:
            flash('Invalid username or password', 'error')
            return redirect(url_for('login'))
    
    return render_template('login.html')

@app.route('/index')
def index():
    if 'username' in session:
        return render_template('index.html')
    else:
        return redirect(url_for('login'))

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'username' not in session:
        flash('Please login to access the detection system.', 'error')
        return redirect(url_for('login'))
        
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file selected', 'error')
            return redirect(url_for('predict'))
            
        file = request.files['file']
        
        if file.filename == '':
            flash('No file selected', 'error')
            return redirect(url_for('predict'))
        
        if file and allowed_file(file.filename):
            try:
                file_path = os.path.join('static/uploads', file.filename)
                file.save(file_path)
                
                predicted_class, accuracy = import_and_predict(file_path, model)
                
                # Generate different color space images
                real_image_path = f'/static/uploads/{file.filename}'
                
                image = Image.open(file_path)
                rgb_image = image.convert('RGB')
                rgb_image.save(f'static/uploads/rgb_{file.filename}')
                
                img = cv2.imread(file_path)
                
                hsv_image = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                cv2.imwrite(f'static/uploads/hsv_{file.filename}', hsv_image)
                
                ycbcr_image = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
                cv2.imwrite(f'static/uploads/ycbcr_{file.filename}', ycbcr_image)
                
                hls_image = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
                cv2.imwrite(f'static/uploads/hls_{file.filename}', hls_image)
                
                xyz_image = cv2.cvtColor(img, cv2.COLOR_BGR2XYZ)
                cv2.imwrite(f'static/uploads/xyz_{file.filename}', xyz_image)
                
                return render_template(
                    'result.html',
                    disease=predicted_class,
                    accuracy=round(accuracy * 100, 2),
                    real_image_path=real_image_path,
                    rgb_image_path=f'/static/uploads/rgb_{file.filename}',
                    hsv_image_path=f'/static/uploads/hsv_{file.filename}',
                    ycbcr_image_path=f'/static/uploads/ycbcr_{file.filename}',
                    hls_image_path=f'/static/uploads/hls_{file.filename}',
                    xyz_image_path=f'/static/uploads/xyz_{file.filename}'
                )
                
            except Exception as e:
                flash(f'Error processing image: {str(e)}', 'error')
                return redirect(url_for('predict'))
        
        else:
            flash('Invalid file format. Please upload PNG, JPG, JPEG, or GIF files.', 'error')
            return redirect(url_for('predict'))
    
    return render_template('index.html')

@app.route('/chatbot')
def chatbot():
    if 'username' not in session:
        flash('Please login to access the chatbot.', 'error')
        return redirect(url_for('login'))
    return render_template('chatbot.html')

@app.route('/chat', methods=['POST'])
def chat():
    if 'username' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
        
    try:
        data = request.get_json()
        if not data or 'message' not in data:
            return jsonify({'error': 'No message provided'}), 400
            
        user_message = data['message'].strip()
        if not user_message:
            return jsonify({'error': 'Empty message'}), 400
            
        bot_response = get_enhanced_chatbot_response(user_message)
        return jsonify({'response': bot_response})
        
    except Exception as e:
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/performance')
def performance():
    if 'username' not in session:
        flash('Please login to access performance metrics.', 'error')
        return redirect(url_for('login'))
    
    labels = ['benign', 'malignant', 'normal']
    values = [168, 158, 500, 500]
    return render_template('performance.html', labels=labels, values=values)

@app.route('/logout')
def logout():
    username = session.get('username', 'User')
    session.pop('username', None)
    flash(f'Goodbye, {username}! You have been logged out.', 'success')
    return redirect(url_for('home'))
# Error handlers (continued)
@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500

@app.errorhandler(413)
def too_large(error):
    flash('File too large. Please upload an image smaller than 16MB.', 'error')
    return redirect(url_for('predict'))

if __name__ == '__main__':
    app.run(debug=True, port=5002)