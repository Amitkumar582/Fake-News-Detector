# app.py for ML app - loads model.json and serves prediction
from flask import Flask, request, jsonify, send_from_directory
import json, math, re

app = Flask(__name__, static_folder='static')

def tokenize(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return [w for w in text.split() if len(w)>1]

with open('model.json','r', encoding='utf-8') as f:
    model = json.load(f)

priors = model['priors']
condprob = model['condprob']
vocab = set(model['vocab'])

@app.route('/')
def index():
    return send_from_directory('static','index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json() or {}
    text = (data.get('text','') or '').strip()
    if not text:
        return jsonify({'success':False,'error':'No text provided'}),400
    words = tokenize(text)
    scores = {}
    for c in ['REAL','FAKE']:
        scores[c] = math.log(priors.get(c,1e-6))
        for w in words:
            if w in vocab:
                scores[c] += condprob[c].get(w, math.log(1e-6))
    label = 'REAL' if scores['REAL']>scores['FAKE'] else 'FAKE'
    try:
        exps = [math.exp(scores['REAL']), math.exp(scores['FAKE'])]
        prob_fake = exps[1]/sum(exps)
    except OverflowError:
        prob_fake = 0.5
    return jsonify({'success':True, 'label':label, 'probability_fake': round(prob_fake,3)})

if __name__=='__main__':
    app.run(host='0.0.0.0', port=5000)