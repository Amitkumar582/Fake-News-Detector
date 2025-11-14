import csv, json, re, math
from collections import Counter

def tokenize(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return [w for w in text.split() if len(w)>1]

docs = []
with open('fake_news.csv', newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        docs.append( (row['text'], row['label']) )

class_counts = Counter()
word_counts = {'REAL': Counter(), 'FAKE': Counter()}
total_words = {'REAL':0, 'FAKE':0}
for text,label in docs:
    class_counts[label]+=1
    for w in tokenize(text):
        word_counts[label][w]+=1
        total_words[label]+=1

vocab = set()
for c in word_counts.values():
    vocab.update(c.keys())
V = len(vocab)
priors = {c: class_counts[c]/sum(class_counts.values()) for c in class_counts}
condprob = {'REAL':{}, 'FAKE':{}}
for c in ['REAL','FAKE']:
    for w in vocab:
        condprob[c][w] = math.log( (word_counts[c].get(w,0)+1) / (total_words[c]+V) )

model = {'priors':priors, 'vocab': list(vocab), 'condprob': condprob}
with open('model.json','w', encoding='utf-8') as f:
    json.dump(model, f)
print('Saved model.json (vocab size =', V,')')