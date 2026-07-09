import json
import nltk
import string

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')
nltk.download('stopwords')

# Load FAQ data
with open("faq.json", "r") as file:
    faq = json.load(file)

questions = [item["question"] for item in faq]
answers = [item["answer"] for item in faq]

stop_words = set(stopwords.words("english"))


def preprocess(text):
    text = text.lower()
    tokens = word_tokenize(text)

    words = []

    for word in tokens:
        if word not in stop_words and word not in string.punctuation:
            words.append(word)

    return " ".join(words)


processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()

faq_vectors = vectorizer.fit_transform(processed_questions)

print("========== FAQ CHATBOT ==========")
print("Type 'exit' to quit.\n")

while True:

    user = input("You : ")

    if user.lower() == "exit":
        break

    processed = preprocess(user)

    user_vector = vectorizer.transform([processed])

    similarity = cosine_similarity(user_vector, faq_vectors)

    best = similarity.argmax()

    score = similarity[0][best]

    if score > 0.30:
        print("Bot :", answers[best])
    else:
        print("Bot : Sorry, I couldn't find an appropriate answer.")