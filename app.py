import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
import nltk
from nltk.stem.porter import PorterStemmer

ps = PorterStemmer()


def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

tfidf = pickle.load(open('vectorizer.pkl','rb'))
model = pickle.load(open('model.pkl','rb'))


st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400..900&display=swap" rel="stylesheet');
    </style>

    <h1 style='
        font-family: "Orbitron", sans-serif;
  font-optical-sizing: auto;
  font-weight: <weight>;
  font-style: normal;
    '>
       Email/SMS Spam Classifier
    </h1>
            
    
""", unsafe_allow_html=True)
    
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@800..900&display=swap" rel="stylesheet');
    .spamtitle{
            font-family: "Orbitron", sans-serif;
            font-optical-sizing: auto;
            font-weight: 800;
            font-style: normal;}

    body{
         background: linear-gradient(to right,#fff9f0,#ff9e03);  /* light blue-ish */
        color: #492383; 
    }
    .stApp {
         background: linear-gradient(to right,#fff9f0,#ff9e03);
    }
    </style>
            
""",unsafe_allow_html=True)


input_sms = st.text_area("Enter the message")

if st.button('Predict'):

    # 1. preprocess
    transformed_sms = transform_text(input_sms)
    # 2. vectorize
    vector_input = tfidf.transform([transformed_sms])
    # 3. predict
    result = model.predict(vector_input)[0]
    # 4. Display
    if result == 1:
        st.markdown("<div class='spamtitle'>👌Spam</div>",unsafe_allow_html=True)
    
    else:
        st.markdown("<div class='spamtitle'>👎Not Spam</div>",unsafe_allow_html=True)

add_selectbox = st.sidebar.selectbox(
    'mode of page',
    ('Light mode', 'Dark mode', 'system mode')
)