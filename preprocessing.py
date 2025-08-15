
import re
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def clean_text(text):
    #lowercase
    text = text.lower()

    #remove numbers and special characters
    text = re.sub(r'[^a-z\s]', '', text)

    #tokenize
    tokens = text.split()

    #remove stop words
    tokens = [word for word in tokens if word not in stop_words]

    #apply stemming
    stemmed = [stemmer.stem(word) for word in tokens]

    return ' '.join(stemmed)
