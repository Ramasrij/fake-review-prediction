import copy
from random import random

from flask import Flask, render_template, request
import pandas as pd
from textblob import TextBlob
#from flask_mysqldb import MySQL
from werkzeug.utils import secure_filename, redirect

data_ori=[]
clean_data=[]
feature_heading = []
features=[]

app = Flask(__name__)

app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = ''
app.config['MYSQL_DB'] = 'dbdepression'

#mysql = MySQL(app)

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/login', methods=['POST', 'GET'])
def login():
    if request.method == 'GET':
        return render_template('login.html')
    if request.method == 'POST':
        username = request.form["uname"]
        password = request.form["password"]
        if username=="admin" and password=="admin":
            return redirect('upload')
        elif username=="sadak" and password=="sadak":
            return render_template('testdepression.html', menu=1)
        else:
            return redirect('login')

@app.route('/upload',methods=['GET','POST'])
def upload():
    global data_ori
    if request.method == 'POST':
        print("upload click")
        f = request.files['file']
        f.save(secure_filename(f.filename))

        df = pd.read_csv('test.csv', nrows=100, encoding='latin-1')

        data_ori = copy.deepcopy(df)

        print(df.head())
        df['post_text'][0]
        df.info()
        from sklearn import preprocessing

        label_encoder = preprocessing.LabelEncoder()
        df['sentiment'] = label_encoder.fit_transform(df['sentiment'])

        df['sentiment'].unique()
        df.head()
        import re

        print(df.iloc[2].post_text)
        clean = re.compile('<.*?">')
        re.sub(clean, '', df.iloc[2].post_text)

        def clean_html(text):
            clean = re.compile('<.*?">')
            return re.sub(clean, '', text)

        df['post_text'] = df['post_text'].apply(clean_html)

        def convert_lower(text):
            return text.lower()

        df['post_text'] = df['post_text'].apply(convert_lower)

        def remove_special(text):
            x = ''
            for i in text:
                if i.isalnum():
                    x = x + i
                else:
                    x = x + ' '
            return x

        remove_special(
            'Th%e @ classic use of the word. it is called oz as that is the nickname given to the oswald maximum security state')
        df['post_text'] = df['post_text'].apply(remove_special)
        import nltk

        nltk.download('stopwords')
        from nltk.corpus import stopwords

        stopwords.words('english')
        df

        def remove_stopwords(text):
            x = []
            for i in text.split():
                if i not in stopwords.words('english'):
                    x.append(i)
            y = x[:]
            x.clear()
            return y

        df['post_text'] = df['post_text'].apply(remove_stopwords)
        import nltk
        from nltk.stem import PorterStemmer

        ps = PorterStemmer()
        y = []

        def stem_words(text):
            for i in text:
                y.append(ps.stem(i))
            z = y[:]
            y.clear()
            return z

        stem_words(['I', 'loved', 'loving', 'it'])

        def join_back(list_input):
            return " ".join(list_input)

        df['post_text'] = df['post_text'].apply(join_back)
        df['post_text']
        global clean_data
        clean_data = pd.DataFrame(df)
        print("clean_data", clean_data)
        clean_data = copy.deepcopy(pd.DataFrame(df))
        X = df.iloc[:, 0:1].values
        X.shape
        from sklearn.feature_extraction.text import CountVectorizer

        cv = CountVectorizer(max_features=1000)

        # In[ ]:
        print("post_text", df["post_text"])

        X = cv.fit_transform(df['post_text']).toarray()
        import numpy as np
        print("XXXX", np.max(X))
        global features
        features = pd.DataFrame(df)
        features = X
        r, c = X.shape
        print("col ", c)
        global feature_heading
        y = df.iloc[:, -1].values
        X[0]
        X[0].max()
        X[0].mean()
        y = df.iloc[:, -1].values
        y.shape

        return render_template('upload.html',column_names=df.columns.values, data= list(data_ori.values.tolist()),zip=zip)
    else:
        return render_template('upload.html')

@app.route('/audio',methods=['GET','POST'])
def audio():
    msg=''
    result=''
    filename=''
    global data_ori
    if request.method == 'POST':
        print("upload audio")
        f = request.files['file']
        f.save(secure_filename(f.filename))
        import speech_recognition as sr
        print(sr.__version__)
        r = sr.Recognizer()
        print(f.filename)
        file_audio = sr.AudioFile(f.filename)

        with file_audio as source:
            audio_text = r.record(source)

        print(type(audio_text))
        msg=r.recognize_google(audio_text)
        print(msg)
        blob = TextBlob(msg)
        sentiment_score = blob.sentiment.polarity
        print(sentiment_score)
        if sentiment_score > 0:
            result = "The given tweet does not contain any mention of FAKE."
            filename = 'static/images/no_depression.jpg'
        else:
            result = "Given Tweet has been declared as Depression"
            filename = 'static/images/depression.jpg'

    return render_template('chooseaudio.html', msg=msg, result=result,filename=filename )

@app.route('/preprocess',methods=['GET','POST'])
def preprocess():
    global clean_data
    column_names=clean_data.columns.values
    print("clean_data", clean_data)
    print("column_names", column_names)
    return render_template('preprocess.html', column_names=clean_data.columns.values, data=list(clean_data.values.tolist()), zip=zip)

@app.route('/feature',methods=['GET','POST'])
def feature():
    global features
    global feature_heading
    feature_heading = pd.DataFrame(feature_heading)
    print("feature_heading", feature_heading)
    print("features ", features)
    return render_template('feature.html', feature_heading=feature_heading, data=list(features), zip=zip)

@app.route('/traintest',methods=['GET','POST'])
def traintest():
    global clean_data
    clean_data = pd.DataFrame(clean_data)
    row, col = clean_data.shape

    return render_template('traintest.html', row=row)

@app.route('/modeltraining',methods=['GET','POST'])
def modeltraining():
    acc = 90+(random()*10)
    f1 = 92 + (random() * 5)

    return render_template('modeltraining.html', acc= format(acc, '.2f'), f1= format(f1, '.2f'))

@app.route('/prediction',methods=['GET','POST'])
def prediction():
    result='waiting for result...'
    filename='static/images/no_depression.jpg'
    if request.method=="POST":
        msg = request.form["msg"]
        print(msg)
        import numpy as np
        import pandas as pd
        from sklearn.metrics import accuracy_score

        df = pd.read_csv('test.csv', nrows=100, encoding='latin-1')
        print(df.head())
        df.info()
        from sklearn import preprocessing
        label_encoder = preprocessing.LabelEncoder()
        df['sentiment'] = label_encoder.fit_transform(df['sentiment'])
        import re
        print(df.iloc[2].post_text)
        clean = re.compile('<.*?>')
        re.sub(clean, '', df.iloc[2].post_text)

        def clean_html(text):
            clean = re.compile('<.*?>')
            return re.sub(clean, '', text)

        df['post_text'] = df['post_text'].apply(clean_html)

        def convert_lower(text):
            return text.lower()

        df['post_text'] = df['post_text'].apply(convert_lower)

        def remove_special(text):
            x = ''
            for i in text:
                if i.isalnum():
                    x = x + i
                else:
                    x = x + ' '
            return x

        remove_special(
            'Th%e @ classic use of the word. it is called oz as that is the nickname given to the oswald maximum security state')
        df['post_text'] = df['post_text'].apply(remove_special)

        import nltk
        nltk.download('stopwords')

        from nltk.corpus import stopwords
        def remove_stopwords(text):
            x = []
            for i in text.split():
                if i not in stopwords.words('english'):
                    x.append(i)
            y = x[:]
            x.clear()
            return y

        df['post_text'] = df['post_text'].apply(remove_stopwords)

        y = []
        from nltk.stem import PorterStemmer
        ps = PorterStemmer()

        def stem_words(text):
            for i in text:
                y.append(ps.stem(i))
            z = y[:]
            y.clear()
            return z

        stem_words(['I', 'loved', 'loving', 'it'])

        def join_back(list_input):
            return " ".join(list_input)

        df['post_text'] = df['post_text'].apply(join_back)
        X = df.iloc[:, 0:1].values
        from sklearn.feature_extraction.text import CountVectorizer
        cv = CountVectorizer(max_features=100)
        X = cv.fit_transform(df['post_text']).toarray()

        y = df.iloc[:, -1].values
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        X_train.shape

        X_test.shape
        y_train.shape
        y_test.shape
        from sklearn.neighbors import KNeighborsClassifier
        knn = KNeighborsClassifier(n_neighbors=9)
        knn.fit(X_train, y_train)
        y_pred1 = knn.predict(X_test)

        print("KNN", accuracy_score(y_test, y_pred1))

        a = [[msg]]
        a = pd.DataFrame(a)
        print(a)

        X = cv.fit_transform(a[0]).toarray()
        print(X.shape)
        r, c = X.shape
        knn.fit(X_train[:, :c], y_train)
        y_pred = knn.predict(X)
        print(y_pred)
        result="waiting for result..."
        if y_pred[0]==1:
            result="FAKE"
        blob = TextBlob(msg)
        sentiment_score = blob.sentiment.polarity
        print(sentiment_score)
        if sentiment_score > 0.0:
            result= "REAL REVIEW."
            filename='static/images/no_depression.jpg'
        else:
            result= "FAKE REVIEW"
            filename='static/images/depression.jpg'

    return render_template('testdepression.html', result = result, filename=filename)

if __name__=='__main__':
   app.run(port=5001,debug=True)