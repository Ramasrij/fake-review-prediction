import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

df=pd.read_csv('Mental-Health-Twitter.csv', nrows=100)
print(df.head())
df.info()
from sklearn import preprocessing
label_encoder = preprocessing.LabelEncoder()
df['sentiment'] = label_encoder.fit_transform(df['sentiment'])
import re
print(df.iloc[2].post_text)
clean=re.compile('<.*?>')
re.sub(clean,'',df.iloc[2].post_text)
def clean_html(text):
    clean=re.compile('<.*?>')
    return re.sub(clean,'',text)

df['post_text']=df['post_text'].apply(clean_html)
def convert_lower(text):
    return text.lower()
df['post_text']=df['post_text'].apply(convert_lower)

def remove_special(text):
    x=''
    for i in text:
        if i.isalnum():
            x=x+i
        else:
            x=x+' '
    return x

remove_special('Th%e @ classic use of the word. it is called oz as that is the nickname given to the oswald maximum security state')
df['post_text']=df['post_text'].apply(remove_special)

import nltk
nltk.download('stopwords')

from nltk.corpus import stopwords
def remove_stopwords(text):
    x=[]
    for i in text.split():
        if i not in stopwords.words('english'):
            x.append(i)
    y=x[:]
    x.clear()
    return y
df['post_text']=df['post_text'].apply(remove_stopwords)

y=[]
from nltk.stem import PorterStemmer
ps = PorterStemmer()
def stem_words(text):
    for i in text:
        y.append(ps.stem(i))
    z=y[:]
    y.clear()
    return z

stem_words(['I','loved','loving','it'])

def join_back(list_input):
    return " ".join(list_input)

df['post_text']=df['post_text'].apply(join_back)
X=df.iloc[:,0:1].values
from sklearn.feature_extraction.text import CountVectorizer
cv=CountVectorizer(max_features=100)
X=cv.fit_transform(df['post_text']).toarray()

y=df.iloc[:,-1].values
from sklearn.model_selection import train_test_split
X_train, X_test,y_train, y_test=train_test_split(X,y,test_size=0.2)
X_train.shape

X_test.shape
y_train.shape
y_test.shape
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=9)
knn.fit(X_train,y_train)
y_pred1=knn.predict(X_test)

print("KNN",accuracy_score(y_test,y_pred1))


a = [["Will he black mail or get black mailed?  He is CRAZY!!!"]]
a = pd.DataFrame(a)
print(a)

X=cv.fit_transform(a[0]).toarray()
print(X.shape)
r,c= X.shape
knn.fit(X_train[:,:c],y_train)
y_pred=knn.predict(X)
print(y_pred)