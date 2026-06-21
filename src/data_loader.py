import pandas as pd

def load_documents(file_path):

    df = pd.read_csv(file_path)
    df.columns = ['label','text','description']
    df['document'] = (
        df['text'].fillna('') + " " + df['description'].fillna('')
    )

    documents = df['document'].tolist()

    return documents


