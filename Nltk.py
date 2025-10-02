# Step One: Import nltk and download necessary packages
import nltk

nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')  # needed in new NLTK
nltk.download('maxent_ne_chunker')
nltk.download('maxent_ne_chunker_tab')           # ✅ NEW
nltk.download('words')

# Step Two: Load Data
sentence = """WNEW DELHI -- Prime Minister Narendra Modi met with U.S. President Joe Biden 
at the G20 Summit in September 2023 to discuss global trade and climate change.
"""

# Step Three: Tokenise, find parts of speech and chunk words
for sent in nltk.sent_tokenize(sentence):
    words = nltk.word_tokenize(sent)
    pos_tags = nltk.pos_tag(words)
    chunks = nltk.ne_chunk(pos_tags)
    for chunk in chunks:
        if hasattr(chunk, 'label'):
            print(chunk.label(), ' '.join(c[0] for c in chunk))