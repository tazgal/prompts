import streamlit as st
from st_copy_button import st_copy_button
import pandas as pd
import numpy as np
import re
import altair as alt
import spacy
from collections import Counter
from nltk.text import Text
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer
import graphviz
import folium
from streamlit_folium import st_folium
import io
import base64
from PIL import Image
from folium.plugins import MeasureControl
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
import base64

# NLTK data (αν δεν υπάρχει)
import nltk
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

st.set_page_config(layout="wide")

st.markdown("""
<style>
[data-testid="stExpander"] {
    background-color: #f0f2f6;
    border: 1px solid #d0d0d0;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)


# --- Φόρτωση μοντέλου spaCy (μία φορά) ---
@st.cache_resource
def load_spacy_model():
    try:
        return spacy.load("el_core_news_md")
    except OSError:
        return None


nlp = load_spacy_model()
if nlp is None:
    st.warning("⚠️ Λείπει το μοντέλο spaCy. Τρέξε: `python -m spacy download el_core_news_md`")


# --- Βοηθητικές Συναρτήσεις ---
def get_sentences(text):
    return [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]


def analyze_entities(text):
    if not nlp:
        return {}
    doc = nlp(text)
    entities = {"PERSON": [], "ORG": [], "DATE": [], "GPE": []}
    for ent in doc.ents:
        if ent.label_ in entities:
            entities[ent.label_].append(ent.text)
    return {k: list(set(v)) for k, v in entities.items() if v}


def analyze_similarity(text1, text2):
    if not nlp:
        return None
    return nlp(text1).similarity(nlp(text2))


def get_concordance(text, word, width=80):
    tokens = word_tokenize(text)
    text_obj = Text(tokens)
    import io
    from contextlib import redirect_stdout
    f = io.StringIO()
    with redirect_stdout(f):
        text_obj.concordance(word, width=width, lines=10)
    return f.getvalue()


def get_ngrams(text, n=2, top_k=10):
    clean_text = re.sub(r"[^\w\s]", "", text.lower())
    vectorizer = CountVectorizer(ngram_range=(n, n)).fit([clean_text])
    bag_of_words = vectorizer.transform([clean_text])
    sum_words = bag_of_words.sum(axis=0)
    words_freq = [(w, sum_words[0, idx]) for w, idx in vectorizer.vocabulary_.items()]
    words_freq = sorted(words_freq, key=lambda x: x[1], reverse=True)
    return words_freq[:top_k]


def text_statistics(text):
    words = text.split()
    sentences = get_sentences(text)
    return {
        "Λέξεις": len(words),
        "Μοναδικές λέξεις": len(set(w.lower() for w in words)),
        "Προτάσεις": len(sentences),
        "Χαρακτήρες": len(text),
        "Μέσος όρος λέξεων/πρόταση": round(len(words) / len(sentences), 2) if sentences else 0,
    }


# ============ Συνάρτηση φόρτωσης ============
@st.cache_data(ttl=60)
def load_public_sheet(url: str) -> pd.DataFrame:
    match = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", url)
    if not match:
        raise ValueError("Δεν βρέθηκε spreadsheet ID στο URL")
    sheet_id = match.group(1)
    gid_match = re.search(r"[#&]gid=([0-9]+)", url)
    gid = gid_match.group(1) if gid_match else "0"
    csv_url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"
    df = pd.read_csv(csv_url)
    # Καθαρισμός αριθμητικών
    for col in df.columns:
        if df[col].dtype == "object":
            cleaned = df[col].astype(str).str.replace("%", "", regex=False).str.replace(",", ".", regex=False)
            converted = pd.to_numeric(cleaned, errors="coerce")
            if converted.notna().sum() > len(df) * 0.5:
                df[col] = converted
    return df


# ============ Helper για Altair ============
def simple_line_chart(df, date_col, y_col, height=400):
    return alt.Chart(df.reset_index()).mark_line(point=True).encode(
        x=alt.X(date_col, title=date_col),
        y=alt.Y(f"{y_col}:Q", title=y_col),
        tooltip=[date_col, y_col],
    ).properties(height=height)


def multi_line_chart(df, date_col, metrics, height=400):
    melted = df.reset_index().melt(
        id_vars=date_col, value_vars=metrics, var_name="Μέγεθος", value_name="Τιμή"
    )
    return alt.Chart(melted).mark_line(point=True).encode(
        x=alt.X(f"{date_col}:N", title=date_col),
        y=alt.Y("Τιμή:Q", title="Τιμή"),
        color=alt.Color("Μέγεθος:N", title="Μέγεθος"),
        tooltip=[date_col, "Μέγεθος", "Τιμή"],
    ).properties(height=height)


# ==================== TABS ====================
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs(["prompts", "NLP", "Rizospastis", "my apps", "economy", "graph", "map","bousoulas"])


# ==================== TAB 1 ====================
with tab1:
    col1, col2, col3 = st.columns([1, 2, 2])

    prompt1 = """Θέλω να μειώσεις το κείμενο με τα εξής χαρακτηριστικά:
                1. Να μην κόψεις από το περιεχόμενο και όλα τα βασικά στοιχεία
                2. Μην αλλάξεις το ύφος και την ορολογία 
                3. Αν υπάρχουν λόγια του ομιλητή κτλ σε εισαγωγικά μην τα αλλοιώσεις. Ή επέλεξε ένα μικρότερο κομμάτι ή απέδωσε σε τρίτο πρόσωπο.
                4. Μην χρησιμοποιείς «ισχυρίστηκε» και λοιπά δήθεν «ουδέτερα». Καλύτερα «είπε», «τόνισε», «ανέδειξε».
                5. Προτίμησε να μειώνεις από τα στοιχεία που επικαλύπτονται και να αναδεικνύεις τα πιο ιδιαίτερα στοιχεία κάθε ομιλητή (αν υπάρχουν πολλοί ομιλητές).
                6. Είναι για ρεπορτάζ σε εφημερίδα με συγκεκριμένη πολιτική τοποθέτηση.
            """

    prompt2 = """Το παρακάτω είναι ομιλία σε μια εκδήλωση.
                Θέλω να φτιάξεις ένα κείμενο .... λέξεων με τα εξής χαρακτηριστικά:
                1. Να μην κόψεις από το περιεχόμενο και όλα τα βασικά στοιχεία – ενότητες της ομιλίας
                2. Μην αλλάξεις το ύφος και την ορολογία 
                3. Με άξονα τις διάφορες ενότητες να λες κάτι όπως "Αρχικά ο ομιλητής αναφέρθηκε στην ανάγκη να...σημειώνοντας μεταξύ άλλων πως", "στη συνέχεια ο ομιλητής μίλησε για την... τονίζοντας πως...". Και βάλε κάποια ενδεικτικά λόγια του ομιλητή μέσα σε εισαγωγικά. Προσοχή! Σε καμία περίπτωση δεν αλλοιώνεις τα λόγια μέσα σε εισαγωγικά. Κατά προτίμηση βάλε πχ μια ολόκληρη παράγραφο ή επέλεξε ένα μικρότερο κομμάτι αποδίδοντας σε τρίτο πρόσωπο.
                4. μην χρησιμοποιείς "ισχυρίστηκε" και λοιπά δήθεν "ουδέτερα". Καλύτερα "είπε", "τόνισε", "ανέδειξε".
                5. προτίμησε να μειώνεις από τα στοιχεία που επικαλύπτονται ή έχουν επαναλήψεις
                6. Αν κάπου έχει bold επέλεξε να τα κρατάς
                7. Είναι για ρεπορτάζ σε εφημερίδα με συγκεκριμένη πολιτική τοποθέτηση οπότε μην αλλοιώσεις
            """

    prompt3 = """Δώσε μου τα βασικά σημεία του κείμενου σε bullet και σε μια συμπυκνωμένη παράγραφο
    """

    prompt4 = """Αυτό είναι μια μεγάλη ομιλία
            Θέλω να μου δώσεις τις βασικές ενότητες της (υπολογίζοντας πόσες περίπου λέξεις αντιστοιχούν σε αυτή) 
            Να μου προτείνεις υπότιτλους που να αντιστοιχούν στην ενότητα αυτή 
    """

    prompt5 = """Αυτό είναι ένα οικονομικό κείμενο. 
            Θέλω να μου δώσεις μια λίστα με τα βασικά στοιχεία που περιέχονται σε αυτό σε μια λίστα που να μπορώ να αξιοποιήσω, 
            και την βασική ιδέα σε μια δυο γραμμές
    """

    with col1:
        st.header("Prompts")
        with st.expander("Μείωση λέξεων"):
            text1 = st.text_area("Μείωση", value=prompt1, key="area_meiosi")
            st_copy_button(text1, key="copy1")

        with st.expander("Ομιλία σε εκδήλωση"):
            text2 = st.text_area("Reportage", value=prompt2, key="area_meiosi2")
            st_copy_button(text2, key="copy2")

        with st.expander("Βασικά σημεία"):
            text3 = st.text_area("Βασικά σημεία", value=prompt3, key="area_meiosi3")
            st_copy_button(text3, key="copy3")

        with st.expander("Υπότιτλοι σε ομιλία"):
            text4 = st.text_area("Ομιλία", value=prompt4, key="area_meiosi4")
            st_copy_button(text4, key="copy4")

        with st.expander("Οικονομία"):
            text5 = st.text_area("Economy στοιχεία", value=prompt5, key="area_meiosi5")
            st_copy_button(text5, key="copy5")

        st.link_button("Deepseek", "https://chat.deepseek.com")
        st.link_button("ChatGPT", "https://chatgpt.com")
        st.link_button("Mistral", "https://chat-box.ai/app/el")
        st.link_button("Claude", "https://claude.ai/new")
        st.link_button("Arena", "https://arena.ai/chat")

    with col2:
       
        text_arxiko = st.text_area("Αρχικό κείμενο", height=600, key="arxiko_keimeno")
        word_count_arxiko = len(text_arxiko.split()) if text_arxiko else 0
        st.caption(f"Αριθμός λέξεων: {word_count_arxiko}")
        st_copy_button(text_arxiko, key="copy_arxiko")

    with col3:
       
        text_teliko = st.text_area("Τελικό κείμενο", height=600, key="teliko_keimeno")
        word_count_teliko = len(text_teliko.split()) if text_teliko else 0
        st.caption(f"Αριθμός λέξεων: {word_count_teliko}")


# ==================== TAB 2 ====================
with tab2:
    st.header("📝 Ανάλυση Κειμένου")

    text_input = st.text_area("Εισάγετε το κείμενο προς ανάλυση:", height=300, key="main_text_input")

    if text_input:
        sub_tab1, sub_tab2, sub_tab3, sub_tab4, sub_tab5, sub_tab6, sub_tab7 = st.tabs([
            "🔍 Επισήμανση & Οντότητες",
            "📊 Στατιστικά",
            "🔎 Αναζήτηση",
            "📈 N-grams",
            "📖 Concordance",
            "⚖️ Ομοιότητα",
            "📅 Ημερομηνίες",
        ])

        with sub_tab1:
            st.subheader("Επισήμανση Οντοτήτων (NER)")
            entities = analyze_entities(text_input)
            if entities:
                for label, ents in entities.items():
                    if ents:
                        st.write(f"**{label}:** {', '.join(ents)}")
            else:
                st.info("Δεν βρέθηκαν οντότητες.")

            st.subheader("Εξαγωγή Προσώπων & Οργανισμών")
            if entities.get("PERSON"):
                st.write("👤 **Πρόσωπα:**", ", ".join(entities["PERSON"]))
            if entities.get("ORG"):
                st.write("🏢 **Οργανισμοί:**", ", ".join(entities["ORG"]))

        with sub_tab2:
            st.subheader("Στατιστικά Κειμένου")
            stats = text_statistics(text_input)
            cols = st.columns(2)
            for i, (k, v) in enumerate(stats.items()):
                cols[i % 2].metric(k, v)

        with sub_tab3:
            st.subheader("Αναζήτηση Λέξης/Φράσης")
            search_term = st.text_input("Λέξη ή φράση:", key="search_term")
            if search_term:
                sentences = get_sentences(text_input)
                matches = [s for s in sentences if search_term.lower() in s.lower()]
                if matches:
                    st.write(f"Βρέθηκαν {len(matches)} προτάσεις:")
                    for m in matches[:20]:
                        st.write(f"- {m}")
                else:
                    st.info("Δεν βρέθηκαν προτάσεις.")

        with sub_tab4:
            st.subheader("Ανάλυση N-grams")
            col_n, col_k = st.columns(2)
            n_val = col_n.slider("Μέγεθος n-gram", 2, 5, 2, key="ngram_n")
            k_val = col_k.slider("Πόσα να εμφανιστούν", 5, 20, 10, key="ngram_k")
            ngrams = get_ngrams(text_input, n=n_val, top_k=k_val)
            if ngrams:
                df_ngrams = pd.DataFrame(ngrams, columns=["N-gram", "Συχνότητα"])
                st.dataframe(df_ngrams, use_container_width=True)
            else:
                st.info("Δεν βρέθηκαν n-grams.")

        with sub_tab5:
            st.subheader("Συμφραστική Ανάλυση (Concordance)")
            word_for_conc = st.text_input("Λέξη για concordance:", key="conc_word")
            if word_for_conc:
                conc_result = get_concordance(text_input, word_for_conc)
                st.text(conc_result)

        with sub_tab6:
            st.subheader("Ομοιότητα Κειμένων")
            text_a = st.text_area("Κείμενο Α:", height=150, key="sim_a")
            text_b = st.text_area("Κείμενο Β:", height=150, key="sim_b")
            if st.button("Υπολογισμός Ομοιότητας"):
                if text_a and text_b:
                    sim = analyze_similarity(text_a, text_b)
                    if sim is not None:
                        st.metric("Ομοιότητα", f"{sim:.2%}")
                    else:
                        st.warning("Το μοντέλο spaCy δεν φορτώθηκε.")
                else:
                    st.warning("Συμπλήρωσε και τα δύο κείμενα.")

        with sub_tab7:
            st.subheader("Εντοπισμός Ημερομηνιών")
            entities_dates = analyze_entities(text_input)
            if entities_dates.get("DATE"):
                st.write("📅 **Ημερομηνίες που βρέθηκαν:**")
                for d in entities_dates["DATE"]:
                    st.write(f"- {d}")
            else:
                st.info("Δεν βρέθηκαν ημερομηνίες.")

# ==================== TAB 3 ====================
with tab3:
    st.link_button("Ξεφύλλισε τον Ρ","https://sep.gr/?r3d=rizospastis-tefchos-imeras#1")
    st.iframe("https://www.rizospastis.gr",height=600)

# ==================== TAB 4 ====================
with tab4:
    st.link_button("Διάβασμα Νέων", "https://readpnews.streamlit.app/")
    st.link_button("Στοιχεία Eurostat", "https://eurostatdata.streamlit.app/")
    st.link_button("Μπούσουλας", "https://bousoulas.streamlit.app/")

    option_links = st.selectbox(
        "My links",
        ("Πρακτικά επιτροπών","Πρακτικά Ολομέλειας"),
        index = None,
        placeholder = "Επιλογή ιστοσελίδας")
        
    
    if option_links == "Πρακτικά επιτροπών":
        st.link_button("Επιτροπές", "https://www.hellenicparliament.gr/koinovouleftikes-epitropes/synedriaseis")
    
    elif option_links == "Πρακτικά Ολομέλειας":
        st.link_button("Ολομέλεια", "https://www.hellenicparliament.gr/Praktika/Synedriaseis-Olomeleias")


import streamlit as st
import requests
from bs4 import BeautifulSoup
import time
from datetime import datetime
import re
import json
import os

# ============================================
# ΡΥΘΜΙΣΗ ΣΕΛΙΔΑΣ (ΜΙΑ ΦΟΡΑ)
# ============================================
st.set_page_config(
    page_title="Taz's Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================
# CSS
# ============================================
st.markdown("""
<style>
    .news-card {
        background-color: white;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        border: 1px solid #e0e0e0;
        height: 650px;
        display: flex;
        flex-direction: column;
        margin-bottom: 15px;
    }
    .news-card h4 {
        color: #1e3c72;
        border-bottom: 2px solid #1e3c72;
        padding-bottom: 8px;
        margin-top: 0;
        flex-shrink: 0;
        font-size: 14px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .news-card h4 a {
        color: #1e3c72;
        text-decoration: none;
        display: block;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .news-card h4 a:hover {
        color: #ff6b35;
        text-decoration: underline;
    }
    .news-card .iframe-wrapper {
        flex: 2;
        min-height: 250px;
        border-radius: 5px;
        overflow: hidden;
        background-color: #f5f5f5;
        margin-bottom: 10px;
    }
    .news-card .iframe-wrapper iframe {
        width: 100%;
        height: 100%;
        border: none;
    }
    .news-card .articles-list {
        flex: 1;
        overflow-y: auto;
        max-height: 200px;
        padding: 5px 0;
    }
    .news-item {
        padding: 6px 0;
        border-bottom: 1px solid #f0f0f0;
        font-size: 12px;
    }
    .news-item a {
        color: #1e3c72;
        text-decoration: none;
        font-weight: 500;
        display: block;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .news-item a:hover {
        color: #ff6b35;
        text-decoration: underline;
    }
    .stButton button {
        width: 100%;
        background-color: #1e3c72;
        color: white;
        border-radius: 5px;
    }
    .stButton button:hover {
        background-color: #ff6b35;
    }
    .no-articles {
        color: #6c757d;
        text-align: center;
        padding: 20px;
        font-style: italic;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# ΟΙ ΠΗΓΕΣ
# ============================================
BASE_SOURCES_DATA = [
    # Greek News
    {"name": "Πρώτο Θέμα", "category": "news", "subcategory": "general", "url": "https://www.protothema.gr/"},
    {"name": "in.gr", "category": "news", "subcategory": "general", "url": "https://www.in.gr/"},
    {"name": "Καθημερινή", "category": "news", "subcategory": "general", "url": "https://www.kathimerini.gr/"},
    {"name": "Newsit", "category": "news", "subcategory": "general", "url": "https://www.newsit.gr/"},
    {"name": "News247", "category": "news", "subcategory": "general", "url": "https://www.news247.gr/"},
    {"name": "Capital", "category": "news", "subcategory": "general", "url": "https://www.capital.gr/"},
    {"name": "CNN Greece", "category": "news", "subcategory": "general", "url": "https://www.cnn.gr/"},
    {"name": "Documento", "category": "news", "subcategory": "general", "url": "https://www.documentonews.gr"},
    {"name": "iefimerida", "category": "news", "subcategory": "general", "url": "https://www.iefimerida.gr"},
    {"name": "Zougla", "category": "news", "subcategory": "general", "url": "https://www.zougla.gr/"},
    {"name": "Rizospastis", "category": "news", "subcategory": "general", "url": "https://www.rizospastis.gr/"},
    {"name": "902", "category": "news", "subcategory": "general", "url": "https://www.902.gr/"},
    {"name": "Εφημερίδα Συντακτών", "category": "news", "subcategory": "general", "url": "https://www.efsyn.gr"},
    {"name": "ieidiseis", "category": "news", "subcategory": "general", "url": "https://www.ieidiseis.gr"},
    {"name": "Ναυτεμπορική", "category": "news", "subcategory": "general", "url": "https://www.naftemporiki.gr/"},
    {"name": "ERT News Live TV (Abroad)", "category": "news", "subcategory": "live_tv", "url": "https://www.ertnews.gr/live-tv-abroad/"},
    {"name": "Skai TV Live", "category": "news", "subcategory": "live_tv", "url": "https://www.skai.gr/tv/live"},
    {"name": "Vouli TV (Hellenic Parliament)", "category": "news", "subcategory": "live_tv", "url": "https://diavlos-cache.cnt.grnet.gr/app/index.html#/el/embed/room/6015"},
    {"name": "Megatv", "category": "news", "subcategory": "general", "url": "https://www.megatv.com/live/"},
    {"name": "Ant1", "category": "news", "subcategory": "general", "url": "https://www.antenna.gr/live"},
    {"name": "Opentv", "category": "news", "subcategory": "general", "url": "https://www.tvopen.gr/live"},
    {"name": "Star TV Live Stream", "category": "news", "subcategory": "live_tv", "url": "https://www.star.gr/tv/live-stream"},
    {"name": "Naftemporiki TV Live", "category": "news", "subcategory": "live_tv", "url": "https://www.naftemporikitv.gr/live-tv/"},

    # International - Geopolitics
    {"name": "Atlantic Council", "category": "international sources", "subcategory": "geopolitics", "url": "https://www.atlanticcouncil.org/"},
    {"name": "Axios", "category": "international sources", "subcategory": "geopolitics", "url": "https://www.axios.com/"},
    {"name": "Al Jazeera", "category": "international sources", "subcategory": "geopolitics", "url": "https://www.aljazeera.com/"},
    {"name": "People's Daily", "category": "international sources", "subcategory": "china", "url": "http://en.people.cn/index.html"},
    {"name": "PressReader", "category": "international sources", "subcategory": "global news", "url": "https://www.pressreader.com/"},
    {"name": "Reuters World", "category": "international sources", "subcategory": "global news", "url": "https://www.reuters.com/"},
    {"name": "BBC Monitoring – Global News", "category": "international sources", "subcategory": "global news", "url": "https://monitoring.bbc.co.uk/"},
    {"name": "Al Jazeera | Crisis Zones", "category": "international sources", "subcategory": "crisis zones", "url": "https://www.aljazeera.com/news/crisis/"},
    {"name": "eDoTourkia", "category": "international sources", "subcategory": "turkey", "url": "https://edotourkia.gr/el/"},
    {"name": "The Cradle", "category": "international sources", "subcategory": "geopolitics", "url": "https://new.thecradle.co/"},
    {"name": "Foreign Affairs", "category": "international sources", "subcategory": "geopolitics", "url": "https://www.foreignaffairs.com/"},
    {"name": "Bloomberg Geopolitics", "category": "international sources", "subcategory": "geopolitics", "url": "https://www.bloomberg.com/politics"},
    {"name": "NATO", "category": "international sources", "subcategory": "geopolitics", "url": "https://www.nato.int/"},

    # International - West
    {"name": "CNN", "category": "international sources", "subcategory": "west", "url": "https://edition.cnn.com"},
    {"name": "BBC", "category": "international sources", "subcategory": "west", "url": "https://www.bbc.com/news"},
    {"name": "Reuters World", "category": "international sources", "subcategory": "west", "url": "https://www.reuters.com/news/world"},

    # International - Eurasia
    {"name": "Al Jazeera", "category": "international sources", "subcategory": "Eurasia", "url": "https://www.aljazeera.com/"},
    {"name": "CGTN", "category": "international sources", "subcategory": "Eurasia", "url": "https://www.cgtn.com/"},
    {"name": "BRICS Affairs Greece", "category": "international sources", "subcategory": "Eurasia", "url": "https://bricsaffairs.gr/"},

    # International - Osint
    {"name": "RAND", "category": "international sources", "subcategory": "Osint", "url": "https://www.rand.org"},

    # Global Economy
    {"name": "Politico", "category": "global economy", "subcategory": "think tanks", "url": "https://www.politico.com/tax-finance-economy-news-updates-analysis"},
    {"name": "Cnn Business", "category": "global economy", "subcategory": "think tanks", "url": "https://edition.cnn.com/business"},
    {"name": "Investopedia", "category": "global economy", "subcategory": "think tanks", "url": "https://www.investopedia.com"},
    {"name": "Brookings", "category": "global economy", "subcategory": "think tanks", "url": "https://www.brookings.edu"},
    {"name": "Bloomberg", "category": "global economy", "subcategory": "think tanks", "url": "https://www.bloomberg.com/europe"},
    {"name": "IMF", "category": "global economy", "subcategory": "think tanks", "url": "https://www.imf.org/en/Home"},
    {"name": "World Bank", "category": "global economy", "subcategory": "think tanks", "url": "https://www.worldbank.org/en/home"},
    {"name": "OECD", "category": "global economy", "subcategory": "think tanks", "url": "https://www.oecd.org/"},
    {"name": "MarketWatch", "category": "global economy", "subcategory": "general", "url": "https://www.marketwatch.com/"},

    # Greek Economy
    {"name": "ΙΟΒΕ", "category": "economy", "subcategory": "organizations", "url": "http://iobe.gr"},
    {"name": "Τράπεζα της Ελλάδος", "category": "economy", "subcategory": "organizations", "url": "https://www.bankofgreece.gr/"},
    {"name": "ΕΛΣΤΑΤ", "category": "economy", "subcategory": "organizations", "url": "https://www.statistics.gr/"},
    {"name": "Οικονομικός Ταχυδρόμος", "category": "economy", "subcategory": "news", "url": "https://www.ot.gr/"},

    # Parapolitical
    {"name": "To Vima - Vimatodotis", "category": "parapolitical", "subcategory": "political", "url": "https://www.tovima.gr/editor/vimatodotis/"},
    {"name": "Newsit - Apocryptografos", "category": "parapolitical", "subcategory": "political", "url": "https://www.newsit.gr/category/blogs/apocryptografos/"},
    {"name": "New Money - Dark Room", "category": "parapolitical", "subcategory": "political", "url": "https://www.newmoney.gr/category/dark-room/"},
    {"name": "Powergame - Big Mouth", "category": "parapolitical", "subcategory": "political", "url": "https://www.powergame.gr/category/big-mouth/"},
    {"name": "Kathimerini - Theoreio", "category": "parapolitical", "subcategory": "political", "url": "https://www.kathimerini.gr/columns/theoreio/"},
    {"name": "Kathimerini - Business Talk", "category": "parapolitical", "subcategory": "political", "url": "https://www.kathimerini.gr/columns/business-talk/"},
    {"name": "Newsit - Me to Ganti", "category": "parapolitical", "subcategory": "political", "url": "https://www.newsit.gr/category/blogs/me-to-ganti/"},
    {"name": "Naftemporiki - Paraskiniaka", "category": "parapolitical", "subcategory": "political", "url": "https://www.naftemporiki.gr/paraskiniaka/"}
]

CUSTOM_SOURCES_FILE = "custom_sources.json"


def load_custom_sources():
    if os.path.exists(CUSTOM_SOURCES_FILE):
        try:
            with open(CUSTOM_SOURCES_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return []
    return []


def save_custom_sources(custom_sources):
    with open(CUSTOM_SOURCES_FILE, 'w', encoding='utf-8') as f:
        json.dump(custom_sources, f, ensure_ascii=False, indent=2)


def get_all_sources():
    return BASE_SOURCES_DATA + load_custom_sources()


def extract_articles(url, source_name, max_articles=10):
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        articles = []
        for link in soup.find_all('a', href=True):
            href = link.get('href', '')
            text = link.get_text(strip=True)
            if len(text) > 30 and not text.startswith('http'):
                if href.startswith('/'):
                    full_url = url.rstrip('/') + href
                elif href.startswith('http'):
                    full_url = href
                else:
                    continue
                clean_text = re.sub(r'\s+', ' ', text).strip()
                if len(clean_text) > 20:
                    articles.append({'title': clean_text[:100], 'url': full_url, 'source': source_name})
                    if len(articles) >= max_articles:
                        break
        return articles[:max_articles]
    except Exception:
        return []


def get_categories(all_sources):
    return sorted(list({item['category'] for item in all_sources}))


def get_sources_by_category(all_sources, category):
    return [item for item in all_sources if item['category'] == category]


# ============================================
# ΣΥΝΑΡΤΗΣΕΙΣ RENDER
# ============================================
def render_frontpages():
    with st.expander("📰 Frontages.gr - Πρωτοσέλιδα Εφημερίδων", expanded=True):
        st.markdown("""
        <div style="display: flex; justify-content: center; align-items: center; background-color: #f8f9fa; border-radius: 10px; padding: 10px; margin-bottom: 15px;">
            <iframe src="https://www.frontpages.gr" 
                    style="width: 100%; height: 700px; border: none; border-radius: 8px;" 
                    allow="autoplay; encrypted-media">
            </iframe>
        </div>
        <p style="text-align: center; color: #6c757d; font-size: 0.8rem;">
            <a href="https://frontages.gr" target="_blank">Άνοιγμα σε νέο παράθυρο</a>
        </p>
        """, unsafe_allow_html=True)


def render_radio():
    with st.expander("🎙️ Επιλογή Ραδιοφώνου Live", expanded=True):
        radio_stations = {
            "Real FM 97.8": "realfm",
            "Παραπολιτικά FM 90.1": "1986",
            "ERTnews Radio 105.8": "2073",
            "ΣΚΑΪ 100.3": "1334",
            "Mega 104.6": "4237"
        }
        selected = st.selectbox(
            "Επιλέξτε σταθμό:",
            options=list(radio_stations.keys()),
            index=0,
            key="radio_station_selector"
        )
        station_id = radio_stations[selected]
        radio_url = "https://live24.gr/radio/realfm" if station_id == "realfm" else f"https://live24.gr/radio/generic.jsp?sid={station_id}"
        st.markdown(f"""
        <div style="display: flex; justify-content: center; align-items: center; background-color: #f8f9fa; border-radius: 10px; padding: 10px; margin-bottom: 15px;">
            <iframe src="{radio_url}" 
                    style="width: 100%; max-width: 600px; height: 120px; border: none; border-radius: 8px;" 
                    allow="autoplay; encrypted-media">
            </iframe>
        </div>
        <p style="text-align: center; color: #6c757d; font-size: 0.8rem;">
            Ραδιόφωνο από το <a href="{radio_url}" target="_blank">live24.gr</a> | {selected}
        </p>
        """, unsafe_allow_html=True)


def render_tv():
    with st.expander("📺 Επιλογή Τηλεοπτικού Καναλιού Live", expanded=True):
        tv_channels = {
            "ERT News Live": "https://www.ertnews.gr/live-tv-abroad/",
            "ΣΚΑΪ TV Live": "https://www.skai.gr/tv/live",
            "Vouli TV": "https://diavlos-cache.cnt.grnet.gr/app/index.html#/el/embed/room/6015",
            "Mega TV": "https://www.megatv.com/live/",
            "ANT1": "https://www.antenna.gr/live",
            "Open TV": "https://www.tvopen.gr/live",
            "Star TV": "https://www.star.gr/tv/live-stream",
            "Naftemporiki TV": "https://www.naftemporikitv.gr/live-tv/",
        }
        selected = st.selectbox(
            "Επιλέξτε κανάλι:",
            options=list(tv_channels.keys()),
            index=0,
            key="tv_channel_selector"
        )
        tv_url = tv_channels[selected]
        st.markdown(f"""
        <div style="display: flex; justify-content: center; align-items: center; background-color: #f8f9fa; border-radius: 10px; padding: 10px; margin-bottom: 15px;">
            <iframe src="{tv_url}" 
                    style="width: 100%; max-width: 800px; height: 450px; border: none; border-radius: 8px;" 
                    allow="autoplay; encrypted-media; fullscreen">
            </iframe>
        </div>
        <p style="text-align: center; color: #6c757d; font-size: 0.8rem;">
            <a href="{tv_url}" target="_blank">Άνοιγμα σε νέο παράθυρο</a> | {selected}
        </p>
        """, unsafe_allow_html=True)


def render_sidebar_content():
    """Ο 'Πίνακας Ελέγχου' ως expander μέσα στο tab4."""
    all_sources = get_all_sources()
    categories = get_categories(all_sources)

    if 'selected_category' not in st.session_state:
        st.session_state.selected_category = "news" if "news" in categories else (categories[0] if categories else "")
    if 'news_data' not in st.session_state:
        st.session_state.news_data = {}
    if 'last_update' not in st.session_state:
        st.session_state.last_update = None
    if 'auto_load_done' not in st.session_state:
        st.session_state.auto_load_done = False

    with st.expander("📋 Πίνακας Ελέγχου", expanded=False):
        selected_category = st.selectbox(
            "Επιλέξτε Κατηγορία:",
            categories,
            index=categories.index(st.session_state.selected_category) if st.session_state.selected_category in categories else 0,
            key="category_selector"
        )

        if selected_category != st.session_state.selected_category:
            st.session_state.selected_category = selected_category
            st.session_state.auto_load_done = False
            st.session_state.news_data = {}

        category_sources = get_sources_by_category(all_sources, selected_category)
        st.info(f"📊 {len(category_sources)} πηγές στην κατηγορία '{selected_category}'")

        if st.button("🔄 Ανανέωση Όλων", use_container_width=True, key="refresh_all_btn"):
            with st.spinner(f"Φόρτωση {len(category_sources)} πηγών..."):
                news_dict = {}
                progress_bar = st.progress(0)
                for idx, source in enumerate(category_sources):
                    url = source['url']
                    if url:
                        news_dict[source['name']] = extract_articles(url, source['name'], 10)
                    if len(category_sources) > 0:
                        progress_bar.progress((idx + 1) / len(category_sources))
                st.session_state.news_data = news_dict
                st.session_state.last_update = datetime.now()
                st.session_state.auto_load_done = True
                st.success(f"✅ Ανανεώθηκαν {len(category_sources)} πηγές!")
                time.sleep(1)
                st.rerun()

        if not st.session_state.auto_load_done and category_sources:
            with st.spinner(f"Αυτόματη φόρτωση {len(category_sources)} πηγών..."):
                news_dict = {}
                for source in category_sources:
                    url = source['url']
                    if url:
                        news_dict[source['name']] = extract_articles(url, source['name'], 10)
                st.session_state.news_data = news_dict
                st.session_state.last_update = datetime.now()
                st.session_state.auto_load_done = True
                st.rerun()

        if st.session_state.last_update:
            st.info(f"🕐 Τελευταία ενημέρωση: {st.session_state.last_update.strftime('%H:%M:%S')}")

        st.markdown("---")
        st.markdown("### ➕ Προσθήκη Νέας Πηγής")

        with st.form("add_source_form"):
            new_name = st.text_input("Όνομα πηγής:")
            new_url = st.text_input("URL (με http:// ή https://):")
            new_category = st.selectbox("Κατηγορία:", categories + ["Νέα κατηγορία..."], key="new_cat_select")

            if new_category == "Νέα κατηγορία...":
                new_category = st.text_input("Όνομα νέας κατηγορίας:")

            new_subcategory = st.text_input("Υποκατηγορία (προαιρετικό):", "")

            submitted = st.form_submit_button("➕ Προσθήκη Πηγής")

            if submitted and new_name and new_url:
                if not new_url.startswith(("http://", "https://")):
                    st.error("❌ Το URL πρέπει να ξεκινά με http:// ή https://")
                elif new_category and new_category != "Νέα κατηγορία...":
                    new_source = {
                        "name": new_name,
                        "category": new_category,
                        "subcategory": new_subcategory if new_subcategory else "general",
                        "url": new_url
                    }
                    custom_sources = load_custom_sources()
                    custom_sources.append(new_source)
                    save_custom_sources(custom_sources)
                    st.success(f"✅ Προστέθηκε η πηγή: {new_name}")
                    st.session_state.auto_load_done = False
                    st.session_state.news_data = {}
                    time.sleep(0.5)
                    st.rerun()
                else:
                    st.error("❌ Συμπληρώστε όλα τα απαραίτητα πεδία")

        custom_sources = load_custom_sources()
        if custom_sources:
            st.markdown("---")
            st.markdown("### 🗑️ Διαγραφή Custom Πηγών")
            for i, src in enumerate(custom_sources):
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.write(f"• {src['name']} ({src['category']})")
                with col2:
                    if st.button("🗑️", key=f"del_{i}"):
                        custom_sources.pop(i)
                        save_custom_sources(custom_sources)
                        st.session_state.auto_load_done = False
                        st.session_state.news_data = {}
                        st.rerun()

        st.markdown("---")
        st.caption(f"📊 Σύνολο πηγών: {len(all_sources)}")


def render_news_grid():
    """Το 3-column grid με τις πηγές."""
    all_sources = get_all_sources()
    category_sources = get_sources_by_category(all_sources, st.session_state.get('selected_category', 'news'))

    if not category_sources:
        st.warning("⚠️ Δεν βρέθηκαν πηγές για αυτή την κατηγορία")
        return

    num_sources = len(category_sources)
    num_rows = (num_sources + 2) // 3

    for row in range(num_rows):
        cols = st.columns(3)
        for col_idx in range(3):
            source_idx = row * 3 + col_idx
            if source_idx < num_sources:
                source = category_sources[source_idx]
                source_name = source['name']
                source_url = source['url']
                articles = st.session_state.news_data.get(source_name, [])

                with cols[col_idx]:
                    with st.container():
                        st.markdown(f"""
                        <div class="news-card">
                            <h4><a href="{source_url}" target="_blank">📰 {source_name}</a></h4>
                            <div class="iframe-wrapper">
                                <iframe src="{source_url}" 
                                        sandbox="allow-scripts allow-same-origin allow-popups allow-forms"
                                        loading="lazy">
                                </iframe>
                            </div>
                            <div class="articles-list">
                        """, unsafe_allow_html=True)

                        if articles:
                            for article in articles[:8]:
                                title = article['title'][:80] + "..." if len(article['title']) > 80 else article['title']
                                st.markdown(f"""
                                <div class="news-item">
                                    <a href="{article['url']}" target="_blank">📌 {title}</a>
                                </div>
                                """, unsafe_allow_html=True)
                        else:
                            st.markdown("""
                            <div class="no-articles">
                                ⏳ Φόρτωση άρθρων...
                            </div>
                            """, unsafe_allow_html=True)

                        st.markdown("</div></div>", unsafe_allow_html=True)


# ============================================
# ΚΥΡΙΑ ΕΦΑΡΜΟΓΗ
# ============================================
def main():
    st.title("📰 Taz's Dashboard")

    # --- Tabs ---
    tab1, tab2, tab3, tab4 = st.tabs(["Tab 1", "Tab 2", "Tab 3", "📰 News Dashboard"])

    with tab1:
        st.write("Περιεχόμενο Tab 1")

    with tab2:
        st.write("Περιεχόμενο Tab 2")

    with tab3:
        st.write("Περιεχόμενο Tab 3")

    with tab4:
        # --- My Links ---
        st.link_button("Διάβασμα Νέων", "https://readpnews.streamlit.app/")
        st.link_button("Στοιχεία Eurostat", "https://eurostatdata.streamlit.app/")
        st.link_button("Μπούσουλας", "https://bousoulas.streamlit.app/")

        option_links = st.selectbox(
            "My links",
            ("Πρακτικά επιτροπών", "Πρακτικά Ολομέλειας"),
            index=None,
            placeholder="Επιλογή ιστοσελίδας",
            key="my_links_selector"
        )

        if option_links == "Πρακτικά επιτροπών":
            st.link_button(
                "Επιτροπές",
                "https://www.hellenicparliament.gr/koinovouleftikes-epitropes/synedriaseis"
            )
        elif option_links == "Πρακτικά Ολομέλειας":
            st.link_button(
                "Ολομέλεια",
                "https://www.hellenicparliament.gr/Praktika/Synedriaseis-Olomeleias"
            )

        st.markdown("---")

        # --- Frontpages / Radio / TV ---
        render_frontpages()
        render_radio()
        render_tv()

        st.markdown("---")

        # --- Πίνακας Ελέγχου (πρώην sidebar) ---
        render_sidebar_content()

        st.markdown("---")

        # --- 3-column grid ---
        render_news_grid()


if __name__ == "__main__":
    main()

# ==================== TAB 5 ====================
with tab5:
    st.title("📊 Οικονομικά στοιχεία")

    SHEET_URL = "https://docs.google.com/spreadsheets/d/1mjZCY7v6w1-e_NYN1w8v9F-AZqAXUBiY9I3yNPFfqWI/edit?usp=sharing"

    try:
        df = load_public_sheet(SHEET_URL)
    except Exception as e:
        st.error(f"Σφάλμα ανάγνωσης: {e}")
        df = None

    if df is not None:
        # Ρυθμίσεις μέσα στο tab (όχι sidebar)
        all_cols = df.columns.tolist()

        col_sel1, col_sel2 = st.columns(2)
        with col_sel1:
            date_col = st.selectbox("Στήλη ημερομηνίας/περιόδου", all_cols, index=0, key="date_col_econ")

        numeric_cols = [
            c for c in all_cols
            if c != date_col and pd.api.types.is_numeric_dtype(df[c])
        ]

        with col_sel2:
            selected_metrics = st.multiselect(
                "Μεγέθη προς απεικόνιση",
                numeric_cols,
                default=numeric_cols[:2] if numeric_cols else [],
                key="metrics_econ",
            )

        if not numeric_cols:
            st.warning("Δεν βρέθηκαν αριθμητικές στήλες για γράφημα.")
        else:
            st.subheader("📋 Πίνακας δεδομένων")
            st.dataframe(df, width="stretch", hide_index=True)

            if selected_metrics:
                chart_df = df.set_index(date_col)[selected_metrics]

                col_left, col_right = st.columns([1, 1], gap="medium")
                with col_left:
                    st.subheader("📈 Line chart")
                    st.line_chart(chart_df, height=400)
                with col_right:
                    st.subheader("📉 Area chart")
                    st.area_chart(chart_df, height=400)

                st.subheader("📊 Bar chart")
                st.bar_chart(chart_df, height=400)

                st.subheader("📊 Altair (διαδραστικό)")
                st.altair_chart(
                    simple_line_chart(chart_df, date_col, selected_metrics[0]),
                    use_container_width=True,
                )
                st.altair_chart(
                    multi_line_chart(chart_df, date_col, selected_metrics),
                    use_container_width=True,
                )


# ==================== TAB 6 ====================
with tab6:
    st.title("Δημιουργία Διαγράμματος από Ακμές")

    default_edges = """run -> intr
intr -> runbl
runbl -> run
run -> kernel
"""

    edges_text = st.text_area(
        "Γράψε τις ακμές (μία ανά γραμμή, μορφή: A -> B):",
        value=default_edges,
        height=300,
        key="edges_input"
    )

    # Επιλογές μορφοποίησης
    rankdir = st.radio(
        "Κατεύθυνση",
        ["LR", "TB", "RL", "BT"],
        horizontal=True,
        key="rankdir_choice"
    )

    node_shape = st.selectbox(
        "Σχήμα κόμβων",
        ["box", "circle", "ellipse", "diamond", "plaintext"],
        key="node_shape_choice"
    )

    node_color = st.color_picker(
        "Χρώμα κόμβων",
        "#c6dbef",
        key="node_color_choice"
    )

    # Δημιουργία graphviz object — ΧΩΡΙΣ κουμπί, live update
    graph = graphviz.Digraph()

    # Εφαρμογή των επιλογών του χρήστη
    graph.attr(rankdir=rankdir)
    graph.attr("node", shape=node_shape, style="filled", fillcolor=node_color)

    # Ανάλυση γραμμών
    for line in edges_text.strip().split("\n"):
        line = line.strip()
        if not line:
            continue

        # Υποστήριξη διαχωριστικών: ->, →, -, >
        if "->" in line:
            parts = line.split("->")
        elif "→" in line:
            parts = line.split("→")
        else:
            st.warning(f"Παραβλέφθηκε γραμμή (δεν βρέθηκε '->'): {line}")
            continue

        if len(parts) == 2:
            source = parts[0].strip()
            target = parts[1].strip()
            if source and target:
                graph.edge(source, target)
            else:
                st.warning(f"Παραβλέφθηκε γραμμή (κενό όνομα): {line}")
        else:
            st.warning(f"Παραβλέφθηκε γραμμή (πολλά '->'): {line}")

    # Εμφάνιση
    st.graphviz_chart(graph)

    # Προαιρετικά: εμφάνιση του κώδικα DOT
    with st.expander("Κώδικας DOT"):
        st.code(graph.source, language="dot")


# ==================== TAB 7 ====================
with tab7:
    # --- Αρχικοποίηση session state ---
    if "markers" not in st.session_state:
        st.session_state.markers = []

    if "last_clicked" not in st.session_state:
        st.session_state.last_clicked = None


    # --- Δημιουργία χάρτη ---
    m = folium.Map(location=[37.98, 23.72], zoom_start=12)

    MeasureControl(
    position='bottomleft',
    primary_length_unit='kilometers',
    secondary_length_unit='meters'
    ).add_to(m)

    # Προσθήκη ήδη αποθηκευμένων markers
    for marker in st.session_state.markers:
        folium.Marker(
            location=[marker["lat"], marker["lon"]],
            popup=marker["label"],
            tooltip=marker["label"],
            icon=folium.Icon(color="blue", icon="info-sign")
        ).add_to(m)

    # --- Εμφάνιση χάρτη και λήψη δεδομένων ---
    map_data = st_folium(m, width=1000, height=500, key="map")

    # --- Έλεγχος για νέο κλικ ---
    if map_data.get("last_clicked"):
        clicked = map_data["last_clicked"]
        st.session_state.last_clicked = (clicked["lat"], clicked["lng"])

    # --- Φόρμα για label ---
    if st.session_state.last_clicked:
        lat, lon = st.session_state.last_clicked
        st.info(f"Επιλεγμένο σημείο: **{lat:.4f}, {lon:.4f}**")

        with st.form("add_marker_form"):
            label = st.text_input("Περιγραφή (label):", placeholder="π.χ. Σημείο ενδιαφέροντος")
            submitted = st.form_submit_button("Αποθήκευση σημείου")

            if submitted:
                if label.strip():
                    st.session_state.markers.append({
                        "label": label.strip(),
                        "lat": lat,
                        "lon": lon
                    })
                    st.session_state.last_clicked = None
                    st.rerun()
                else:
                    st.warning("Γράψε μια περιγραφή.")

    # --- Εμφάνιση πίνακα και εξαγωγή ---
    if st.session_state.markers:
        st.subheader("📋 Αποθηκευμένα σημεία")
        df_markers = pd.DataFrame(st.session_state.markers)
        st.dataframe(df_markers, use_container_width=True)

        # --- Εξαγωγή ως CSV ---
        csv = df_markers.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Λήψη πίνακα (CSV)",
            data=csv,
            file_name="map_points.csv",
            mime="text/csv",
        )

        # --- Κουμπί καθαρισμού ---
        if st.button("🗑️ Καθαρισμός όλων"):
            st.session_state.markers = []
            st.session_state.last_clicked = None
            st.rerun()

        st.caption("Για εξαγωγή εικόνας, δες τις οδηγίες στο τέλος.")

# ==================== TAB 8 ====================

with tab8:
    # με 8 στήλες


    st.subheader("📊 Ας μπουσουλήσουμε")
    
    # ---------------- Widgets με μοναδικά keys ----------------
    header_date = st.text_input("Πληροφορίες έκδοσης:", key="header_date")
    header_text = f"ΗΜΕΡΟΜΗΝΙΑ: {header_date}"
    
    multiselect = st.selectbox(
        "Επέλεξε αριθμό", options=(24, 28, 32, 40, 48), key="num_rows"
    )
    
    option = st.radio(
        "Επιλογή δεδομένων:", ["📋 Φτιάξε επιτόπου", "📤 Upload CSV"], key="data_option"
    )
    
    # ---------------- Συνάρτηση για αριθμό γραμμών ----------------
    def number_rows():
        return multiselect
    
    # ---------------- Συνάρτηση για δημιουργία DataFrame ----------------
    def choose_df():
        num = multiselect
        half = num // 2
        df = pd.DataFrame({
            'Σελ1': list(range(1, half + 1)),
            "K1": [None] * half,
            'ΖΩΝΗ1': [None] * half,
            "Τ1": [None] * half,
            'Σελ2': list(range(num, num - half, -1)),
            "K2": [None] * half,
            'ΖΩΝΗ2': [None] * half,
            "T2": [None] * half
        })
        return df
    
    # ---------------- Επιλογή δεδομένων ----------------
    if option == "📋 Φτιάξε επιτόπου":
        df = choose_df()
        edited_df = st.data_editor(
            df,
            num_rows="dynamic",
            use_container_width=True,
            key="edited_df"
        )
    else:
        uploaded_file = st.file_uploader("Φόρτωσε ένα CSV", type=["csv"], key="upload_csv")
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            edited_df = st.data_editor(
                df,
                num_rows="dynamic",
                use_container_width=True,
                key="uploaded_df"
            )
        else:
            st.stop()
    
    rows = number_rows()
    cols = 8
    selected_df = edited_df.iloc[:rows, :cols]
    
    highlighted_rows = st.multiselect(
        "Επίλεξε ασπρόμαυρες σελίδες:",
        options=list(selected_df.index),
        format_func=lambda x: f"Γραμμή {x + 1}",
        key="highlighted_rows"
    )
    
    # ---------------- Δημιουργία PDF ----------------
    if st.button("🖨️ Δημιούργησε PDF", key="create_pdf"):
        buffer = io.BytesIO()
    
        left_margin = right_margin = top_margin = bottom_margin = 20
        page_width, page_height = A4
    
        available_width = page_width - left_margin - right_margin
        available_height = page_height - top_margin - bottom_margin
    
        elements = []
    
        # Προσθήκη επικεφαλίδας
        if header_text:
            styles = getSampleStyleSheet()
            paragraph = Paragraph(header_text, styles["Normal"])
            elements.append(paragraph)
            elements.append(Spacer(1, 12))
    
        # Διαστάσεις στηλών για 8 στήλες
        col_widths = [
            available_width * 0.05,
            available_width * 0.03,
            available_width * 0.36,
            available_width * 0.06,
            available_width * 0.05,
            available_width * 0.03,
            available_width * 0.36,
            available_width * 0.06
        ]
    
        actual_rows = len(selected_df)
        max_rows_per_page = 24
        if actual_rows > max_rows_per_page:
            st.warning(f"⚠️ Ο πίνακας έχει {actual_rows} γραμμές και θα χωριστεί σε πολλές σελίδες. Μέγιστο ανά σελίδα: {max_rows_per_page}")
            row_height = (available_height * 0.95) / (max_rows_per_page + 1)
        else:
            row_height = (available_height * 0.95) / (actual_rows + 1)
    
        # Δημιουργία δεδομένων πίνακα
        table_data = [list(selected_df.columns)] + selected_df.values.tolist()
        total_table_rows = len(table_data)
    
        # Ανίχνευση και συγχώνευση ίδιων συνεχόμενων τιμών
        span_commands = []
        for col in range(selected_df.shape[1]):
            start_row = None
            last_value = None
            for row in range(selected_df.shape[0]):
                val = selected_df.iat[row, col]
                if val == last_value and val is not None:
                    if start_row is None:
                        start_row = row - 1
                else:
                    if start_row is not None and row - start_row > 1:
                        span_commands.append(('SPAN', (col, start_row + 1), (col, row)))
                    start_row = None
                last_value = val
            if start_row is not None and selected_df.shape[0] - start_row > 1:
                span_commands.append(('SPAN', (col, start_row + 1), (col, selected_df.shape[0])))
    
        # Καθάρισμα περιεχομένων κάτω κελιών για merged blocks
        for (_, (x1, y1), (x2, y2)) in span_commands:
            for y in range(y1 + 1, y2 + 1):
                table_data[y][x1] = ""
    
        # Δημιουργία πίνακα
        table = Table(table_data, colWidths=col_widths, rowHeights=[row_height] * total_table_rows)
    
        # Στυλ πίνακα
        style = TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#4B6EAF")),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
    
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    
            ('FONTNAME', (0, 1), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 1), (0, -1), 11),
            ('FONTNAME', (4, 1), (4, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (4, 1), (4, -1), 11),
    
            ('FONTNAME', (2, 1), (2, -1), 'Courier'),
            ('FONTSIZE', (2, 1), (2, -1), 15),
            ('FONTNAME', (6, 1), (6, -1), 'Courier'),
            ('FONTSIZE', (6, 1), (6, -1), 15),
        ])
    
        # Εφαρμογή SPANs
        for cmd in span_commands:
            style.add(*cmd)
    
        # Επισήμανση επιλεγμένων γραμμών
        for r in highlighted_rows:
            style.add('BACKGROUND', (0, r + 1), (-1, r + 1), colors.lightgrey)
    
        # Αφαίρεση εσωτερικών οριζόντιων γραμμών σε merged cells
        for (_, (x1, y1), (x2, y2)) in span_commands:
            for internal_row in range(y1 + 1, y2 + 1):
                style.add('LINEABOVE', (x1, internal_row), (x2, internal_row), 0, colors.white)
    
        table.setStyle(style)
        elements.append(table)
    
        pdf = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            leftMargin=left_margin,
            rightMargin=right_margin,
            topMargin=top_margin,
            bottomMargin=bottom_margin
        )
    
        pdf.build(elements)
        buffer.seek(0)
    
        # Εμφάνιση PDF
        base64_pdf = base64.b64encode(buffer.getvalue()).decode('utf-8')
        pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="800" type="application/pdf"></iframe>'
        st.markdown(pdf_display, unsafe_allow_html=True)
    
        st.download_button(
            "📥 Κατέβασε το PDF",
            data=buffer,
            file_name="Μπούσουλας.pdf",
            mime="application/pdf",
            key="download_pdf"
        )
