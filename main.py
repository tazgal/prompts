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
