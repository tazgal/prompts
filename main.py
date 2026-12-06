import streamlit as st
from st_copy_button import st_copy_button
import pandas as pd
import numpy as np
import re
import altair as alt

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


# ============ Συνάρτηση φόρτωσης ============
@st.cache_data(ttl=300)
def load_public_sheet(url: str) -> pd.DataFrame:
    match = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", url)
    if not match:
        raise ValueError("Δεν βρέθηκε spreadsheet ID στο URL")
    sheet_id = match.group(1)
    gid_match = re.search(r"[#&]gid=([0-9]+)", url)
    gid = gid_match.group(1) if gid_match else "0"
    csv_url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"
    return pd.read_csv(csv_url)


# ============ Helper για Altair ============
def simple_line_chart(df, date_col, y_col, height=400):
    chart = alt.Chart(df.reset_index()).mark_line(point=True).encode(
        x=alt.X(date_col, title=date_col),
        y=alt.Y(f"{y_col}:Q", title=y_col),
        tooltip=[date_col, y_col]
    ).properties(height=height)
    return chart


def multi_line_chart(df, date_col, metrics, height=400):
    # Melt σε long format
    melted = df.reset_index().melt(
        id_vars=date_col,
        value_vars=metrics,
        var_name="Μέγεθος",
        value_name="Τιμή"
    )
    chart = alt.Chart(melted).mark_line(point=True).encode(
        x=alt.X(f"{date_col}:N", title=date_col),
        y=alt.Y("Τιμή:Q", title="Τιμή"),
        color=alt.Color("Μέγεθος:N", title="Μέγεθος"),
        tooltip=[date_col, "Μέγεθος", "Τιμή"]
    ).properties(height=height)
    return chart

tab1, tab2, tab3 = st.tabs(["prompts", "other apps", "test"])

# ==================== TAB 1 ====================
with tab1:
    col1, col2, col3 = st.columns([1, 2, 2])

    prompt1 = """Θέλω να μειώσεις το κείμενο με τα εξής χαρακτηριστικά:
                1. Να μην κόψεις από το περιεχόμενο και όλα τα βασικά στοιχεία
                2. Μην αλλάξεις το ύφος.
                3. Αν υπάρχουν λόγια του ομιλητή κτλ σε εισαγωγικά μην τα αλλοιώσεις. Ή επέλεξε ένα μικρότερο κομμάτι ή απέδωσε σε τρίτο πρόσωπο.
                4. Μην χρησιμοποιείς «ισχυρίστηκε» και λοιπά δήθεν «ουδέτερα». Καλύτερα «είπε», «τόνισε», «ανέδειξε».
                5. Προτίμησε να μειώνεις από τα στοιχεία που επικαλύπτονται και να αναδεικνύεις τα πιο ιδιαίτερα στοιχεία κάθε ομιλητή (αν υπάρχουν πολλοί ομιλητές).
                6. Είναι για ρεπορτάζ σε εφημερίδα με συγκεκριμένη πολιτική τοποθέτηση.
            """

    prompt2 = """Το παρακάτω είναι ομιλία σε μια εκδήλωση.
                Θέλω να φτιάξεις ένα κείμενο .... λέξεων με τα εξής χαρακτηριστικά:
                1. Να μην κόψεις από το περιεχόμενο και όλα τα βασικά στοιχεία – ενότητες της ομιλίας
                2. μην αλλάξεις το ύφος,
                3. Με άξονα τις διάφορες ενότητες να λες κάτι όπως "Αρχικά ο ομιλητής αναφέρθηκε στην ανάγκη να...σημειώνοντας μεταξύ άλλων πως", "στη συνέχεια ο ομιλητής μίλησε για την... τονίζοντας πως...". Και βάλε κάποια ενδεικτικά λόγια του ομιλητή μέσα σε εισαγωγικά. Προσοχή! Σε καμία περίπτωση δεν αλλοιώνεις τα λόγια μέσα σε εισαγωγικά. Κατά προτίμηση βάλε πχ μια ολόκληρη παράγραφο ή επέλεξε ένα μικρότερο κομμάτι αποδίδοντας σε τρίτο πρόσωπο.
                4. μην χρησιμοποιείς "ισχυρίστηκε" και λοιπά δήθεν "ουδέτερα". Καλύτερα "είπε", "τόνισε", "ανέδειξε".
                5. προτίμησε να μειώνεις από τα στοιχεία που επικαλύπτονται ή έχουν επαναλήψεις
                6. Αν κάπου έχει bold επέλεξε να τα κρατάς
                7. Είναι για ρεπορτάζ σε εφημερίδα με συγκεκριμένη πολιτική τοποθέτηση οπότε μην αλλοιώσεις
            """

    with col1:
        st.header("Prompts")
        with st.expander("Μείωση λέξεων"):
            text1 = st.text_area("Μείωση", value=prompt1, key="area_meiosi")
            st_copy_button(text1, key="copy1")

        with st.expander("Ομιλία σε εκδήλωση"):
            text2 = st.text_area("Reportage", value=prompt2, key="area_meiosi2")
            st_copy_button(text2, key="copy2")

        st.link_button("Deepseek", "https://chat.deepseek.com")
        st.link_button("ChatGPT", "https://chatgpt.com")

    with col2:
        st.header("Αρχικό κείμενο")
        text_arxiko = st.text_area("Αρχικό κείμενο", height=600, key="arxiko_keimeno")
        word_count_arxiko = len(text_arxiko.split()) if text_arxiko else 0
        st.caption(f"Αριθμός λέξεων: {word_count_arxiko}")

    with col3:
        st.header("Επεξεργασμένο κείμενο")
        text_teliko = st.text_area("Τελικό κείμενο", height=600, key="teliko_keimeno")
        word_count_teliko = len(text_teliko.split()) if text_teliko else 0
        st.caption(f"Αριθμός λέξεων: {word_count_teliko}")


# ==================== TAB 2 ====================
with tab2:
    st.link_button("Διάβασμα Νέων", "https://readpnews.streamlit.app/")
    st.link_button("Μπούσουλας", "https://bousoulas.streamlit.app/")


# ==================== TAB 3 ====================
with tab3:
    st.title("📊 Οικονομικά στοιχεία")

    SHEET_URL = "https://docs.google.com/spreadsheets/d/1mjZCY7v6w1-e_NYN1w8v9F-AZqAXUBiY9I3yNPFfqWI/edit?usp=sharing"

    try:
        df = load_public_sheet(SHEET_URL)
    except Exception as e:
        st.error(f"Σφάλμα ανάγνωσης: {e}")
        st.stop()

    # ============ Sidebar ρυθμίσεις ============
    st.sidebar.header("⚙️ Ρυθμίσεις γραφήματος")

    all_cols = df.columns.tolist()
    date_col = st.sidebar.selectbox("Στήλη ημερομηνίας/περιόδου", all_cols, index=0)

    numeric_cols = [
        c for c in all_cols
        if c != date_col and pd.api.types.is_numeric_dtype(df[c])
    ]

    if not numeric_cols:
        st.warning("Δεν βρέθηκαν αριθμητικές στήλες για γράφημα.")
        st.stop()

    selected_metrics = st.sidebar.multiselect(
        "Μεγέθη προς απεικόνιση",
        numeric_cols,
        default=numeric_cols[:2]
    )

    # ============ Πίνακας ============
    st.subheader("📋 Πίνακας δεδομένων")
    st.dataframe(df, width="stretch", hide_index=True)

    # ============ Γραφήματα ============
    if selected_metrics:
        chart_df = df.set_index(date_col)[selected_metrics]

        # Δύο γραφήματα δίπλα-δίπλα
        col_left, col_right = st.columns([1, 1], gap="medium")

        with col_left:
            st.subheader("📈 Line chart")
            st.line_chart(chart_df, height=400)

        with col_right:
            st.subheader("📉 Area chart")
            st.area_chart(chart_df, height=400)

        st.bar_chart(chart_df,height=400)
        
        # Altair (προαιρετικό) — με τον πρώτο δείκτη
        st.subheader("📊 Altair (διαδραστικό)")
        st.altair_chart(
            simple_line_chart(chart_df, date_col, selected_metrics[0]),
            use_container_width=True
        )
        st.altair_chart(
            multi_line_chart(chart_df, date_col, selected_metrics),
            use_container_width=True
        )
