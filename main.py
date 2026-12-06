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
    background-color: #f0f2f6; /* ανοιχτό γκρι φόντο */
    border: 1px solid #d0d0d0;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["prompts","other apps","test"])

with tab1:

    col1, col2, col3 = st.columns([1,2,2])
    
    ####### PROMPTS ####### 
    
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
                1. Να μην κόψεις από το περιεχόμενο και όλα τα βασικά στοιχεία – ενότητες της
                ομιλίας
                2. μην αλλάξεις το ύφος,
                3. Με άξονα τις διάφορες ενότητες να λες κάτι όπως “Αρχικά ο ομιλητής αναφέρθηκε
                στην ανάγκη να...σημειώνοντας μεταξύ άλλων πως”, “στη συνέχεια ο ομιλητής
                μίλησε για την... τονίζοντας πως...”. Και βάλε κάποια ενδεικτικά λόγια του ομιλητή
                μέσα σε εισαγωγικά. Προσοχή! Σε καμία περίπτωση δεν αλλοιώνεις τα λόγια μέσα σε
                εισαγωγικά. Κατά προτίμηση βάλε πχ μια ολόκληρη παράγραφο ή επέλεξε ένα
                μικρότερο κομμάτι αποδίδοντας σε τρίτο πρόσωπο.
                4. μην χρησιμοποιείς “ισχυρίστηκε” και λοιπά δήθεν “ουδέτερα”. Καλύτερα “είπε”,
                “τόνισε”, “ανέδειξε”.
                5. προτίμησε να μειώνεις από τα στοιχεία που επικαλύπτονται ή έχουν επαναλήψεις
                6. Αν κάπου έχει bold επέλεξε να τα κρατάς
                7. Είναι για ρεπορτάζ σε εφημερίδα με συγκεκριμένη πολιτική τοποθέτηση οπότε μην
                αλλοιώσεις
                     """
    
    ########
    
    
    
    with col1:
        st.header("Prompts")
        with st.expander("Μείωση λέξεων"):
            text1 = st.text_area("Μείωση",value=prompt1,key="area_meiosi")
            st_copy_button(text1,key="copy1")
    
        with st.expander("Ομιλία σε εκδήλωση"):
            text2 = st.text_area("Reportage",value=prompt2,key="area_meiosi2")
            st_copy_button(text2,key="copy2")
            
        st.link_button("Deepseek","https://chat.deepseek.com")
        st.link_button("ChatGPT","https://chatgpt.com")    
    
    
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

with tab2:
    st.link_button("Διάβασμα Νέων", "https://readpnews.streamlit.app/")
    st.link_button("Μπούσουλας","https://bousoulas.streamlit.app/")


with tab3:
        # ============ Συνάρτηση ============
    def load_public_sheet(url: str) -> pd.DataFrame:
        """
        Διαβάζει ένα δημόσιο (link-shared) Google Sheet ως DataFrame.
        Το url μπορεί να είναι οποιαδήποτε μορφή:
          - https://docs.google.com/spreadsheets/d/ID/edit#gid=0
          - https://docs.google.com/spreadsheets/d/ID/edit?usp=sharing
          - ήδη export URL
        """
        # Βγάλε το spreadsheet ID από το URL
        match = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", url)
        if not match:
            raise ValueError("Δεν βρέθηκε spreadsheet ID στο URL")
        sheet_id = match.group(1)
    
        # Βγάλε το gid (tab id) αν υπάρχει
        gid_match = re.search(r"[#&]gid=([0-9]+)", url)
        gid = gid_match.group(1) if gid_match else "0"
    
        # Φτιάξε το CSV export URL
        csv_url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"
    
        df = pd.read_csv(csv_url)
        return df
    
    
    # ============ Χρήση στο Streamlit ============
    st.title("📊 Οικονομικά στοιχεία")
    
    SHEET_URL = "https://docs.google.com/spreadsheets/d/1mjZCY7v6w1-e_NYN1w8v9F-AZqAXUBiY9I3yNPFfqWI/edit?usp=sharing"
    
    try:
        df = load_public_sheet(SHEET_URL)
        st.dataframe(df, width="stretch", hide_index=True)
    except Exception as e:
        st.error(f"Σφάλμα ανάγνωσης: {e}")


        def simple_line_chart(df, date_col, y_col, height=400):
            chart = alt.Chart(df.reset_index()).mark_line(point=True).encode(
                x=alt.X(date_col, title=date_col),
                y=alt.Y(f"{y_col}:Q", title=y_col),
                tooltip=[date_col, y_col]
            ).properties(height=height)
            return chart



        
        st.sidebar.header("⚙️ Ρυθμίσεις γραφήματος")
        
        # Υποθέτουμε ότι η 1η στήλη είναι ημερομηνία/περίοδος και οι υπόλοιπες αριθμητικές
        all_cols = df.columns.tolist()
        
        # Προσπάθησε να κάνεις την 1η στήλη index (αν είναι ημερομηνία)
        date_col = st.sidebar.selectbox("Στήλη ημερομηνίας/περιόδου", all_cols, index=0)
        
        # Αριθμητικές στήλες για το γράφημα
        numeric_cols = [c for c in all_cols if c != date_col and pd.api.types.is_numeric_dtype(df[c])]
        
        if not numeric_cols:
            st.warning("Δεν βρέθηκαν αριθμητικές στήλες για γράφημα.")
        else:
            selected_metrics = st.sidebar.multiselect(
                "Μεγέθη προς απεικόνιση",
                numeric_cols,
                default=numeric_cols[:2]  # προεπιλογή: τα 2 πρώτα
            )
        
            # ============ Πίνακας ============
            st.subheader("📋 Πίνακας δεδομένων")
            st.dataframe(df, width="stretch", hide_index=True)
        
            # ============ Line Chart ============
            if selected_metrics:
                st.subheader("📈 Εξέλιξη μεγεθών")
        
                # Φτιάχνουμε DataFrame με index τη στήλη ημερομηνίας
                chart_df = df.set_index(date_col)[selected_metrics]
        
                st.line_chart(chart_df, height=400)
        
                # ============ Bar Chart (προαιρετικό) ============
                st.subheader("📊 Σύγκριση μεγεθών")
                st.bar_chart(chart_df, height=400)
                st.line_chart(chart_df, height=400)        # γραμμές
                st.area_chart(chart_df, height=400)        # περιοχή (γεμάτο κάτω από τη γραμμή)
                st.scatter_chart(chart_df, height=400)
               
                st.altair_chart(simple_line_chart(chart_df, date_col, metric_left), use_container_width=True)

