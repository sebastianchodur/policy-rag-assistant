"""
Streamlit chat for the policy assistant, with sources and anonymization info.

Run:  uv run streamlit run app.py
"""

import streamlit as st

from rag import ask

st.set_page_config(page_title="Asistent pre interné smernice")
st.title("Asistent pre interné smernice")
st.caption("Ukážkový projekt na modelových dátach · odpovedá iba zo smerníc a cituje zdroj")

EXAMPLES = [
    "Kto schvaľuje nákup za 3 000 €?",
    "Do kedy musím reklamovať poškodený tovar?",
    "Koľko oleja môže byť uložené pri jednom stroji?",
    "Môžem vložiť zmluvu do ChatGPT?",
]

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("Skúste sa opýtať")
    for ex in EXAMPLES:
        if st.button(ex, width="stretch"):
            st.session_state.pending = ex

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Opýtajte sa na smernice…") or st.session_state.pop("pending", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Hľadám v smerniciach…"):
            result = ask(question)
        st.markdown(result["answer"])
        if result["cut_off"]:
            st.warning("Odpoveď nie je celá. Skúste otázku zúžiť.")
        if result["wrong_citations"]:
            st.warning("Odpoveď cituje sekcie, ktoré neboli medzi zdrojmi: " + ", ".join(result["wrong_citations"])
                       + ". Overte ju v smernici.")
        with st.expander("Použité zdroje"):
            for s in result["sources"]:
                st.markdown(f"**{s['doc_id']} {s['doc_title']}** – {s['section']} · podobnosť {s['score']:.2f}")
                st.caption(s["content"])
            if result["anonymized"]:
                st.info(f"Pred odoslaním do AI bolo odstránených {result['anonymized']} osobných údajov.")
    st.session_state.messages.append({"role": "assistant", "content": result["answer"]})
