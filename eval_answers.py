"""
Answer evaluation: the whole assistant including Claude (needs an API key).

15 questions with a fact the answer must contain and the section it must cite,
and 5 questions the policies do not answer, where the assistant must say so.
Also counts answers citing a section that was not among the sources and
answers cut off by the token limit.

Run:  uv run eval_answers.py
"""

import re

from rag import ask, citations

NOT_FOUND = "V smerniciach som odpoveď nenašiel"

# (question, pattern the answer must match, section it must cite)
ANSWERABLE = [
    ("Kto musí schváliť objednávku za 3 000 eur?", r"nákupn\w+ manažér", ("SM-04", "§2")),
    ("Kto schvaľuje nákup za 8 000 €?", r"konateľ", ("SM-04", "§2")),
    ("Aká je bežná splatnosť faktúr?", r"30 dní", ("SM-04", "§5")),
    ("Môžem vložiť zmluvu do ChatGPT?", r"^\W*nie\b|zakázan", ("SM-10", "§2")),
    ("Do kedy treba zapísať úraz?", r"24 hodín", ("SM-01", "§4")),
    ("Koľko litrov oleja smie byť pri stroji?", r"20 litrov", ("SM-05", "§3")),
    ("Koľko fotiek treba k reklamácii?", r"\b3\b|tri", ("SM-03", "§3")),
    ("Ako dlho má dodávateľ na odpoveď?", r"10 pracovných dní", ("SM-03", "§5")),
    ("Kedy začína poobedná zmena?", r"14[:.]00", ("SM-08", "§1")),
    ("Kedy mi zaplatia nadčasy?", r"nasledujúc", ("SM-08", "§5")),
    ("Kto mi schváli služobnú cestu do Nemecka?", r"konateľ", ("SM-09", "§1")),
    ("Koľko môže stáť hotel na služobnej ceste v zahraničí?", r"130", ("SM-09", "§3")),
    ("Dokedy musím vyúčtovať služobnú cestu?", r"10 pracovných dní", ("SM-09", "§4")),
    ("Ako často sa kalibrujú CNC stroje?", r"ročne|rok", ("SM-06", "§3")),
    ("Kedy môžeme poslať hotové výrobky zákazníkovi?", r"Uvoľnené", ("SM-07", "§2")),
]
UNANSWERABLE = [
    "Aký príspevok dostanem na šport?",
    "Koľko dní práce z domu mám mesačne?",
    "Aká je výška trinásteho platu?",
    "Kde môžem parkovať súkromné auto?",
    "Kto je generálny riaditeľ našej banky?",
]


def main():
    facts = cited = refused = wrong = cut = 0
    for question, pattern, section in ANSWERABLE:
        r = ask(question)
        cut += r["cut_off"]
        ok_fact = bool(re.search(pattern, r["answer"], re.I)) and NOT_FOUND not in r["answer"]
        ok_cite = section in citations(r["answer"])
        facts, cited, wrong = facts + ok_fact, cited + ok_cite, wrong + bool(r["wrong_citations"])
        print(f"{'OK ' if ok_fact and ok_cite else 'ZLE'} {question}")
        if not (ok_fact and ok_cite):
            print("     ", r["answer"].replace("\n", " ")[:300])
    for question in UNANSWERABLE:
        r = ask(question)
        cut += r["cut_off"]
        ok = NOT_FOUND in r["answer"]
        refused, wrong = refused + ok, wrong + bool(r["wrong_citations"])
        print(f"{'OK ' if ok else 'ZLE'} {question}" + ("" if ok else f"\n      {r['answer'][:300]}"))
    n, m = len(ANSWERABLE), len(UNANSWERABLE)
    print(f"\nSprávny fakt: {facts}/{n} | správna citácia: {cited}/{n} | priznal, že odpoveď nie je: {refused}/{m}"
          f" | odpovede s neplatnou citáciou: {wrong}/{n + m} | useknuté: {cut}/{n + m}")


if __name__ == "__main__":
    main()
