"""
Retrieval evaluation (no LLM calls, free to run).

22 test questions, each with the policy section that answers it. The questions
use different wording than the policies. Measures Hit@1 and Hit@3.

Run:  uv run eval_retrieval.py
"""

from rag import search

TESTS = [
    ("Kto musí schváliť objednávku za 3 000 eur?", "SM-04", "§2"),
    ("Koľko ponúk potrebujem pri nákupe za 2 500 €?", "SM-04", "§3"),
    ("Aká je bežná splatnosť faktúr?", "SM-04", "§5"),
    ("Dokedy treba reklamovať poškodený materiál od dodávateľa?", "SM-03", "§2"),
    ("Čo musím priložiť k reklamácii dodávateľovi?", "SM-03", "§3"),
    ("Kam dám tovar, ktorý pri príjme nesedí?", "SM-02", "§4"),
    ("Ako rýchlo musí byť prijatý tovar v systéme?", "SM-02", "§3"),
    ("Koľko litrov oleja smie byť pri stroji?", "SM-05", "§3"),
    ("Čo robiť, keď sa vyleje olej?", "SM-05", "§4"),
    ("Ako často sa kalibrujú CNC stroje?", "SM-06", "§3"),
    ("Čo urobím, keď sa pokazí stroj?", "SM-06", "§4"),
    ("Ako často sa meria kus pri výrobe série?", "SM-07", "§1"),
    ("Čo sa robí s chybným výrobkom?", "SM-07", "§3"),
    ("Kedy začína poobedná zmena?", "SM-08", "§1"),
    ("Koľko dní vopred musím žiadať o dovolenku?", "SM-08", "§3"),
    ("Dokedy musím vyúčtovať služobnú cestu?", "SM-09", "§4"),
    ("Koľko môže stáť hotel na služobnej ceste v zahraničí?", "SM-09", "§3"),
    ("Môžem dať zmluvu do ChatGPT?", "SM-10", "§2"),
    ("Komu nahlásim únik osobných údajov?", "SM-10", "§3"),
    ("Musím mať pri brúsení okuliare?", "SM-01", "§2"),
    ("Ako často je školenie bezpečnosti práce?", "SM-01", "§3"),
    ("Do kedy treba zapísať úraz?", "SM-01", "§4"),
]


def main():
    hit1 = hit3 = doc3 = 0
    misses = []
    for question, doc, sec in TESTS:
        hits = search(question, k=3)
        keys = [(h["doc_id"], h["section"].split(" ")[0]) for h in hits]
        if keys[0] == (doc, sec):
            hit1 += 1
        if (doc, sec) in keys:
            hit3 += 1
        else:
            misses.append(f"{question} -> očakávané {doc} {sec}, nájdené {keys}")
        if doc in [k[0] for k in keys]:
            doc3 += 1

    n = len(TESTS)
    print(f"Testovacích otázok: {n}")
    print(f"Hit@1 (správna sekcia na 1. mieste): {hit1}/{n} = {100 * hit1 / n:.0f} %")
    print(f"Hit@3 (správna sekcia v top 3):      {hit3}/{n} = {100 * hit3 / n:.0f} %")
    print(f"Správna smernica v top 3:            {doc3}/{n} = {100 * doc3 / n:.0f} %")
    if misses:
        print("\nMinuté otázky:")
        for m in misses:
            print("  ", m)


if __name__ == "__main__":
    main()
