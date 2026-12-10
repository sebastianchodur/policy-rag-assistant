"""
Retrieval evaluation (no LLM calls, free to run).

Two sets of 22 questions, each question with the policy section that answers
it. The questions use different wording than the policies. Hit@4 matters most:
4 sections are sent to Claude, so it can only answer if the right one is there.

Run:  uv run eval_retrieval.py
"""

from rag import TOP_K, search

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


# Second set, written before the keyword search was added.
TESTS_2 = [
    ("Kde si môžem zapáliť cigaretu?", "SM-01", "§5"),
    ("Môžem mať pri stroji v ušiach slúchadlá?", "SM-01", "§5"),
    ("Aké topánky potrebujem do haly?", "SM-01", "§2"),
    ("Čo mám urobiť, keď kamión privezie rozbitú škatuľu?", "SM-02", "§1"),
    ("Z ktorých materiálov sa pri príjme berie vzorka?", "SM-02", "§2"),
    ("Koľko fotiek treba k reklamácii?", "SM-03", "§3"),
    ("Ako dlho má dodávateľ na odpoveď?", "SM-03", "§5"),
    ("Môžem rozdeliť objednávku na dve menšie, aby som nepotreboval podpis konateľa?", "SM-04", "§2"),
    ("Ako sa preveruje nový dodávateľ?", "SM-04", "§4"),
    ("Pri akej teplote sa skladujú mazivá?", "SM-05", "§2"),
    ("Kde nájdem karty bezpečnostných údajov?", "SM-05", "§1"),
    ("Čo treba skontrolovať na stroji pred začiatkom zmeny?", "SM-06", "§1"),
    ("Kedy sa čistia filtre chladiacej kvapaliny?", "SM-06", "§2"),
    ("Kedy môžeme poslať hotové výrobky zákazníkovi?", "SM-07", "§2"),
    ("Dokedy musíme odpovedať zákazníkovi, ktorý reklamuje?", "SM-07", "§4"),
    ("Zabudol som si pípnuť kartu, čo teraz?", "SM-08", "§2"),
    ("Som chorý, komu a kedy to mám povedať?", "SM-08", "§4"),
    ("Kedy mi zaplatia nadčasy?", "SM-08", "§5"),
    ("Kto mi schváli služobnú cestu do Nemecka?", "SM-09", "§1"),
    ("Môžem ísť na služobku vlastným autom?", "SM-09", "§2"),
    ("Kto má prístup k osobným údajom?", "SM-10", "§1"),
    ("Aký kontakt má zodpovedná osoba pre ochranu údajov?", "SM-10", "§4"),
]


def evaluate(name: str, tests: list[tuple[str, str, str]]) -> None:
    positions, misses = [], []
    for question, doc, sec in tests:
        keys = [(h["doc_id"], h["section"].split(" ")[0]) for h in search(question, k=TOP_K)]
        positions.append(keys.index((doc, sec)) if (doc, sec) in keys else TOP_K)
        if (doc, sec) not in keys:
            misses.append(f"{question} -> očakávané {doc} {sec}, nájdené {keys}")
    n = len(tests)
    print(f"{name} ({n} otázok): " + " | ".join(
        f"Hit@{k} {sum(p < k for p in positions)}/{n}" for k in (1, 3, TOP_K)))
    for m in misses:
        print("   minuté:", m)


if __name__ == "__main__":
    evaluate("Sada 1", TESTS)
    evaluate("Sada 2", TESTS_2)
